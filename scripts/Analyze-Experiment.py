import argparse
import csv
import json
import statistics
from pathlib import Path

def analyze(root):
    performance = root / "PerformanceSummary.json"
    if performance.is_file():
        if not (root / "Completed.json").is_file():
            raise ValueError("Incomplete performance session")
        data = json.loads(performance.read_text(encoding="utf-8"))
        (root / "Analysis.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        (root / "Analysis.md").write_text((root / "PerformanceSummary.md").read_text(encoding="utf-8"), encoding="utf-8")
        return
    results = []
    for source in sorted(root.rglob("Results.csv")):
        with source.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        groups = {}
        for row in rows:
            profile = row.get("Profile") or row.get("Model") or "unknown"
            group = groups.setdefault(profile, [])
            group.append(row)
        for profile, runs in groups.items():
            speeds = [float(r.get("Generation") or r["GenerationTokensPerSecond"])
                      for r in runs if r.get("Status") == "OK"
                      and (r.get("Generation") or r.get("GenerationTokensPerSecond"))]
            details = []
            for row in runs:
                tag = (f"{profile}-run{row.get('Run')}" if row.get("Model") and not row.get("Profile")
                       else f"{profile}-{row.get('Run')}")
                response = source.parent / (tag + ".json")
                gpu = source.parent / (tag + "-gpu.csv")
                detail = {"run": row.get("Run"), "status": row.get("Status")}
                if response.is_file():
                    data = json.loads(response.read_text(encoding="utf-8-sig"))
                    choice = (data.get("choices") or [{}])[0]
                    message = choice.get("message") or {}
                    detail.update(finish_reason=choice.get("finish_reason"),
                                  final_chars=len(message.get("content") or ""),
                                  reasoning_chars=len(message.get("reasoning_content") or ""),
                                  timings=data.get("timings", {}))
                if gpu.is_file():
                    with gpu.open(encoding="utf-8-sig", newline="") as stream:
                        samples = list(csv.reader(stream))
                    valid = [r for r in samples[1:] if len(r) == len(samples[0])] if samples else []
                    detail["gpu_samples"] = len(valid)
                    detail["gpu_malformed_rows"] = max(0, len(samples)-1-len(valid))
                    wall_seconds = row.get("Seconds") or row.get("DurationSeconds")
                    detail["wall_seconds"] = float(wall_seconds) if wall_seconds else None
                details.append(detail)
            results.append({"source": str(source.relative_to(root)), "profile": profile,
                            "runs": len(runs), "ok": len(speeds),
                            "mean_tps": statistics.mean(speeds) if speeds else None,
                            "min_tps": min(speeds) if speeds else None,
                            "max_tps": max(speeds) if speeds else None,
                            "stdev_tps": statistics.stdev(speeds) if len(speeds)>1 else None,
                            "details": details})
    if not results:
        raise ValueError("No Results.csv found")
    (root / "Analysis.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    lines = ["# Experiment analysis", "", "| Profile | OK / runs | Mean t/s | Final answers |",
             "|---|---:|---:|---:|"]
    for item in sorted(results, key=lambda x: x["mean_tps"] or 0, reverse=True):
        speed = item["mean_tps"]
        final = sum(bool(d.get("final_chars")) and d.get("finish_reason") == "stop" for d in item["details"])
        lines.append(f"| {item['profile']} | {item['ok']}/{item['runs']} | {speed or 0:.2f} | {final} |")
    lines += ["", "OK denotes performance-run status, not code correctness.",
              "GPU sample counts are recorded in Analysis.json; incomplete sampling must not be treated as full energy measurement."]
    (root / "Analysis.md").write_text("\n".join(lines)+"\n", encoding="utf-8")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    analyze(parser.parse_args().session.resolve())
