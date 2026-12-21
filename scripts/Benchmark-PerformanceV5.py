"""Randomized blocked MTP threshold experiment; no production writes."""
import argparse
import csv
import importlib.util
import json
import random
import re
import statistics
import subprocess
import time
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("performance_v4", Path(__file__).with_name("Benchmark-PerformanceV4.py"))
v4 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v4)
ROOT = v4.ROOT
THRESHOLDS = ("0.00", "0.10", "0.25", "0.50", "0.75", "0.90")
BASE = {**v4.COMMON, **v4.BASE, "--spec-draft-p-min": "0.00"}
PROFILES = {"draft2-p" + p.replace(".", ""): {
    **BASE, "--spec-draft-n-max": "2", "--spec-draft-p-min": p} for p in THRESHOLDS}
FIELDS = v4.FIELDS + ["Sequence", "BeforeTempC", "AfterTempC", "PowerCapDeltaUs", "PowerCounterStatus"]


def plan(profiles=None, runs=2, tokens=512, seed=42, mode="text"):
    names = list(PROFILES) if not profiles else profiles.split(",")
    if not names or len(names) != len(set(names)) or not set(names) <= PROFILES.keys():
        raise ValueError("Unknown or duplicate V5 profile")
    rng = random.Random(seed)
    schedule = []
    for run in range(1, runs + 1):
        order = names.copy()
        rng.shuffle(order)
        for name in ["baseline-before", *order, "baseline-after"]:
            workloads = list(v4.PROMPTS)
            rng.shuffle(workloads)
            schedule.append({"profile": name, "run": run, "sequence": len(schedule)+1,
                             "workloads": workloads, "flags": PROFILES.get(name, BASE)})
    return {"schema": 5, "mode": mode, "runs": runs, "tokens": tokens, "order_seed": seed,
            "sampling_seed": 42, "power_limit_w": 100, "profiles": names,
            "warmup_tokens_per_server": 128, "workloads": list(v4.PROMPTS),
            "prompt_sha256": v4.plan()["prompt_sha256"], "schedule": schedule,
            "requests": len(schedule)*len(v4.PROMPTS)}


def snapshot():
    """Optional cumulative counters, queried outside the timed request."""
    rows = v4.gpu_query(("temperature.gpu", "power.limit"))
    if len(rows) != 1 or abs(float(rows[0][1])-100) > .5:
        raise RuntimeError("GPU power cap changed")
    temp = float(rows[0][0])
    try:
        raw = v4.call(["nvidia-smi", "-q", "-d", "PERFORMANCE"])
    except (RuntimeError, OSError, subprocess.TimeoutExpired):
        raw = ""
    return temp, power_counter(raw)


def power_counter(raw):
    # Active/Not Active entries are intentionally ignored; only cumulative us.
    matches = re.findall(r"^\s*SW Power Capping\s*:\s*(\d+)\s*us\s*$", raw, re.M | re.I)
    return int(matches[0]) if len(matches) == 1 else None


def counter_delta(before, after):
    if before is None or after is None:
        return None, "UNAVAILABLE"
    if after < before:
        return None, "RESET"
    return after-before, "OK"


def save_rows(out, rows):
    tmp = out/"Results.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out/"Results.csv")


def summarize(rows, settings):
    lookup = {(r["Profile"], r["Run"], r["Workload"]): r for r in rows}
    groups = []
    for name in settings["profiles"]:
        for workload in settings["workloads"]:
            pairs = []
            drift = []
            matches = 0
            for run in range(1, settings["runs"]+1):
                candidate, lo, hi = [lookup.get((p, run, workload)) for p in
                                     (name, "baseline-before", "baseline-after")]
                if not all(r and r["Status"] == "OK" for r in (candidate, lo, hi)):
                    continue
                if len({r["PromptTokens"] for r in (candidate, lo, hi)}) != 1:
                    continue
                fraction = (candidate["Sequence"]-lo["Sequence"])/(hi["Sequence"]-lo["Sequence"])
                reference = lo["Generation"]*(1-fraction)+hi["Generation"]*fraction
                delta = 100*(candidate["Generation"]/reference-1)
                drift.append(100*(hi["Generation"]/lo["Generation"]-1))
                pairs.append((candidate, delta))
                matches += candidate["OutputSHA256"] == lo["OutputSHA256"] == hi["OutputSHA256"]
            items = [r for r, _ in pairs]
            energy = [r for r in items if r["EnergyJ"] is not None and r["EnergyJ"] > 0]
            drafts = [r for r in items if r["DraftTokens"] is not None and r["AcceptedDraftTokens"] is not None]
            draft_n = sum(r["DraftTokens"] for r in drafts)
            def mean(values):
                return statistics.mean(values) if values else None
            groups.append({"profile": name, "workload": workload,
                           "paired_runs": len(pairs), "expected": settings["runs"],
                           "mean_tps": mean([r["Generation"] for r in items]),
                           "mean_delta_pct": mean([delta for _, delta in pairs]),
                           "mean_request_seconds": mean([r["Seconds"] for r in items]),
                           "mean_prompt_tps": mean([r["PromptTPS"] for r in items if r["PromptTPS"] is not None]),
                           "min_delta_pct": min((delta for _, delta in pairs), default=None),
                           "max_delta_pct": max((delta for _, delta in pairs), default=None),
                           "max_abs_baseline_drift_pct": max(map(abs, drift), default=None),
                           "drift_warning": any(abs(d) > 5 for d in drift),
                           "exact_output_matches": matches,
                           "energy_runs": len(energy),
                           "tokens_per_j": sum(r["Tokens"] for r in energy)/sum(r["EnergyJ"] for r in energy)
                               if energy and len(energy) == len(pairs) else None,
                           "draft_acceptance_pct": 100*sum(r["AcceptedDraftTokens"] for r in drafts)/draft_n
                               if draft_n > 0 and len(drafts) == len(pairs) else None,
                           "power_counter_runs": sum(r["PowerCounterStatus"] == "OK" for r in items),
                           "mean_power_cap_delta_us": mean([r["PowerCapDeltaUs"] for r in items
                                                           if r["PowerCounterStatus"] == "OK"])})
    return groups


def markdown(groups):
    def fmt(v):
        return "—" if v is None else f"{v:.2f}"
    lines = ["# Performance V5 — randomized MTP threshold sweep", "",
             "| Workload | Profile | Paired runs | t/s | Δ vs interpolated control % | Tokens/J | Acceptance % | Control drift max % | Exact match |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for g in groups:
        lines.append(f"| {g['workload']} | {g['profile']} | {g['paired_runs']}/{g['expected']} | "
                     f"{fmt(g['mean_tps'])} | {fmt(g['mean_delta_pct'])} | {fmt(g['tokens_per_j'])} | "
                     f"{fmt(g['draft_acceptance_pct'])} | {fmt(g['max_abs_baseline_drift_pct'])} | "
                     f"{g['exact_output_matches']}/{g['expected']} |")
    return "\n".join(lines + ["", "Control interpolation is by sequence, not a correction for all thermal effects.",
        "Drift above 5% is flagged; repeat before selecting a profile. Output hashes are not correctness tests.",
        "Counter deltas include sampler margins and query overhead; not decode-only. No automatic deployment."])+"\n"


def wait_ready(proc):
    deadline = time.monotonic()+180
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("Server exited; inspect private log")
        try:
            if v4.request("health", timeout=2).get("status") == "ok":
                return
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError("Server health timeout")


def main(a):
    settings = plan(a.profiles, a.runs, a.tokens, a.seed, a.mode)
    if a.plan_only:
        print(json.dumps(settings, indent=2))
        return
    v4.require_free_port()
    root = Path(a.install_root)
    exe = root/"Runtime"/"llama-server.exe"
    model = root/"Models"/"Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
    vision = root/"Models"/"Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf" if a.mode == "vision" else None
    for path in [exe, model]+([vision] if vision else []):
        if not path.is_file():
            raise FileNotFoundError(path)
    out = v4.session(ROOT/"LocalData"/"Tuning")
    private = ROOT/"LocalData"/"PerformancePrivate"/out.name
    private.mkdir(parents=True, exist_ok=False)
    inventory, helptext = v4.audit(exe, model, vision, private)
    v4.write_json(out/"RuntimeAudit.json", inventory)
    for flag in BASE:
        if flag not in helptext:
            raise RuntimeError(f"Installed runtime does not advertise {flag}")
    env, removed = isolated_env()
    settings["removed_environment_keys"] = removed
    v4.write_json(out/"RunManifest.json", settings)
    print(f"Session: {out}", flush=True)
    rows = []
    for entry in settings["schedule"]:
        v4.gpu_guard()
        v4.require_free_port()
        name, run = entry["profile"], entry["run"]
        args = [str(exe), "--host", "127.0.0.1", "--port", str(v4.PORT), "--model", str(model), "--jinja"]
        if vision:
            args += ["--mmproj", str(vision)]
        args += [x for kv in entry["flags"].items() for x in kv]
        print(f"[{entry['sequence']}/{len(settings['schedule'])}] {name}, round {run}", flush=True)
        with (private/f"{entry['sequence']:03d}-server.log").open("wb") as logs:
            proc = subprocess.Popen(args, env=env, stdout=logs, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                wait_ready(proc)
                warm = v4.request("completion", dict(prompt=v4.PROMPTS["short"], n_predict=128,
                    temperature=0, seed=42, ignore_eos=True, cache_prompt=False, stream=False))
                if warm["timings"]["predicted_n"] != 128:
                    raise RuntimeError("Incomplete warm-up")
                for workload in entry["workloads"]:
                    before_temp, before = snapshot()
                    row = v4.measure(name, workload, run, a.tokens, out)
                    after_temp, after = snapshot()
                    delta, status = counter_delta(before, after)
                    row.update(Sequence=entry["sequence"], BeforeTempC=before_temp, AfterTempC=after_temp,
                               PowerCapDeltaUs=delta, PowerCounterStatus=status)
                    rows.append(row)
                    save_rows(out, rows)
                    print(f"  {workload}: {row['Generation']:.2f} t/s | {row['TokensPerJ']} tokens/J | "
                          f"{row['Status']} | {before_temp:.1f}–{after_temp:.1f} C", flush=True)
                    v4.gpu_guard()
                    time.sleep(2)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=10)
    groups = summarize(rows, settings)
    v4.write_json(out/"PerformanceSummary.json", groups)
    (out/"PerformanceSummary.md").write_text(markdown(groups), encoding="utf-8")
    v4.write_json(out/"Completed.json", {"complete": True, "rows": len(rows),
                                        "all_requests_ok": all(r["Status"] == "OK" for r in rows)})
    print(f"Completed: {out}", flush=True)
    publish(out, a.no_publish)


def isolated_env():
    import os
    removed = sorted(k for k in os.environ if k.upper().startswith(("LLAMA_ARG_", "GGML_CUDA_"))
                     or k.upper() in ("LLAMA_MTP_CHAIN", "CUDA_VISIBLE_DEVICES"))
    return {k: v for k, v in os.environ.items() if k not in removed}, removed


def publish(out, no_publish):
    if not no_publish:
        subprocess.run(["pwsh", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        str(ROOT/"scripts"/"Publish-Experiment.ps1"), "-SessionPath", str(out)], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--install-root", default=str(v4.DEFAULT_ROOT))
    p.add_argument("--profiles")
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mode", choices=("text", "vision"), default="text")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--no-publish", action="store_true")
    a = p.parse_args()
    if not (1 <= a.runs <= 5 and 256 <= a.tokens <= 2048):
        p.error("Out of range")
    main(a)
