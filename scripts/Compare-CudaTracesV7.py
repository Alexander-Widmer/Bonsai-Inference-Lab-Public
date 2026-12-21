"""Offline comparison of previously recorded Nsight Systems CUDA node traces."""
import argparse
from collections import defaultdict
from contextlib import closing
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
TABLE = "CUPTI_ACTIVITY_KIND_KERNEL"
GEOMETRY = ("gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ")
RESOURCES = ("registersPerThread", "staticSharedMemory", "dynamicSharedMemory",
             "localMemoryPerThread", "localMemoryTotal", "sharedMemoryExecuted",
             "launchType", "cacheConfig")
CONTEXT = ("deviceId", "contextId", "streamId", "graphNodeId")
FIELDS = GEOMETRY + RESOURCES
NAME = "mul_mat_vec_ptq1_0_pt"
SESSION = re.compile(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\Z")
SHA = re.compile(r"[0-9a-f]{64}\Z")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_source(root, name):
    if not SESSION.fullmatch(name):
        raise ValueError("Invalid source session timestamp")
    source = root / "LocalData" / "Tuning" / name
    completed = read_json(source / "Completed.json")
    manifest = read_json(source / "RunManifest.json")
    summary = read_json(source / "PerformanceSummary.json")
    if (completed.get("complete") is not True or completed.get("profiled") is not True
            or completed.get("tool") != "systems" or manifest.get("tool") != "systems"
            or manifest.get("cuda_graph_trace") != "node"
            or summary.get("kind") != "cuda-profiling-v6"):
        raise ValueError(f"{name}: expected completed V6 Systems node trace")
    return manifest, summary["data"]["cuda_gpu_kern_sum"]


def validate_pair(left, right):
    # Same profile, prompt, output, binaries, device and capture settings.
    for key in ("flags", "artifacts", "prompt_sha256", "workload", "tokens", "seed",
                "temperature", "runtime_version", "tool_version", "gpu", "target",
                "capture_seconds", "clock_control", "cache_control", "removed_environment_keys"):
        if key not in left or left[key] != right.get(key):
            raise ValueError(f"Source manifests differ or lack field: {key}")
    if not left["artifacts"] or not SHA.fullmatch(left["prompt_sha256"]):
        raise ValueError("Missing artifact or prompt provenance")
    le, re_ = left["completion_evidence"], right["completion_evidence"]
    for key in ("prompt_tokens", "completion_tokens", "draft_tokens",
                "accepted_draft_tokens", "output_sha256"):
        if le.get(key) is None or le[key] != re_.get(key):
            raise ValueError(f"Nonmatching completion evidence: {key}")
    if not SHA.fullmatch(le["output_sha256"]) or le["completion_tokens"] != left["tokens"]:
        raise ValueError("Invalid completion evidence")


def ensure_sqlite(private):
    trace = private / "trace.nsys-rep"
    db = private / "trace.sqlite"
    if not trace.is_file() or not trace.stat().st_size:
        raise ValueError(f"Missing original trace: {private.name}")
    if not db.exists():
        # Export only existing data. No launch, attach, or GPU sampling.
        print(f"Exporting existing trace to SQLite: {private.name}", flush=True)
        subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite=false",
                        str(trace)], cwd=private, check=True, timeout=300)
    if not db.is_file() or not db.stat().st_size:
        raise ValueError(f"Missing or empty SQLite export: {private.name}")
    return db


def columns(con, table):
    return {r[1] for r in con.execute(f'PRAGMA table_info("{table}")')}


def quantile(values, p):
    index = (len(values) - 1) * p
    lo = int(index)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def distribution(values):
    if not values:
        return None
    values = sorted(values)
    return {"calls": len(values), "total_ns": sum(values), "min_ns": values[0],
            "median_ns": statistics.median(values), "p95_ns": quantile(values, .95),
            "max_ns": values[-1], "mean_ns": statistics.mean(values)}


def read_trace(db, expected):
    groups = defaultdict(list)
    kernels = defaultdict(list)
    first_last = {}
    contexts = defaultdict(lambda: [set() for _ in CONTEXT])
    order = hashlib.sha256()
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        con.execute("PRAGMA query_only=ON")
        con.execute("PRAGMA trusted_schema=OFF")
        fields = columns(con, TABLE)
        required = {"start", "end", "demangledName", *GEOMETRY}
        if not required <= fields or not {"id", "value"} <= columns(con, "StringIds"):
            raise ValueError("Unsupported SQLite export schema: missing required kernel columns or string table")
        optional = [name for name in RESOURCES + CONTEXT if name in fields]
        query_fields = ", ".join(f'k."{name}"' if name in fields else "NULL"
                                 for name in FIELDS + CONTEXT)
        origin = con.execute(f'SELECT MIN("start") FROM "{TABLE}"').fetchone()[0]
        if origin is None:
            raise ValueError("Empty kernel trace")
        sql = (f'SELECT k."start", k."end", s.value, {query_fields} '
               f'FROM "{TABLE}" k LEFT JOIN StringIds s ON k.demangledName=s.id '
               'ORDER BY k."start", k."end", k.demangledName')
        count = total = 0
        for start, end, name, *data in con.execute(sql):
            if not isinstance(name, str) or not isinstance(start, int) or not isinstance(end, int) or end < start:
                raise ValueError("Invalid CUDA kernel record or unresolved name")
            duration = end - start
            count += 1
            total += duration
            if NAME not in name:
                continue
            shape = tuple(data[:len(FIELDS)])
            if any(not isinstance(v, int) or v <= 0 for v in shape[:len(GEOMETRY)]):
                raise ValueError("Missing or invalid launch geometry")
            if any(v is not None and not isinstance(v, int) for v in shape[len(GEOMETRY):]):
                raise ValueError("Invalid kernel resource metadata")
            key = (name, shape)
            groups[key].append(duration)
            kernels[name].append(duration)
            if key not in first_last:
                first_last[key] = [start-origin, end-origin]
            else:
                first_last[key][1] = max(first_last[key][1], end-origin)
            for i, value in enumerate(data[len(FIELDS):]):
                if value is not None:
                    contexts[key][i].add(value)
            # Sequence fingerprint ignores timing and process-specific IDs. Tied timestamps
            # are not proof of strict launch order; compare shape counts independently.
            order.update(json.dumps(key, separators=(",", ":")).encode("utf-8") + b"\n")
    if count != expected["calls"] or total != expected["total_ns"]:
        raise ValueError(f"SQLite/report census mismatch: {count}/{expected['calls']} calls, "
                         f"{total}/{expected['total_ns']} ns. Do not publish mismatched data.")
    for entry in expected["top"]:
        if NAME in entry["name"]:
            actual = kernels.get(entry["name"], [])
            if len(actual) != entry["calls"] or sum(actual) != entry["total_ns"]:
                raise ValueError("SQLite/report PTQ kernel mismatch")
    if not groups:
        raise ValueError("No PTQ1_0 kernels found")
    if len(groups) > 500:
        raise ValueError("Too many unique PTQ launch signatures for compact publication")
    details = {}
    for key, durations in groups.items():
        details[key] = {"timing": distribution(durations),
                        "first_relative_ns": first_last[key][0],
                        "last_relative_ns": first_last[key][1],
                        "distinct_ids": {name: len(contexts[key][i]) if contexts[key][i] else None
                                         for i, name in enumerate(CONTEXT)}}
    return {"calls": count, "total_ns": total, "optional_columns": optional,
            "ptq_calls": sum(len(v) for v in kernels.values()),
            "ptq_total_ns": sum(sum(v) for v in kernels.values()),
            "ordered_signature_sha256": order.hexdigest(),
            "kernels": {k: distribution(v) for k, v in kernels.items()},
            "groups": details}


def ratio(a, b):
    if not a or not b or not a["total_ns"]:
        return None
    return b["total_ns"] / a["total_ns"]


def compare(fast, slow):
    def counts(table):
        return {key: value["timing"]["calls"] for key, value in table["groups"].items()}
    def geometry_counts(table):
        result = defaultdict(int)
        for (name, shape), value in table["groups"].items():
            result[(name, shape[:len(GEOMETRY)])] += value["timing"]["calls"]
        return dict(result)
    kernels = []
    for name in sorted(fast["kernels"].keys() | slow["kernels"].keys()):
        a, b = fast["kernels"].get(name), slow["kernels"].get(name)
        kernels.append({"name": name, "fast": a, "slow": b,
                        "slow_fast_total_ratio": ratio(a, b),
                        "delta_ns": (b or {}).get("total_ns", 0) - (a or {}).get("total_ns", 0)})
    groups = []
    for key in fast["groups"].keys() | slow["groups"].keys():
        a, b = fast["groups"].get(key), slow["groups"].get(key)
        groups.append({"name": key[0], "launch": dict(zip(FIELDS, key[1])),
                       "fast": a, "slow": b,
                       "slow_fast_total_ratio": ratio(a["timing"] if a else None,
                                                      b["timing"] if b else None)})
    groups.sort(key=lambda g: (g["name"], json.dumps(g["launch"], sort_keys=True)))
    kernels.sort(key=lambda k: (-k["delta_ns"], k["name"]))
    # Null and absent values are never treated as measured zeros.
    metadata_complete = all(set(RESOURCES[:3]) <= set(t["optional_columns"])
                            and all(all(v is not None for v in key[1][6:9])
                                    for key in t["groups"]) for t in (fast, slow))
    return {"same_optional_columns": fast["optional_columns"] == slow["optional_columns"],
            "required_resource_metadata_complete": metadata_complete,
            "same_geometry_counts": geometry_counts(fast) == geometry_counts(slow),
            "same_signature_counts": counts(fast) == counts(slow),
            "same_ordered_signature_hash": fast["ordered_signature_sha256"] == slow["ordered_signature_sha256"],
            "kernels": kernels, "launch_groups": groups}


def markdown(meta, result):
    lines = ["# Offline CUDA launch-shape comparison (V7)", "",
             f"Fast source: {meta['fast_session']}; slow source: {meta['slow_session']}.",
             "No CUDA workload was launched. Whole-trace aggregate timing includes startup and prefill.",
             "", f"- Same grid/block geometry counts: {result['same_geometry_counts']}",
             f"- Same observed launch signature counts: {result['same_signature_counts']}",
             f"- Same ordered signature fingerprint: {result['same_ordered_signature_hash']}",
             f"- Core resource metadata complete: {result['required_resource_metadata_complete']}",
             "", "| Kernel | Fast calls | Slow calls | Fast ms | Slow ms | Slow/Fast |",
             "|---|---:|---:|---:|---:|---:|"]
    for k in result["kernels"][:20]:
        # Names are compiler symbols; escape Markdown table pipes.
        name, sep, _ = k["name"].partition(">(const")
        name = (name + (">" if sep else "")).replace("|", "\\|")
        a, b = k["fast"], k["slow"]
        x = lambda v: f"{v['total_ns']/1e6:.3f}" if v else "n/a"
        r = k["slow_fast_total_ratio"]
        lines.append(f"| `{name}` | {(a or {}).get('calls', 0)} | {(b or {}).get('calls', 0)} | "
                     f"{x(a)} | {x(b)} | {f'{r:.3f}' if r is not None else 'n/a'} |")
    lines += ["", "Full launch groups, distributions, relative timing ranges and distinct context/stream counts "
              "are in PerformanceSummary.json.",
              "Relative time starts at the first recorded kernel, not at inference start. "
              "No phase boundaries, live arguments, occupancy, GPU clocks or hardware counters are inferred.",
              "Same launch geometry does not prove identical live tensor addresses, residency or instruction paths.",
              "Missing optional metadata is null; raw SQLite and trace files remain private."]
    return "\n".join(lines) + "\n"


def main(args, root=ROOT):
    if args.fast == args.slow:
        raise ValueError("Choose two distinct source sessions")
    mf, ef = read_source(root, args.fast)
    ms, es = read_source(root, args.slow)
    validate_pair(mf, ms)
    private = root / "LocalData" / "ProfilingPrivate"
    traces = []
    provenance = []
    for name, expected in ((args.fast, ef), (args.slow, es)):
        folder = (private / name).resolve()
        if folder.parent != private.resolve():
            raise ValueError("Unexpected private trace path")
        db = ensure_sqlite(folder)
        before = sha(db)
        trace = read_trace(db, expected)
        if before != sha(db):
            raise ValueError("SQLite changed during analysis")
        traces.append(trace)
        provenance.append({"session": name, "sqlite_sha256": before,
                           "nsys_rep_sha256": sha(folder / "trace.nsys-rep")})
    result = compare(*traces)
    metadata = {"schema": 7, "mode": "offline-systems-node-comparison",
                "fast_session": args.fast, "slow_session": args.slow,
                "sources": provenance, "source_flags": mf["flags"],
                "artifact_hashes": mf["artifacts"], "prompt_sha256": mf["prompt_sha256"],
                "completion_evidence": {"fast": mf["completion_evidence"], "slow": ms["completion_evidence"]},
                "scope": "cold full trace; relative origin first kernel; no phase markers or new GPU work"}
    # No raw records, source paths, or process IDs leave the private directories.
    totals = [{k: v for k, v in t.items() if k not in ("kernels", "groups")} for t in traces]
    out = root / "LocalData" / "Tuning" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out.mkdir(parents=True, exist_ok=False)
    def save(name, data):
        (out / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    save("RunManifest.json", metadata)
    save("PerformanceSummary.json", {"kind": "cuda-offline-v7", "data": {"totals": totals, **result}})
    report = markdown(metadata, result)
    (out / "PerformanceSummary.md").write_text(report, encoding="utf-8")
    save("Completed.json", {"complete": True, "tool": "offline-sqlite", "profiled": False})
    print(report, flush=True)
    print(f"Completed: {out}", flush=True)
    if not args.no_publish:
        subprocess.run(["pwsh", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        str(root / "scripts" / "Publish-Experiment.ps1"), "-SessionPath", str(out)],
                       check=True, cwd=root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", required=True, help="Timestamp of completed fast V6 node session")
    parser.add_argument("--slow", required=True, help="Timestamp of completed slow V6 node session")
    parser.add_argument("--no-publish", action="store_true")
    main(parser.parse_args())
