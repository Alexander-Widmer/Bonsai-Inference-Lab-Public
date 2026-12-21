"""V8: read-only memory and scheduling audit of a validated V7 trace pair."""
import argparse
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import re
import sqlite3
import subprocess

SPEC = importlib.util.spec_from_file_location("v7", Path(__file__).with_name("Compare-CudaTracesV7.py"))
V7 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(V7)
ROOT = V7.ROOT
TARGET = re.compile(r"mul_mat_vec_ptq1_0_pt<\(int\)([34]),\s*\(int\)4,\s*\(bool\)1,\s*\(bool\)1>")
MEMCPY = "CUPTI_ACTIVITY_KIND_MEMCPY"
MEMSET = "CUPTI_ACTIVITY_KIND_MEMSET"
SYNC = "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION"
RUNTIME = "CUPTI_ACTIVITY_KIND_RUNTIME"
DRIVER = "CUPTI_ACTIVITY_KIND_DRIVER"
COUNTER_TABLES = (
    "CUDA_UM_CPU_PAGE_FAULT_EVENTS", "CUDA_UM_GPU_PAGE_FAULT_EVENTS",
    "CUDA_GPU_MEMORY_USAGE_EVENTS", "WDDM_DMA_PACKET_START_EVENTS",
    "WDDM_DMA_PACKET_STOP_EVENTS", "WDDM_HW_QUEUE_EVENTS",
)
API = re.compile(r"^(?:cuda|cu)(?:Memcpy\w*|Memset\w*|MemAlloc\w*|MemFree\w*|Malloc\w*|Free\w*|"
                 r"MemPrefetch\w*|MemAdvise\w*|StreamSynchronize\w*|DeviceSynchronize\w*|"
                 r"CtxSynchronize\w*|EventSynchronize\w*|StreamWaitEvent\w*|GraphLaunch\w*)(?:\(.*\))?$")


class Intervals:
    """Union of half-open intervals with logarithmic overlap queries."""
    def __init__(self, pairs):
        self.ranges = []
        for a, b in sorted(pairs):
            if not isinstance(a, int) or not isinstance(b, int) or b < a:
                raise ValueError("Invalid time interval")
            if a == b:
                continue
            if self.ranges and a <= self.ranges[-1][1]:
                self.ranges[-1][1] = max(b, self.ranges[-1][1])
            else:
                self.ranges.append([a, b])
        self.starts = [a for a, _ in self.ranges]
        self.prefix = [0]
        for a, b in self.ranges:
            self.prefix.append(self.prefix[-1] + b - a)

    def until(self, t):
        i = bisect_right(self.starts, t) - 1
        if i < 0:
            return 0
        a, b = self.ranges[i]
        return self.prefix[i] + min(t - a, b - a)

    def overlap(self, a, b):
        return self.until(b) - self.until(a)

    def describe(self, origin):
        if not self.ranges:
            return None
        first, last = self.starts[0], self.ranges[-1][1]
        return {"first_relative_ns": first-origin, "last_relative_ns": last-origin,
                "span_ns": last-first, "union_ns": self.prefix[-1],
                "gap_ns": last-first-self.prefix[-1], "merged_intervals": len(self.ranges)}


def ident(s):
    return '"' + s.replace('"', '""') + '"'


def inventory(con):
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    interesting = {n for n in names if re.search(r"^WDDM_|^CUDA_UM_|^CUDA_GPU_MEMORY|^GPU_METRIC|"
                                                 r"^CUPTI_ACTIVITY_KIND_(?:MEM|SYNCHRONIZATION)", n, re.I)}
    interesting.update((MEMCPY, MEMSET, SYNC, RUNTIME, DRIVER, *COUNTER_TABLES))
    result = {}
    for name in sorted(interesting):
        if name not in names:
            result[name] = {"status": "NOT_RECORDED_OR_EXPORTED", "rows": None}
            continue
        count = con.execute(f"SELECT COUNT(*) FROM {ident(name)}").fetchone()[0]
        result[name] = {"status": "RECORDED_ROWS" if count else "NO_ROWS_IN_EXPORT",
                        "rows": count, "columns": sorted(V7.columns(con, name))}
    return result


def aggregate(con, inv, table, windows, category=None, size=None, api=False):
    info = inv[table]
    result = {"status": info["status"], "groups": []}
    if info["status"] != "RECORDED_ROWS":
        return result
    cols = set(info["columns"])
    required = {"start", "end"} | ({category} if category else set()) | ({size} if size else set())
    if not required <= cols or (api and not {"id", "value"} <= V7.columns(con, "StringIds")):
        result["status"] = "UNSUPPORTED_SCHEMA"
        return result
    # For CUDA activity tables, sum individual durations; do not mistake them for wall time.
    fields = ['t."start"', 't."end"', "s.value" if api else
              (f"t.{ident(category)}" if category else "NULL"),
              f"t.{ident(size)}" if size else "NULL",
              't."migrationCause"' if "migrationCause" in cols else "NULL"]
    sql = f"SELECT {', '.join(fields)} FROM {ident(table)} t"
    if api:
        sql += ' LEFT JOIN StringIds s ON t."nameId"=s.id'
    groups = defaultdict(lambda: {"durations": [], "bytes": 0, "unknown_bytes": 0,
                                  "overlap": {k: [0, 0] for k in windows}, "migration_codes": defaultdict(int)})
    ignored = 0
    for a, b, key, n, migration in con.execute(sql):
        if api:
            if not isinstance(key, str) or not API.fullmatch(key):
                ignored += 1
                continue
            key = key.partition("(")[0]  # Never publish raw argument strings.
        elif key is not None and not isinstance(key, int):
            raise ValueError(f"Unexpected {table} category")
        if not isinstance(a, int) or not isinstance(b, int) or b < a:
            raise ValueError(f"Invalid {table} interval")
        g = groups[key]
        g["durations"].append(b-a)
        if size:
            if n is None:
                g["unknown_bytes"] += 1
            elif isinstance(n, int) and n >= 0:
                g["bytes"] += n
            else:
                raise ValueError(f"Invalid {table} byte count")
        if migration is not None:
            if not isinstance(migration, int):
                raise ValueError("Invalid migration code")
            g["migration_codes"][str(migration)] += 1
        for label, window in windows.items():
            overlap = window.overlap(a, b)
            if overlap:
                g["overlap"][label][0] += 1
                g["overlap"][label][1] += overlap
    for key, g in sorted(groups.items(), key=lambda item: str(item[0])):
        result["groups"].append({"category": key, "timing": V7.distribution(g["durations"]),
                                 "bytes": g["bytes"] if size and not g["unknown_bytes"] else None,
                                 "unknown_byte_rows": g["unknown_bytes"] if size else None,
                                 "migration_cause_codes": dict(g["migration_codes"]) if "migrationCause" in cols else None,
                                 "overlap": {k: {"events": v[0], "summed_overlap_ns": v[1]}
                                             for k, v in g["overlap"].items()}})
    result["excluded_api_rows"] = ignored if api else None
    return result


def analyze(db, expected, target_names, source_label):
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        con.execute("PRAGMA query_only=ON")
        con.execute("PRAGMA trusted_schema=OFF")
        inv = inventory(con)
        all_pairs, targets = [], defaultdict(list)
        sql = ('SELECT k."start",k."end",s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k '
               'LEFT JOIN StringIds s ON k.demangledName=s.id')
        for a, b, name in con.execute(sql):
            if not isinstance(a, int) or not isinstance(b, int) or b < a or not isinstance(name, str):
                raise ValueError("Invalid kernel record")
            all_pairs.append((a,b))
            if name in target_names:
                targets[target_names[name]["label"]].append((a,b))
        if len(all_pairs) != expected["calls"] or sum(b-a for a,b in all_pairs) != expected["total_ns"]:
            raise ValueError("V6 kernel census mismatch")
        if not all_pairs:
            raise ValueError("Empty trace")
        for entry in target_names.values():
            pairs = targets[entry["label"]]
            observed = (len(pairs), sum(b-a for a,b in pairs))
            evidence = entry[source_label]
            if observed != (evidence["calls"], evidence["total_ns"]):
                raise ValueError("V7 target kernel census mismatch")
        origin = min(a for a, _ in all_pairs)
        windows = {key: Intervals(value) for key,value in targets.items()}
        # Do not imply GPU idle: gaps only mean no recorded kernel in this export.
        return {"kernel_timeline": Intervals(all_pairs).describe(origin),
                "targets": {k: v.describe(origin) for k,v in windows.items()},
                "inventory": inv,
                "memcpy": aggregate(con, inv, MEMCPY, windows, "copyKind", "bytes"),
                "memset": aggregate(con, inv, MEMSET, windows, size="bytes"),
                "synchronization": aggregate(con, inv, SYNC, windows, "syncType"),
                "runtime_api": aggregate(con, inv, RUNTIME, windows, "nameId", api=True),
                "driver_api": aggregate(con, inv, DRIVER, windows, "nameId", api=True)}


def markdown(meta, result):
    lines = ["# Offline CUDA memory and scheduling audit (V8)", "",
             f"V7 source session: {meta['v7_session']}. Fast: {meta['fast_session']}; slow: {meta['slow_session']}.",
             "No new GPU execution. All timings include the recorded full trace, including initialization.", "",
             "| Evidence table | Fast rows/status | Slow rows/status |", "|---|---:|---:|"]
    f, s = result["fast"], result["slow"]
    for name in sorted(f["inventory"].keys() | s["inventory"].keys()):
        def status(trace):
            row = trace["inventory"].get(name, {})
            return str(row["rows"]) if row.get("rows") is not None else "not recorded/exported"
        lines.append(f"| {name} | {status(f)} | {status(s)} |")
    lines += ["", "| Recorded event category | Fast | Slow |",
              "|---|---:|---:|"]
    for key in ("memcpy", "memset", "synchronization", "runtime_api", "driver_api"):
        def brief(trace):
            row = trace[key]
            if row["status"] != "RECORDED_ROWS":
                return row["status"]
            groups = row["groups"]
            return f"{sum(g['timing']['calls'] for g in groups)} calls / {sum(g['timing']['total_ns'] for g in groups)/1e6:.3f} ms"
        lines.append(f"| {key} | {brief(f)} | {brief(s)} |")
    lines += ["", "Per-category durations, bytes, numeric CUDA enum codes and target-kernel time intersections "
              "are in PerformanceSummary.json. API/event sums can overlap and are not wall-clock time.",
              "Target overlap is temporal only; neither attribution nor causation is established. "
              "No WDDM event interpretation is attempted. Missing or empty tables cannot rule out paging, migration, "
              "residency pressure or scheduling delays. Kernel gaps are not GPU-idle measurements. "
              "No hardware counters or memory addresses are inferred. Raw reports remain private."]
    return "\n".join(lines)+"\n"


def main(args, root=ROOT):
    if not V7.SESSION.fullmatch(args.v7_session):
        raise ValueError("Invalid V7 session timestamp")
    base = root / "LocalData" / "Tuning" / args.v7_session
    meta = V7.read_json(base / "RunManifest.json")
    done = V7.read_json(base / "Completed.json")
    summary = V7.read_json(base / "PerformanceSummary.json")
    if (meta.get("schema") != 7 or summary.get("kind") != "cuda-offline-v7"
            or done.get("complete") is not True or done.get("profiled") is not False
            or done.get("tool") != "offline-sqlite"):
        raise ValueError("Expected completed V7 offline session")
    fast, slow = meta["fast_session"], meta["slow_session"]
    if fast == slow or [s["session"] for s in meta["sources"]] != [fast, slow]:
        raise ValueError("Invalid V7 source order")
    mf, ef = V7.read_source(root, fast)
    ms, es = V7.read_source(root, slow)
    V7.validate_pair(mf, ms)
    if (meta["source_flags"] != mf["flags"] or meta["artifact_hashes"] != mf["artifacts"]
            or meta["prompt_sha256"] != mf["prompt_sha256"]
            or meta["completion_evidence"] != {"fast": mf["completion_evidence"], "slow": ms["completion_evidence"]}):
        raise ValueError("V7/V6 manifest evidence mismatch")
    targets = {}
    for row in summary["data"]["kernels"]:
        match = TARGET.search(row["name"])
        if match:
            label = "ptq"+match.group(1)+"-4-true-true"
            targets[row["name"]] = {"label": label, "fast": row["fast"], "slow": row["slow"]}
    if len(targets) != 2 or {x["label"] for x in targets.values()} != {"ptq3-4-true-true", "ptq4-4-true-true"}:
        raise ValueError("Expected exact V7 hotspot pair")
    result = {}
    private_root = (root / "LocalData" / "ProfilingPrivate").resolve()
    for label, name, expected, source in zip(("fast","slow"), (fast,slow), (ef,es), meta["sources"]):
        folder = (private_root / name).resolve()
        if folder.parent != private_root:
            raise ValueError("Unexpected private trace path")
        db, report = folder / "trace.sqlite", folder / "trace.nsys-rep"
        if any((folder / ("trace.sqlite"+suffix)).exists() for suffix in ("-wal", "-journal", "-shm")):
            raise ValueError("SQLite has active sidecars; close trace writers before analysis")
        if V7.sha(db) != source["sqlite_sha256"] or V7.sha(report) != source["nsys_rep_sha256"]:
            raise ValueError("V7 source hash mismatch")
        print(f"Auditing existing {label} trace: {name}", flush=True)
        result[label] = analyze(db, expected, targets, label)
        if V7.sha(db) != source["sqlite_sha256"]:
            raise ValueError("SQLite changed during analysis")
    metadata = {"schema": 8, "mode": "offline-memory-scheduling-audit",
                "v7_session": args.v7_session, "fast_session": fast, "slow_session": slow,
                "sources": meta["sources"], "v7_summary_sha256": V7.sha(base / "PerformanceSummary.json"),
                "scope": "existing read-only full traces; no GPU work; event inventory not proof of residency"}
    out = root / "LocalData" / "Tuning" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out.mkdir(parents=True, exist_ok=False)
    def save(name, value):
        (out / name).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    save("RunManifest.json", metadata)
    save("PerformanceSummary.json", {"kind": "cuda-offline-v8", "data": result})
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
    parser.add_argument("--v7-session", required=True)
    parser.add_argument("--no-publish", action="store_true")
    main(parser.parse_args())
