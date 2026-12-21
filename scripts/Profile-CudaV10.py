"""Bounded Nsight Compute hardware-counter study of V9 PTQ1_0 candidates."""
import argparse
import codecs
import csv
import importlib.util
import http.client
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import time

def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

v6 = load_module("v6", "Profile-CudaV6.py")
v9 = load_module("v9", "Analyze-CudaBinaryV9.py")
v4, v5, ROOT = v6.v4, v6.v5, v6.ROOT
TARGETS = {
    "gate3": (3, 4, 1, 1), "gate4": (4, 4, 1, 1),
    "control3": (3, 4, 1, 0), "control4": (4, 4, 1, 0),
}
# Full Itanium device symbol observed in the actual pinned V9 resource dump.
ABI = "EEvPKvS1_31ggml_cuda_mm_fusion_args_devicePfiiiiii5uint3S4_bPKcii"
LOCAL_LOAD = "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"
LOCAL_STORE = "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"
REQUIRED = (LOCAL_LOAD, LOCAL_STORE, "gpu__time_duration.sum")
OPTIONAL = (
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes_read.sum", "dram__bytes_write.sum",
    "l1tex__t_sector_hit_rate.pct", "lts__t_sector_hit_rate.pct",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_wait_per_warp_active.pct",
)
LAUNCH = {
    "launch__grid_dim_x": "gridX", "launch__grid_dim_y": "gridY", "launch__grid_dim_z": "gridZ",
    "launch__block_dim_x": "blockX", "launch__block_dim_y": "blockY", "launch__block_dim_z": "blockZ",
    "launch__registers_per_thread": "registersPerThread",
    "launch__shared_mem_per_block_static": "staticSharedMemory",
    "launch__shared_mem_per_block_dynamic": "dynamicSharedMemory",
}
DEADLINE = 300


def symbol(target):
    n, rows, fusion, gate = TARGETS[target]
    return f"_Z21mul_mat_vec_ptq1_0_ptILi{n}ELi{rows}ELb{fusion}ELb{gate}" + ABI


def plan(a):
    if not v9.V7.SESSION.fullmatch(a.v9_session):
        raise ValueError("Invalid V9 session timestamp")
    targets = list(TARGETS) if a.targets == "all" else a.targets.split(",")
    if not targets or len(set(targets)) != len(targets) or not set(targets) <= TARGETS.keys():
        raise ValueError("Targets must be gate3,gate4,control3,control4 or all")
    if not 1 <= a.runs <= 3 or not 0 <= a.skip <= 32:
        raise ValueError("Runs must be 1–3; skip must be 0–32")
    rng = random.Random(42)
    schedule = []
    for run in range(1, a.runs + 1):
        order = targets.copy()
        rng.shuffle(order)
        schedule += [{"target": t, "run": run, "binary_symbol_sha256": v9.symbol_hash(symbol(t))}
                     for t in order]
    return {"schema": 10, "v9_session": a.v9_session, "power_limit_w": 100,
            "workload": "short", "tokens": 256, "seed": 42, "temperature": 0,
            "flags": {**v5.BASE, "--spec-draft-n-max": "2"},
            "prompt_sha256": v4.plan()["prompt_sha256"]["short"],
            "schedule": schedule, "launch_skip": a.skip, "launch_count": 1,
            "max_attempt_seconds": DEADLINE, "clock_control": "none", "cache_control": "none",
            "pipeline_boost_state": "dynamic", "graph_profiling": "node",
            "replay_mode": "kernel", "required_metrics": list(REQUIRED),
            "optional_metrics": list(OPTIONAL), "scope": "one matching invocation per fresh server; "
            "stop after collection; no full completion or decode phase claim"}


def evidence(root, settings):
    p = root/"LocalData"/"Tuning"/settings["v9_session"]
    m = v9.V7.read_json(p/"RunManifest.json")
    c = v9.V7.read_json(p/"Completed.json")
    s = v9.V7.read_json(p/"PerformanceSummary.json")
    if (m.get("schema") != 9 or m.get("parser_revision") != "v9.1-multicandidate"
            or c.get("complete") is not True or c.get("profiled") is not False
            or c.get("tool") != "offline-cuobjdump" or s.get("kind") != "cuda-offline-v9"):
        raise ValueError("Expected completed V9.1 binary audit")
    meta, variants = v9.provenance(root, m["v8_session"])
    for key in ("v7_session", "source_trace_sessions", "expected_dll", "runtime_version",
                "architecture", "source", "v7_summary_sha256"):
        if m.get(key) != meta[key]:
            raise ValueError("V9 provenance mismatch: " + key)
    source, _ = v9.V7.read_source(root, meta["source_trace_sessions"][0])
    for field in ("flags", "workload", "tokens", "seed", "temperature", "prompt_sha256"):
        if source[field] != settings[field]:
            raise ValueError("V10 profile differs from matched traces: " + field)
    selected = {}
    for target in {x["target"] for x in settings["schedule"]}:
        key = TARGETS[target]
        matches = [r for r in s["data"]["variants"] if tuple(r["template"]) == key]
        if len(matches) != 1:
            raise ValueError("Missing/duplicate V9 candidate: " + target)
        row = matches[0]
        expected = v9.symbol_hash(symbol(target))
        if (row["candidate_status"] != "REPEATED_SAME_OBSERVED_RECORDS"
                or row["missing_sass_symbol_sha256"]
                or len(row["resource_candidates"]) != 1 or len(row["sass_candidates"]) != 1
                or any(c[0]["binary_symbol_sha256"] != expected
                       for c in (row["resource_candidates"], row["sass_candidates"]))):
            raise ValueError("Ambiguous or wrong V9 symbol: " + target)
        selected[target] = {"shapes": [{k: g["launch"][k] for k in LAUNCH.values()}
                                        for g in variants[key]],
                            "v9_static_resources": row["static_resources"],
                            "v9_slots": row["static_instruction_slots"],
                            "v9_ldl": row["base_opcode_counts"].get("LDL", 0),
                            "v9_stl": row["base_opcode_counts"].get("STL", 0)}
    settings["v9_summary_sha256"] = v4.sha(p/"PerformanceSummary.json")
    settings["source_trace_sessions"] = meta["source_trace_sessions"]
    settings["expected_artifacts"] = source["artifacts"]
    settings["expected_shapes"] = selected
    settings["source_runtime_version"] = source["runtime_version"]
    return source


def metric_plan(raw):
    # Match full names only, not substrings or other suffixes.
    available = set(re.findall(r"\b[A-Za-z0-9]+__[A-Za-z0-9_.]+\b", raw))
    missing = sorted(set(REQUIRED) - available)
    if missing:
        raise ValueError("Installed NCU did not advertise mandatory metrics: " + ", ".join(missing))
    return [m for m in (*REQUIRED, *OPTIONAL) if m in available]


def profiler_args(settings, target, metrics, report, expected_symbol=None):
    return ["--config-file", "off", "--mode", "launch-and-attach",
            "--devices", "0", "--replay-mode", "kernel", "--graph-profiling", "node",
            "--clock-control", "none", "--cache-control", "none", "--pipeline-boost-state", "dynamic",
            "--kernel-name-base", "mangled", "--kernel-name", expected_symbol or symbol(target),
            "--launch-skip", str(settings["launch_skip"]), "--launch-count", "1",
            "--kill", "yes", "--check-exit-code", "no",
            "--metrics", ",".join([*metrics, *LAUNCH]), "--export", str(report)]


def scalar(raw):
    raw = raw.strip()
    # Swiss locale may group thousands with an ASCII or typographic apostrophe.
    # Only remove a single consistent separator used in complete groups of
    # three digits. Never guess a decimal comma, instance list or other format.
    for separator in ("'", "\u2019", "\u00a0", "\u202f", " "):
        if separator in raw:
            if not re.fullmatch(r"[-+]?[0-9]{1,3}(?:" + re.escape(separator)
                                + r"[0-9]{3})+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?", raw):
                return None
            raw = raw.replace(separator, "")
            break
    if not re.fullmatch(r"[-+]?[0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?", raw):
        return None
    value = float(raw)
    return value if math.isfinite(value) and value >= 0 else None


def decode_raw(data):
    """Decode native Windows exports strictly; preserve the encoding in results."""
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16"), "utf-16"
    try:
        return data.decode("utf-8-sig"), "utf-8-sig" if data.startswith(codecs.BOM_UTF8) else "utf-8"
    except UnicodeDecodeError:
        # NCU 2026.4 emitted byte 0x92 on the de-CH workstation. CP1252
        # decodes that as a typographic apostrophe, not a replacement character.
        if data.startswith(codecs.BOM_UTF8):
            raise
        return data.decode("cp1252"), "cp1252"


def parse_raw(raw, target, metrics, shapes, expected_symbol=None, required_metrics=REQUIRED):
    """Parse NCU wide raw CSV: header, units row, exactly one matching launch."""
    if "gpu__time_duration.sum" not in required_metrics or not set(required_metrics) <= set(metrics):
        raise ValueError("Invalid mandatory metric set")
    header = units = None
    rows = []
    required_columns = {"ID", "Kernel Name", *LAUNCH, *required_metrics}
    candidate_headers = []
    for cells in csv.reader(io.StringIO(raw)):
        if {"ID", "Kernel Name"} <= set(cells):
            candidate_headers.append(set(cells))
        if required_columns <= set(cells):
            if header is not None or len(cells) != len(set(cells)):
                raise ValueError("Repeated/duplicate NCU raw header")
            header = cells
            continue
        if header is None or len(cells) != len(header):
            continue
        row = dict(zip(header, cells))
        if units is None and not row["ID"].strip() and not row["Kernel Name"].strip():
            units = row
        elif row["ID"].strip().isdigit() or row["Kernel Name"].strip():
            rows.append(row)
    if header is None and candidate_headers:
        closest = max(candidate_headers, key=lambda h: len(h & required_columns))
        raise ValueError("Missing required NCU raw columns: " + ", ".join(sorted(required_columns-closest)))
    if units is None or len(rows) != 1:
        raise ValueError(f"Expected units and precisely one NCU raw launch row; found {len(rows)} rows; "
                         f"header={header is not None}; units={units is not None}")
    row = rows[0]
    if row["Kernel Name"].strip() != (expected_symbol or symbol(target)):
        raise ValueError("NCU raw launch has wrong full mangled symbol")
    geometry = {}
    for metric, key in LAUNCH.items():
        value = scalar(row[metric])
        if value is None or not value.is_integer():
            raise ValueError(f"Invalid launch metadata: {metric} = {row[metric]!r}")
        geometry[key] = int(value)
    if shapes is None and expected_symbol is None:
        raise ValueError("Explicit symbol required for unpinned launch geometry")
    if any(geometry[k] <= 0 for k in ("gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ", "registersPerThread")):
        raise ValueError("Invalid nonpositive launch dimension/register count")
    if shapes is not None and geometry not in shapes:
        raise ValueError("NCU launch shape does not match V7: " + str(geometry))
    values = {m: {"value": scalar(row.get(m, "")), "unit": units.get(m, "")} for m in metrics}
    invalid = [f"{m}={row.get(m, '')!r}" for m in required_metrics if values[m]["value"] is None]
    if invalid:
        raise ValueError("Mandatory hardware counters missing/not numeric: " + ", ".join(invalid))
    if values["gpu__time_duration.sum"]["value"] <= 0:
        raise ValueError("Invalid measured kernel duration")
    return {"target": target, "launch": geometry,
            "binary_symbol_sha256": v9.symbol_hash(expected_symbol or symbol(target)), "metrics": values}


def bounded_capture(args, log, env, settings, on_ready=None, cwd=None):
    """NCU ends its own server after one selected launch. Request interruption is expected."""
    start = time.monotonic()
    with log.open("wb") as stream:
        proc = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, env=env, **({"cwd": cwd} if cwd is not None else {}))
        try:
            # Never accept a startup-only capture. v5.wait_ready is bounded to 180 s.
            v5.wait_ready(proc)
            if proc.poll() is not None:
                raise RuntimeError("Selected launch happened during startup")
            if on_ready is not None:
                on_ready()
            print("Isolated server ready; issuing native completion (intentional early stop)", flush=True)
            try:
                v4.request("completion", v6.completion_body(settings),
                           timeout=max(1, min(120, DEADLINE - (time.monotonic() - start) - 20)))
                request_status = "RETURNED_BEFORE_PROFILER_EXIT"
            except (OSError, ValueError, http.client.HTTPException):
                request_status = "INTERRUPTED_BY_PROFILER_OR_TRANSPORT"
            remaining = DEADLINE - (time.monotonic() - start)
            if request_status == "RETURNED_BEFORE_PROFILER_EXIT":
                remaining = min(remaining, 30)
            if remaining <= 0 or proc.wait(timeout=max(1, remaining)) != 0:
                raise RuntimeError("NCU capture failed or exceeded deadline")
        finally:
            v6.terminate_owned(proc)
    v4.require_free_port()
    return request_status


def guard_tools(helptext, args):
    missing = sorted({f for f in args if f.startswith("--") and not v6.has_option(helptext, f)})
    if missing:
        raise RuntimeError("Installed tool does not advertise: " + ", ".join(missing))


def gpu_samples(out, sampler, start):
    rows = sampler.rows
    if not rows or any(abs(v6.number(c[2])-100) > .5 for _, c in rows):
        raise RuntimeError("GPU cap/telemetry validation failed; no completed result")
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["relative_seconds", *v4.GPU_FIELDS])
        writer.writerows((round(t-start, 6), *c) for t, c in rows)



IMPORT_ARGS = ["--config-file", "off", "--import", "report", "--page", "raw", "--csv",
               "--print-units", "base", "--print-fp", "--print-kernel-base", "mangled"]


def find_report(trace):
    """NCU 2025.4+ can automatically append the compressed .ncu-repz extension."""
    candidates = [trace.with_suffix(ext) for ext in (".ncu-rep", ".ncu-repz")]
    present = [p for p in candidates if p.exists()]
    if len(present) > 1:
        raise ValueError("Ambiguous NCU report formats: " + trace.name)
    if not present:
        raise FileNotFoundError("No .ncu-rep or .ncu-repz report: " + trace.name)
    if not present[0].is_file() or not present[0].stat().st_size:
        raise ValueError("Empty or invalid NCU report: " + present[0].name)
    return present[0]


def import_capture(tool, env, settings, item, trace, raw, status, recovered=False, expected_symbol=None, required_metrics=REQUIRED):
    target = item["target"]
    log = trace.with_suffix(".log")
    log_text = log.read_text(encoding="utf-8", errors="replace")
    if re.search(r"ERR_NVGPUCTRPERM|==ERROR==|^\s*error:", log_text, re.I|re.M):
        raise RuntimeError("NCU reported an error: see " + log.name)
    rep = find_report(trace)
    passes = [int(p) for p in re.findall(r"\b(\d+)\s+pass(?:es)?\b", log_text)]
    if recovered:
        # Recovery has no original Python return value. Require evidence that
        # the profiler ran after a server task started, completed passes,
        # and exported the very file being imported.
        start = log_text.find("slot launch_slot_")
        prof = log_text.find('==PROF== Profiling "' + (expected_symbol or symbol(target)) + '"')
        exports = re.findall(r"^==PROF== Report:\s*(.+)$", log_text, re.M)
        if (start < 0 or prof <= start or not passes
                or len(exports) != 1
                or re.split(r"[/\\]", exports[0].strip())[-1] != rep.name):
            raise ValueError("Insufficient completed capture evidence: " + trace.name)
    cmd = IMPORT_ARGS.copy()
    cmd[cmd.index("report")] = str(rep)
    print(f"  importing {rep.name}", flush=True)
    v6.run_logged([tool, *cmd], raw, env, 120)
    raw_text, encoding = decode_raw(raw.read_bytes())
    print(f"  CSV encoding: {encoding}", flush=True)
    row = parse_raw(raw_text, target,
                    settings["metrics_collected"], settings["expected_shapes"][target]["shapes"], expected_symbol, required_metrics)
    row.update(run=item["run"], request_status=status,
               reported_replay_pass_counts=passes,
               profiler_warning_count=len(re.findall(r"==WARNING==", log_text)),
               report_format=rep.suffix, raw_encoding=encoding,
               report_sha256=v4.sha(rep), raw_sha256=v4.sha(raw))
    return row


def validate_saved_gpu(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["relative_seconds", *v4.GPU_FIELDS]:
            raise ValueError("Unexpected original GPU telemetry header")
        rows = list(reader)
    if not rows or any(None in row or any(v is None for v in row.values())
                       or abs(v6.number(row["power.limit"])-100) > .5 for row in rows):
        raise ValueError("Missing or invalid original GPU telemetry/cap")


def recovery_items(settings, private, source_out, allow_partial):
    schedule = settings["schedule"]
    if not 1 <= len(schedule) <= 12:
        raise ValueError("Invalid recovery schedule length")
    present, missing, seen = [], [], set()
    for item in schedule:
        target, run = item["target"], item["run"]
        if (target not in TARGETS or type(run) is not int or not 1 <= run <= 3
                or (target, run) in seen
                or item["binary_symbol_sha256"] != v9.symbol_hash(symbol(target))):
            raise ValueError("Invalid or duplicate recovery target")
        seen.add((target, run))
        name = f"{target}-r{run}"
        trace = private/name
        try:
            find_report(trace)
        except FileNotFoundError:
            missing.append(name)
            continue
        if not trace.with_suffix(".log").is_file():
            raise ValueError("Missing original log: " + name)
        validate_saved_gpu(source_out/(name+"-gpu.csv"))
        present.append(item)
    if not present or (missing and not allow_partial):
        raise ValueError("Incomplete original capture schedule; missing: " + ", ".join(missing)
                         + ". Only use --allow-partial-recovery to publish a labeled subset.")
    return present, missing


def recover(a, root=ROOT):
    """Import completed existing captures without re-running a model or sampling the GPU."""
    if not v9.V7.SESSION.fullmatch(a.recover_session):
        raise ValueError("Invalid recovery session timestamp")
    source_out = root/"LocalData"/"Tuning"/a.recover_session
    old_private = root/"LocalData"/"ProfilingPrivate"/a.recover_session
    settings = v9.V7.read_json(source_out/"RunManifest.json")
    if settings.get("schema") != 10 or settings.get("recovered_offline") or (source_out/"Completed.json").exists():
        raise ValueError("Recovery expects an incomplete original V10 capture session")
    for key, val in {"clock_control":"none", "cache_control":"none", "replay_mode":"kernel",
                     "launch_count":1, "power_limit_w":100, "graph_profiling":"node"}.items():
        if settings.get(key) != val:
            raise ValueError("Original capture policy mismatch: " + key)
    metrics = settings["metrics_collected"]
    if (not set(REQUIRED) <= set(metrics) <= set(REQUIRED+OPTIONAL)
            or len(metrics) != len(set(metrics))):
        raise ValueError("Invalid original metric selection")
    present, missing = recovery_items(settings, old_private, source_out, a.allow_partial_recovery)
    before = {k: settings[k] for k in ("expected_shapes", "v9_summary_sha256",
                                        "expected_artifacts", "source_trace_sessions")}
    source = evidence(root, settings)
    if any(settings[k] != v for k,v in before.items()):
        raise ValueError("Original V10 provenance differs from current archived V6–V9 evidence")
    if (settings["gpu"]["driver"] != source["gpu"]["driver"]
            or abs(settings["gpu"]["power_limit_w"]-100) > .5):
        raise ValueError("Original GPU manifest differs from study baseline")
    tool = shutil.which("ncu")
    if not tool:
        raise RuntimeError("ncu not on PATH for report import")
    tool = str(Path(tool).resolve())
    if v4.call([tool, "--version"]).strip() != settings["tool_version"]:
        raise ValueError("NCU version differs from original capture")
    guard_tools(v4.call([tool, "--help"]), IMPORT_ARGS)
    env, _ = v5.isolated_env()
    out = v4.session(root/"LocalData"/"Tuning")
    private = root/"LocalData"/"ProfilingPrivate"/out.name
    private.mkdir(parents=True, exist_ok=False)
    settings.update(recovered_offline=True, recovered_from=a.recover_session,
                    original_manifest_sha256=v4.sha(source_out/"RunManifest.json"),
                    original_schedule=settings["schedule"], schedule=present,
                    recovery_missing_captures=missing,
                    recovery_post_capture_dll_hash_verified=False,
                    parser_revision="v10.2-windows-csv")
    v4.write_json(out/"RunManifest.json", settings)
    print(f"Offline recovery: {out}; importing {len(present)} existing capture(s), no GPU workload", flush=True)
    results = []
    for item in present:
        name = f"{item['target']}-r{item['run']}"
        row = import_capture(tool, env, settings, item, old_private/name, private/(name+".csv"),
                             "ORIGINAL_REQUEST_STATUS_NOT_RECORDED", recovered=True)
        row["original_log_sha256"] = v4.sha(old_private/(name+".log"))
        shutil.copyfile(source_out/(name+"-gpu.csv"), out/(name+"-gpu.csv"))
        results.append(row)
        v4.write_json(out/"PartialCounters.json", results)
    finish(out, settings, results, a.no_publish)


def finish(out, settings, results, no_publish):
    v4.write_json(out/"PerformanceSummary.json", {"kind": "cuda-hardware-counters-v10", "data": results})
    (out/"PerformanceSummary.md").write_text(report(settings, results), encoding="utf-8")
    (out/"PartialCounters.json").unlink(missing_ok=True)
    v4.write_json(out/"Completed.json", {"complete": True, "tool": "compute", "profiled": True,
                     "recovered_offline": settings.get("recovered_offline", False),
                     "complete_original_schedule": not bool(settings.get("recovery_missing_captures", []))})
    print(f"Completed: {out}", flush=True)
    v5.publish(out, no_publish)

def report(settings, results):
    lines = ["# V10 — bounded PTQ hardware counters", "",
             "Instrumented single-launch samples; not a throughput or full-completion benchmark.",
             "The request is intentionally interrupted after collecting one matching invocation.",
             "Geometry/resource metadata is checked against V7 and the full symbol against V9.",
             "Kernel replay may perturb timing and cache state; no fast/slow trace classification.",
             "Local-memory sectors are measured traffic, not proof of register spilling or shared GPU RAM.",
             "Other launch shapes or live arguments may differ. WDDM scheduling/residency is not measured.",
             "Optional counters not advertised: " + (", ".join(settings["metrics_not_advertised"]) or "none"), ""]
    if settings.get("recovered_offline"):
        lines += [f"Offline recovery from {settings['recovered_from']}; no new GPU workload.",
                  f"Recovered {len(results)}/{len(settings['original_schedule'])} original scheduled captures.",
                  "Missing captures: " + (", ".join(settings["recovery_missing_captures"]) or "none"),
                  "Original request outcome not persisted; original post-capture DLL hash not verified.", ""]
    for r in results:
        lines += [f"## {r['target']} / round {r['run']}", "",
                  f"Launch: {r['launch']}", f"Request status: {r['request_status']}", "",
                  "| Metric | Value | Unit |", "|---|---:|---|"]
        for k, m in r["metrics"].items():
            lines.append(f"| {k} | {m['value'] if m['value'] is not None else 'UNAVAILABLE'} | {m['unit']} |")
        lines.append("")
    return "\n".join(lines)+"\n"


def main(a):
    if a.recover_session:
        if a.plan_only:
            raise ValueError("Offline recovery and plan-only are separate modes")
        recover(a)
        return
    if a.allow_partial_recovery:
        raise ValueError("Partial recovery requires --recover-session")
    settings = plan(a)
    if a.plan_only:
        print(json.dumps(settings, indent=2))
        return
    if os.name != "nt" or not __import__("ctypes").windll.shell32.IsUserAnAdmin():
        raise RuntimeError("V10 requires the validated elevated Windows PowerShell")
    source = evidence(ROOT, settings)
    v4.require_free_port()
    gpu = v4.gpu_guard()
    if gpu["driver"] != source["gpu"]["driver"]:
        raise ValueError("Driver differs from V7/V8 source; establish a new baseline before V10")
    root = Path(a.install_root).resolve()
    exe = root/"Runtime"/"llama-server.exe"
    model = root/"Models"/"Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
    paths = {p.name: p for p in (exe, exe.parent/"llama-server-impl.dll",
             exe.parent/"ggml-cuda.dll", exe.parent/"llama.dll", model)}
    if set(source["artifacts"]) - paths.keys() or not all(paths[n].is_file() for n in source["artifacts"]):
        raise ValueError("Missing V6 baseline artifact")
    for n, expected in source["artifacts"].items():
        p = paths[n]
        if p.stat().st_size != expected["bytes"] or v4.sha(p) != expected["sha256"]:
            raise ValueError("V6 artifact hash mismatch: " + n)
    v9.check_dll(paths["ggml-cuda.dll"])
    tool = shutil.which("ncu")
    if not tool:
        raise RuntimeError("ncu not on PATH")
    tool = str(Path(tool).resolve())
    env, removed = v5.isolated_env()
    if removed != source["removed_environment_keys"]:
        print("Note: same env isolation policy, different removed key list", flush=True)
    out = v4.session(ROOT/"LocalData"/"Tuning")
    private = ROOT/"LocalData"/"ProfilingPrivate"/out.name
    private.mkdir(parents=True, exist_ok=False)
    print(f"Session: {out}\nPrivate reports: {private}", flush=True)
    runtime_help = v4.call([str(exe), "--help"])
    guard_tools(runtime_help, [*v6.SERVER_FLAGS, *settings["flags"]])
    tool_help = v4.call([tool, "--help"])
    query = ["--config-file", "off", "--devices", "0", "--query-metrics-mode", "all"]
    guard_tools(tool_help, query)
    v6.run_logged([tool, *query], private/"available-metrics.txt", env, 90)
    metrics = metric_plan((private/"available-metrics.txt").read_text(encoding="utf-8-sig", errors="replace"))
    guard_tools(tool_help, [*profiler_args(settings, settings["schedule"][0]["target"], metrics, "report"),
                            *IMPORT_ARGS])
    settings["parser_revision"] = "v10.2-windows-csv"
    settings.update(gpu=gpu, removed_environment_keys=removed, tool_version=v4.call([tool, "--version"]).strip(),
                    metrics_collected=metrics, metrics_not_advertised=sorted(set(OPTIONAL)-set(metrics)),
                    runtime_version=v4.call([str(exe), "--version"]).strip())
    if settings["runtime_version"] != settings["source_runtime_version"]:
        raise ValueError("Runtime version mismatch")
    for name, content in (("runtime-help.txt", runtime_help), ("profiler-help.txt", tool_help)):
        (private/name).write_text(content, encoding="utf-8")
    v4.write_json(out/"RunManifest.json", settings)
    results = []
    for item in settings["schedule"]:
        target = item["target"]
        name = f"{target}-r{item['run']}"
        print(f"[{len(results)+1}/{len(settings['schedule'])}] {name}: one kernel launch", flush=True)
        v4.require_free_port()
        v4.gpu_guard()
        trace = private/name
        log = trace.with_suffix(".log")
        args = [tool, *profiler_args(settings, target, metrics, trace), *v6.server_args(exe, model, settings)]
        with v4.Sampler() as sampler:
            start = time.monotonic()
            status = bounded_capture(args, log, env, settings)
        gpu_samples(out/(name+"-gpu.csv"), sampler, start)
        v4.gpu_guard()
        row = import_capture(tool, env, settings, item, trace, trace.with_suffix(".csv"), status)
        results.append(row)
        v4.write_json(out/"PartialCounters.json", results)
        print(f"  validated {target}: local load sectors {row['metrics'][LOCAL_LOAD]['value']}, "
              f"store sectors {row['metrics'][LOCAL_STORE]['value']}", flush=True)
    v9.check_dll(paths["ggml-cuda.dll"])
    finish(out, settings, results, a.no_publish)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-root", default=str(v4.DEFAULT_ROOT))
    parser.add_argument("--v9-session", default="2026-12-17_20-56-56")
    parser.add_argument("--targets", default="gate3")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--recover-session")
    parser.add_argument("--allow-partial-recovery", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--no-publish", action="store_true")
    main(parser.parse_args())
