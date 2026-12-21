"""Bounded Nsight profiling of Bonsai, not a speed benchmark."""
import argparse
import csv
import importlib.util
import io
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("performance_v5", Path(__file__).with_name("Benchmark-PerformanceV5.py"))
v5 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v5)
v4 = v5.v4
ROOT = v5.ROOT
REPORTS = ("cuda_gpu_kern_sum", "cuda_api_sum", "cuda_gpu_mem_time_sum")
SERVER_FLAGS = ["--host", "--port", "--model", "--jinja"]
CAPTURE_SECONDS = 90
CLI_FLAGS = ["--model", "--prompt", "--n-predict", "--ignore-eos",
             "--seed", "--temp", "--top-k", "--top-p", "--min-p"]


def plan(a):
    flags = {**v5.BASE, "--spec-draft-n-max": str(a.draft), "--spec-draft-p-min": a.pmin}
    graph_trace = getattr(a, "graph_trace", "graph")
    if graph_trace not in ("graph", "node") or (a.tool == "compute" and graph_trace != "graph"):
        raise ValueError("Graph node tracing is supported only by Nsight Systems")
    # Systems traces the V5 server; Compute retains the finite CLI target.
    if a.tool == "compute":
        flags.pop("--parallel")
    if a.tool == "compute":
        if not a.kernel or len(a.kernel) > 250 or any(c in a.kernel for c in "\r\n"):
            raise ValueError("Compute requires an explicit bounded kernel regex from the Systems report")
    return {"schema": 6, "tool": a.tool, "workload": a.workload, "tokens": a.tokens,
            "power_limit_w": 100, "flags": flags, "kernel_regex": a.kernel,
            "launch_skip": a.skip, "launch_count": a.count, "seed": 42,
            "temperature": 0, "cli_mode_policy": "prefer single-turn; otherwise advertised raw mode",
            "prompt_sha256": v4.plan()["prompt_sha256"][a.workload],
            "target": "server" if a.tool == "systems" else "cli",
            "capture_seconds": CAPTURE_SECONDS if a.tool == "systems" else None,
            "cuda_graph_trace": graph_trace if a.tool == "systems" else None,
            "scope": "cold server startup, native completion and idle until capture expires; not V5 timing"
                     if a.tool == "systems" else "standalone CLI whole process (includes startup and prefill); not V5 timing",
            "clock_control": "none" if a.tool == "compute" else "unchanged",
            "cache_control": "none" if a.tool == "compute" else "unchanged"}


def profiler_args(settings, report):
    if settings["tool"] == "systems":
        return ["profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
                "--output", str(report), "--force-overwrite=false",
                "--duration=" + str(settings["capture_seconds"]), "--kill=true",
                "--cuda-graph-trace=" + settings["cuda_graph_trace"]]
    return ["--set", "basic", "--clock-control", "none", "--cache-control", "none",
            "--pipeline-boost-state", "dynamic", "--kernel-name-base", "demangled",
            "--kernel-name", "regex:"+settings["kernel_regex"],
            "--launch-skip", str(settings["launch_skip"]), "--launch-count", str(settings["launch_count"]),
            "--export", str(report)]


def has_option(helptext, flag):
    # Avoid matching -no-cnv within --no-cnv, or --temp within --temperature.
    return re.search(r"(?<![\w-])" + re.escape(flag) + r"(?![\w-])", helptext) is not None


def choose_cli_mode(helptext):
    # New CLI implementations may ignore the legacy conversation switch.
    # Prefer explicit single-turn termination; raw-mode fallback is for older CLIs.
    for mode, options in (("single-turn", ("--single-turn", "-st")),
                          ("raw", ("--no-conversation", "--no-cnv", "-no-cnv"))):
        for flag in options:
            if has_option(helptext, flag):
                return {"mode": mode, "flag": flag}
    raise RuntimeError("Installed CLI advertises neither single-turn nor non-conversation mode; "
                       "no profiling started. Inspect llama-cli.exe --help.")


def cli_args(exe, model, settings):
    mode_flag = settings["cli_interaction"]["flag"]
    return [str(exe), "--model", str(model), "--prompt", v4.PROMPTS[settings["workload"]],
            "--n-predict", str(settings["tokens"]), mode_flag, "--ignore-eos",
            "--seed", "42", "--temp", "0", "--top-k", "20", "--top-p", "0.95", "--min-p", "0",
            *[x for kv in settings["flags"].items() for x in kv]]


def server_args(exe, model, settings):
    return [str(exe), "--host", "127.0.0.1", "--port", str(v4.PORT), "--model", str(model),
            "--jinja", *[x for kv in settings["flags"].items() for x in kv]]


def completion_body(settings):
    return dict(prompt=v4.PROMPTS[settings["workload"]], n_predict=settings["tokens"],
                temperature=0, seed=42, top_k=20, top_p=.95, min_p=0,
                ignore_eos=True, cache_prompt=False, stream=False)


def completion_evidence(response, tokens):
    import hashlib
    timings = response["timings"]
    content = response.get("content")
    if timings["predicted_n"] != tokens or not isinstance(content, str):
        raise RuntimeError("Incomplete native completion; no experiment publication")
    draft, accepted = timings.get("draft_n"), timings.get("draft_n_accepted")
    if draft is not None and (not isinstance(draft, int) or draft <= 0):
        raise RuntimeError("MTP draft counter did not show actual drafts")
    if accepted is not None and (not isinstance(accepted, int) or draft is None or not 0 <= accepted <= draft):
        raise RuntimeError("Invalid MTP acceptance counter")
    def optional_timing(key):
        value = timings.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            return None
        return float(value)
    return {"completion_tokens": tokens, "prompt_tokens": timings["prompt_n"],
            "prompt_ms": optional_timing("prompt_ms"),
            "prompt_tokens_per_second": optional_timing("prompt_per_second"),
            "generation_ms": optional_timing("predicted_ms"),
            "generation_tokens_per_second": optional_timing("predicted_per_second"),
            "draft_tokens": draft, "accepted_draft_tokens": accepted,
            "output_sha256": hashlib.sha256(content.encode()).hexdigest()}


def terminate_owned(proc):
    if proc.poll() is None:
        if __import__("os").name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)


def run_logged(args, log, env, timeout):
    # Launch no shell, no inherited stdin; terminate only our process tree on timeout.
    with log.open("wb") as stream:
        proc = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, env=env)
        try:
            code = proc.wait(timeout=timeout)
        except BaseException:
            terminate_owned(proc)
            raise
    if code:
        raise RuntimeError(f"Profiler command failed ({code}); see {log}")


def profile_server(args, log, env, settings):
    # nsys owns the server and terminates it at the fixed Windows capture deadline.
    # Validate the actual native request before declaring this report successful.
    with log.open("wb") as stream:
        proc = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, env=env)
        try:
            v5.wait_ready(proc)
            print("Profiled server ready; requesting native completion", flush=True)
            request_start = time.monotonic()
            response = v4.request("completion", completion_body(settings), timeout=CAPTURE_SECONDS)
            request_elapsed = time.monotonic() - request_start
            evidence = completion_evidence(response, settings["tokens"])
            evidence["request_wall_seconds"] = round(request_elapsed, 6)
            print(f"Profiled request timing: {evidence['generation_tokens_per_second']} generation t/s; "
                  f"{evidence['prompt_tokens_per_second']} prompt t/s; {request_elapsed:.3f} s wall", flush=True)
            print(f"Native completion verified ({settings['tokens']} tokens); waiting for trace finalization", flush=True)
            code = proc.wait(timeout=CAPTURE_SECONDS + 60)
            if code:
                raise RuntimeError(f"Nsight Systems failed ({code}); see {log}")
        finally:
            terminate_owned(proc)
    v4.require_free_port()
    return evidence


def number(value):
    value = value.strip().replace(",", "").replace(" ", "")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError("Invalid metric")
    return result


def parse_systems(path):
    """Parse NVIDIA summary CSV; fail on missing/malformed core fields."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = set(reader.fieldnames or [])
        name = next((key for key in ("Name", "Operation") if key in header), None)
        count = next((key for key in ("Instances", "Num Calls", "Count") if key in header), None)
        if not name or not count or "Total Time (ns)" not in header:
            raise ValueError(f"Unexpected Nsight report schema: {path.name}")
        rows = []
        columns = {"avg_ns": "Avg (ns)", "median_ns": "Med (ns)", "min_ns": "Min (ns)",
                   "max_ns": "Max (ns)", "stddev_ns": "StdDev (ns)"}
        for r in reader:
            item = {"name": r[name], "calls": int(number(r[count])),
                    "total_ns": number(r["Total Time (ns)"])}
            for key, col in columns.items():
                if col in header:
                    try:
                        item[key] = number(r[col])
                    except (ValueError, AttributeError):
                        item[key] = None
            rows.append(item)
    rows.sort(key=lambda x: x["total_ns"], reverse=True)
    total = sum(r["total_ns"] for r in rows)
    return {"total_ns": total, "calls": sum(r["calls"] for r in rows), "unique": len(rows),
            "top": [{**r, "share_pct": 100*r["total_ns"]/total if total else 0}
                    for r in rows[:30]]}


METRICS = {"Duration", "DRAM Throughput", "Memory Throughput", "Compute (SM) Throughput",
           "Achieved Occupancy", "Theoretical Occupancy", "Registers Per Thread",
           "Block Size", "Grid Size", "Waves Per SM", "SM Frequency", "DRAM Frequency",
           "L1/TEX Cache Throughput", "L2 Cache Throughput"}


def parse_compute(raw):
    # Import output can include banners; use only the details CSV table.
    reader = csv.reader(io.StringIO(raw))
    header = None
    results = []
    for cells in reader:
        if {"Kernel Name", "Metric Name", "Metric Unit", "Metric Value"} <= set(cells):
            header = cells
            continue
        if header is None or len(cells) != len(header):
            continue
        row = dict(zip(header, cells))
        if row["Metric Name"] not in METRICS:
            continue
        try:
            val = number(row["Metric Value"])
        except ValueError:
            continue
        results.append({"kernel": row["Kernel Name"], "launch": row.get("ID", ""),
                        "metric": row["Metric Name"], "unit": row["Metric Unit"], "value": val})
    if not results:
        raise ValueError("No recognized Nsight Compute metric rows; inspect local import CSV")
    return results


def markdown(settings, data):
    lines = ["# CUDA profiling V6", "", f"Tool: {settings['tool']}; workload: {settings['workload']}; "
             f"draft max: {settings['flags']['--spec-draft-n-max']}.", "",
             f"Scope: {settings['scope']}. Not a throughput benchmark.",
             f"Target: {settings['target']}. Capture seconds: {settings.get('capture_seconds')}.",
             f"Explicit MTP initialization log marker seen: {settings.get('mtp_log_evidence', False)}; "
             "absence is inconclusive, not proof of MTP activation.",
             "GPU kernel duration sums can overlap; shares are of summed durations, not wall time.",
             "Nsight Compute replays selected launches; no comparison of instrumented t/s with V5.", ""]
    if settings["tool"] == "systems":
        lines += [f"CUDA graph granularity: {settings.get('cuda_graph_trace')}. "
                  "Graph-level captures omit underlying graph node activities; node tracing can increase overhead.",
                  f"Native completion evidence: {settings.get('completion_evidence')}", ""]
        for report, result in data.items():
            lines += [f"## {report}", "",
                      "| Name | Calls | Total ms | Share % |", "|---|---:|---:|---:|"]
            for r in result["top"][:15]:
                safe = r["name"].replace("|", "\\|").replace("\r", " ").replace("\n", " ")
                lines.append(f"| {safe} | {r['calls']} | {r['total_ns']/1e6:.3f} | {r['share_pct']:.2f} |")
            lines.append("")
    else:
        lines += [f"CLI mode: {settings.get('cli_interaction', {})}; single-turn may use a chat template.", "",
                  "| Kernel | Launch | Metric | Value | Unit |", "|---|---|---|---:|---|"]
        for row in data:
            safe = [str(row[k]).replace("|", "\\|").replace("\n", " ").replace("\r", " ")
                    for k in ("kernel", "launch", "metric", "value", "unit")]
            lines.append("| " + " | ".join(safe) + " |")
    return "\n".join(lines)+"\n"


def main(a):
    settings = plan(a)
    if a.plan_only:
        print(json.dumps(settings, indent=2))
        return
    v4.require_free_port()
    root = Path(a.install_root)
    exe = root/"Runtime"/("llama-server.exe" if settings["target"] == "server" else "llama-cli.exe")
    model = root/"Models"/"Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
    for path in (exe, model):
        if not path.is_file():
            raise FileNotFoundError(path)
    tool = shutil.which("nsys" if a.tool == "systems" else "ncu")
    if not tool:
        raise RuntimeError("Nsight executable missing from PATH")
    gpu = v4.gpu_guard()
    env, removed = v5.isolated_env()
    helptext = v4.call([str(exe), "--help"])
    flags = SERVER_FLAGS if settings["target"] == "server" else CLI_FLAGS
    if settings["target"] == "cli":
        settings["cli_interaction"] = choose_cli_mode(helptext)
    missing = [flag for flag in [*flags, *settings["flags"]] if not has_option(helptext, flag)]
    if missing:
        raise RuntimeError(f"Installed {settings['target']} does not advertise: " + ", ".join(missing) +
                           "; no profiling started")
    print(f"Profiling target: {exe.name}", flush=True)
    if a.tool == "systems":
        print(f"CUDA graph trace: {settings['cuda_graph_trace']}", flush=True)
    tool_help = v4.call([tool, "profile", "--help"] if a.tool == "systems" else [tool, "--help"])
    for flag in profiler_args(settings, Path("trace")):
        if flag.startswith("--") and not has_option(tool_help, flag.split("=")[0]):
            raise RuntimeError(f"Installed profiler does not advertise {flag}")
    out = v4.session(ROOT/"LocalData"/"Tuning")
    private = ROOT/"LocalData"/"ProfilingPrivate"/out.name
    private.mkdir(parents=True, exist_ok=False)
    (private/"runtime-help.txt").write_text(helptext, encoding="utf-8")
    (private/"profiler-help.txt").write_text(tool_help, encoding="utf-8")
    settings["tool_version"] = v4.call([tool, "--version"]).strip()
    settings["runtime_version"] = v4.call([str(exe), "--version"]).strip()
    settings["removed_environment_keys"] = removed
    settings["gpu"] = gpu
    settings["artifacts"] = {p.name: {"bytes": p.stat().st_size, "sha256": v4.sha(p)}
                             for p in (exe, exe.parent/("llama-server-impl.dll" if settings["target"] == "server" else "llama-cli-impl.dll"), exe.parent/"llama.dll",
                                       exe.parent/"ggml-cuda.dll", model) if p.is_file()}
    v4.write_json(out/"RunManifest.json", settings)
    report = private/"trace"
    print(f"Session: {out}\nPrivate reports: {private}", flush=True)
    with v4.Sampler() as sampler:
        start = time.monotonic()
        if settings["target"] == "server":
            settings["completion_evidence"] = profile_server(
                [tool, *profiler_args(settings, report), *server_args(exe, model, settings)],
                private/"profiler.log", env, settings)
        else:
            run_logged([tool, *profiler_args(settings, report), *cli_args(exe, model, settings)],
                       private/"profiler.log", env, 300)
    with (out/"profiling-gpu.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["relative_seconds", *v4.GPU_FIELDS])
        writer.writerows((round(t-start, 6), *cells) for t, cells in sampler.rows)
    # Validate sampled cap; profiling telemetry is diagnostic, not energy timing.
    limits = [number(cells[2]) for _, cells in sampler.rows]
    if not limits or any(abs(limit-100) > .5 for limit in limits):
        raise RuntimeError("GPU cap changed during profiling")
    v4.gpu_guard()
    log = (private/"profiler.log").read_text(encoding="utf-8", errors="replace")
    if re.search(r"ERR_NVGPUCTRPERM|==ERROR==|^error:", log, re.I | re.M):
        raise RuntimeError("Profiler reported an error; inspect private log")
    settings["mtp_log_evidence"] = bool(re.search(
        r"speculative decoding enabled:\s*draft-mtp|creating MTP draft context", log, re.I))
    v4.write_json(out/"RunManifest.json", settings)
    if a.tool == "systems":
        trace = report.with_suffix(".nsys-rep")
        if not trace.is_file() or trace.stat().st_size == 0:
            raise RuntimeError("Missing Systems report")
        data = {}
        for name in REPORTS:
            run_logged([tool, "stats", "--report", name, "--format", "csv",
                        "--output", str(report), str(trace)], private/(name+".log"), env, 120)
            path = private/f"trace_{name}.csv"
            if not path.is_file():
                if name == REPORTS[0]:
                    raise RuntimeError("No CUDA kernel report")
                continue
            data[name] = parse_systems(path)
        if not data[REPORTS[0]]["calls"]:
            raise RuntimeError("Empty CUDA kernel report")
    else:
        trace = report.with_suffix(".ncu-rep")
        if not trace.is_file() or trace.stat().st_size == 0:
            raise RuntimeError("Missing Compute report")
        run_logged([tool, "--import", str(trace), "--page", "details", "--csv"],
                   private/"metrics.csv", env, 120)
        data = parse_compute((private/"metrics.csv").read_text(encoding="utf-8-sig", errors="replace"))
    # Reuse existing publisher's performance-summary path; raw traces stay local.
    v4.write_json(out/"PerformanceSummary.json", {"kind": "cuda-profiling-v6", "data": data})
    (out/"PerformanceSummary.md").write_text(markdown(settings, data), encoding="utf-8")
    v4.write_json(out/"Completed.json", {"complete": True, "tool": a.tool, "profiled": True})
    print(f"Completed: {out}", flush=True)
    v5.publish(out, a.no_publish)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--install-root", default=str(v4.DEFAULT_ROOT))
    p.add_argument("--tool", choices=("systems", "compute"), default="systems")
    p.add_argument("--workload", choices=tuple(v4.PROMPTS), default="short")
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--draft", type=int, choices=(1, 2), default=1)
    p.add_argument("--pmin", choices=v5.THRESHOLDS, default="0.00")
    p.add_argument("--kernel")
    p.add_argument("--graph-trace", choices=("graph", "node"), default="graph")
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--no-publish", action="store_true")
    a = p.parse_args()
    if not (32 <= a.tokens <= 256 and 0 <= a.skip <= 1000000 and 1 <= a.count <= 3):
        p.error("Out of range")
    main(a)
