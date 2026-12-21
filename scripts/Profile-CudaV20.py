"""V20: match the large V19 Control3 launch in Gate34 and the existing Rows2 build."""
import argparse
from contextlib import closing
import ctypes
import json
import math
import statistics
import os
import re
from pathlib import Path
import shutil
import sqlite3
import subprocess
import time

import importlib.util


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v13 = load("v13", "Profile-CudaV13.py")
v19 = load("v19", "Analyze-CudaGeometryV19.py")
v18, v15 = v19.v18, v19.v18.v15
v10, v4, v5, v6, b, v12 = v13.v10, v13.v4, v13.v5, v13.v6, v13.b, v13.v12
ROOT = v13.ROOT
KIND = "gate34-large-control3-counters-v20"
PROBE_KIND = "gate34-large-control3-timing-probe-v20"
TIMING_KIND = "gate34-large-control3-timing-comparison-v20"
TIMING_METRICS = ("gpu__time_duration.sum",)
V19_SESSION = "2026-12-18_17-57-09"
V19_SHA = "b8ba5bffcd8eb70d9a3b2b882f23ae60a060f91a3b4ed2d1d298e291ee21df21"
TARGET = "control3"
LARGE = dict(v19.V13_SHAPE, dynamicSharedMemory=13152)
ROWS2 = dict(LARGE, registersPerThread=162)
MAX_SKIP = 4096


def plan(runs=1, probe=False, timing_only=False):
    if not 1 <= runs <= 3:
        raise ValueError("Runs must be 1..3")
    result = v13.plan(TARGET, runs, 0)
    result.update(schema=20, kind=KIND, workload="long", tokens=256,
                  prompt_sha256=v4.plan()["prompt_sha256"]["long"],
                  reference_session=v15.SESSION, reference_dll=v15.DLL,
                  v19_session=V19_SESSION, v19_summary_sha256=V19_SHA, v18_session=v19.SOURCE,
                  expected_geometry={"reference": LARGE, "rows2": ROWS2},
                  runtime_labels={"reference": "Gate34", "rows2": "Rows2"},
                  launch_skip=None, max_launch_skip=MAX_SKIP,
                  selection="first large Control3 in first V18 request; verify every live launch",
                  production_changes=False, deploy=False)
    if probe and timing_only:
        raise ValueError("Choose either the one-capture probe or timing comparison")
    if timing_only:
        result.update(kind=TIMING_KIND, metric_scope="timing and launch metadata only",
                      comparison=True, require_single_pass=True)
    if probe:
        if runs != 1:
            raise ValueError("Timing probe requires exactly one run")
        result.update(kind=PROBE_KIND, schedule=result["schedule"][:1],
                      metric_scope="timing and launch metadata only", comparison=False)
    return result


def selected_metrics(raw, timing):
    if not timing:
        return v10.metric_plan(raw)
    if not re.search(r"(?<![\w.])gpu__time_duration\.sum(?![\w.])",raw):
        raise ValueError("NCU does not advertise duration metric")
    return list(TIMING_METRICS)


def select_ordinal(records, windows, expected_counts):
    """Records contain ONLY exact matching kernel name, in chronological launch order."""
    if len(windows) != 6 or len(expected_counts) != 6:
        raise ValueError("Expected six verified V18 request windows")
    if any(w["end_ns"] <= w["start_ns"] for w in windows) or any(
            a["end_ns"] > z["start_ns"] for a,z in zip(windows,windows[1:])):
        raise ValueError("Invalid request windows")
    counts = [0]*6
    large_counts = [0]*6
    first = [None]*6
    startup = 0
    previous = None
    for start,end,geometry in records:
        if end <= start or (previous is not None and start <= previous):
            raise ValueError("Ambiguous matching launch ordering")
        previous = start
        if end <= windows[0]["start_ns"]:
            startup += 1
            continue
        matches = [i for i,w in enumerate(windows) if w["start_ns"] <= start and end <= w["end_ns"]]
        if len(matches) != 1:
            raise ValueError("Matching kernel outside verified request window")
        i = matches[0]
        if geometry == LARGE:
            if first[i] is None:
                first[i] = counts[i]
            large_counts[i] += 1
        counts[i] += 1
    if counts != expected_counts or not all(large_counts[i] > 0 for i in (0,1,3,4)) or any(large_counts[i] for i in (2,5)):
        raise ValueError("Ordinal census disagrees with V18/V19 differential target")
    # NCU counts filtered launches, including startup. Use fresh-server first
    # request only; subsequent requests need not have identical cached state.
    skip = startup + first[0]
    if not 0 <= skip <= MAX_SKIP:
        raise ValueError("Selected launch outside bounded profiling range")
    return dict(launch_skip=skip, startup_matching_launches=startup,
                per_request_matching_launches=counts, per_request_large_launches=large_counts,
                per_request_first_large_ordinal=first)


def selection():
    result = v19.run(ROOT)
    loc = ROOT/"LocalData"/"Tuning"/V19_SESSION
    v12.require_local(loc)
    completed = v12.read_json(loc/"Completed.json")
    if v4.sha(loc/"PerformanceSummary.json") != V19_SHA:
        raise ValueError("V19 summary differs from published fingerprint")
    saved = v12.read_json(loc/"PerformanceSummary.json")
    if completed != dict(schema=19,kind=result["kind"],complete=True,profiled=False,deploy=False) or saved != result:
        raise ValueError("V19 local result does not reproduce from pinned V18 evidence")
    target = result["control3_recommended"]
    if not target or target["template"] != [3,4,1,0] or target["launch"] != LARGE:
        raise ValueError("V19 recommendation differs from large Control3")
    source = ROOT/"LocalData"/"Tuning"/v19.SOURCE
    private = ROOT/"LocalData"/"ProfilingPrivate"/v19.SOURCE
    db = private/"trace.sqlite"
    events = v12.read_json(private/"request-windows.json")
    seq = v19.reconstruct(db,events,v12.read_json(source/"PerformanceSummary.json"))
    name = target["kernel"]
    with closing(sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True)) as con:
        con.execute("PRAGMA query_only=ON"); con.execute("PRAGMA trusted_schema=OFF")
        sql = (f'SELECT k.start,k.end,{",".join("k."+f for f in v19.FIELDS)} '
               f'FROM "{v19.v7.TABLE}" k JOIN StringIds s ON k.demangledName=s.id '
               'WHERE s.value=? ORDER BY k.start,k.end')
        records = ((start,end,dict(zip(v19.FIELDS,shape))) for start,end,*shape in con.execute(sql,(name,)))
        ordinal = select_ordinal(records,seq,[g["kernels"].get(name,[0,0])[0] for g in seq])
    if v4.sha(db) != v19.SQLITE_SHA:
        raise ValueError("SQLite changed during ordinal selection")
    return dict(ordinal, v19_summary_sha256=v4.sha(loc/"PerformanceSummary.json"),
                v18_sqlite_sha256=v19.SQLITE_SHA)


def validate_row(row, runtime):
    if runtime not in ("reference", "rows2"):
        raise ValueError("Unknown runtime")
    expected = LARGE if runtime == "reference" else ROWS2
    if row["launch"] != expected:
        raise ValueError("Not the V19 large Control3 geometry; inspect private report, no automatic retry")
    shapes = v13.possible_shapes(row["launch"], TARGET, runtime)
    if not shapes:
        raise ValueError("No compatible logical geometry")
    return shapes


def duration_ns(row):
    if row.get("reported_replay_pass_counts") != [1]:
        raise ValueError("Timing comparison requires precisely one reported replay pass")
    metric = row["metrics"][TIMING_METRICS[0]]
    value = metric["value"]
    # NCU --print-units base reported ns on the workstation; accept equivalent
    # spelling only, never silently mix fundamentally different units.
    if metric["unit"] not in ("ns", "nsecond") or type(value) not in (int,float) or not math.isfinite(value) or value <= 0:
        raise ValueError("Expected finite positive nanosecond duration")
    return value


def timing_summary(rows, settings):
    schedule = [(i["run"],i["runtime"],i["target"]) for i in settings["schedule"]]
    if [(r["run"],r["runtime"],r["target"]) for r in rows] != schedule:
        raise ValueError("Incomplete or out-of-order timing captures")
    pairs=[]
    for run in range(1,len(schedule)//2+1):
        a,c=(next(r for r in rows if r["run"]==run and r["runtime"]==n)
             for n in ("reference","rows2"))
        shapes=[]
        for x in validate_row(a,"reference"):
            for y in validate_row(c,"rows2"):
                lo,hi=max(x["min_rows"],y["min_rows"]),min(x["max_rows"],y["max_rows"])
                if x["blocks_per_row"]==y["blocks_per_row"] and lo<=hi:
                    shapes.append(dict(blocks_per_row=x["blocks_per_row"],min_rows=lo,max_rows=hi))
        if not shapes:
            raise ValueError("No common inferred geometry")
        ref,rows2=duration_ns(a),duration_ns(c)
        pairs.append(dict(run=run,reference_ns=ref,rows2_ns=rows2,
                          rows2_latency_change_pct=100*(rows2/ref-1),
                          compatible_geometry=True,common_possible_shapes=shapes,proven_same_tensor=False))
    def stats(values):
        return dict(min=min(values),median=statistics.median(values),max=max(values))
    return dict(pairs=pairs,reference_ns=stats([p["reference_ns"] for p in pairs]),
                rows2_ns=stats([p["rows2_ns"] for p in pairs]),
                paired_latency_change_pct=stats([p["rows2_latency_change_pct"] for p in pairs]),
                all_pairs_rows2_faster=all(p["rows2_ns"]<p["reference_ns"] for p in pairs),
                pairs_count=len(pairs),native_throughput_measured=False,proven_same_tensor=False)


def render_timing(summary):
    lines=["# V20.2 — single-pass large Control3 timing comparison", "",
           "Gate34 vs all-Rows2; timing/geometry only. One pass per capture. "
           "Negative latency change means Rows2 is faster. No claim of same tensor identity, "
           "spill counters, or native generation speed.", "",
           "| Repeat | Gate34 µs | Rows2 µs | Rows2 latency change |",
           "|---:|---:|---:|---:|"]
    for p in summary["pairs"]:
        lines.append(f"| {p['run']} | {p['reference_ns']/1000:.3f} | {p['rows2_ns']/1000:.3f} | {p['rows2_latency_change_pct']:+.2f}% |")
    lines += ["",f"Median paired latency change: {summary['paired_latency_change_pct']['median']:+.2f}%.",
              "Descriptive single-kernel sample only; no native speedup or deployment conclusion.",""]
    return "\n".join(lines)


def render(rows,pairs):
    lines = ["# V20 — large Control3 hardware counters", "",
             "Reference = Gate34; Rows2 = existing validated all-Rows2 build. "
             "One filtered launch per fresh server, long native text, 100 W. Replay timing is not native throughput. "
             "Same inferred shape does not prove same tensor identity or phase.", "",
             "| Repeat | Runtime | Grid X | Dynamic shared B | Reg/thread | Local reads | Local writes | Kernel duration |",
             "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        g,m=r["launch"],r["metrics"]
        lines.append(f"| {r['run']} | {r['runtime']} | {g['gridX']} | {g['dynamicSharedMemory']} | {g['registersPerThread']} | {m[v10.LOCAL_LOAD]['value']} | {m[v10.LOCAL_STORE]['value']} | {m[v10.REQUIRED[2]]['value']} {m[v10.REQUIRED[2]]['unit']} |")
    lines += ["", f"Compatible inferred geometry: {sum(p['compatible_geometry'] for p in pairs)}/{len(pairs)}.",
              "No production changes. A targeted source patch and unprofiled quality/performance A/B would require separate validation.", ""]
    return "\n".join(lines)


def main(a):
    settings = plan(a.runs, a.probe, a.timing_only)
    timing = a.probe or a.timing_only
    if a.plan_only:
        print(json.dumps(settings,indent=2)); return
    ordinal = selection()
    print(json.dumps(ordinal,indent=2),flush=True)
    if a.ordinal_only:
        return
    if os.name != "nt" or not ctypes.windll.shell32.IsUserAnAdmin():
        raise RuntimeError("Administrative Windows PowerShell required")
    ctx = v15.preflight(a)
    old = v13.plan(TARGET,a.runs,0)
    rows2 = v13.evidence(old)["rows2"]
    reference, gate_summary = v15.v14.validate_candidate(ROOT,v15.SESSION,"gate34")
    if reference != ctx["candidate"]:
        raise ValueError("Gate34 path mismatch")
    match = [x for x in gate_summary["variants"] if x["template"] == [3,4,1,0]]
    if len(match)!=1 or len(match[0]["candidates"])!=1:
        raise ValueError("Ambiguous Gate34 static variant")
    c = match[0]["candidates"][0]
    if c["symbol"]!=v13.symbol(TARGET,"reference") or c["resources"]["REG"]!=LARGE["registersPerThread"] or c["resources"]["SHARED"]!=0:
        raise ValueError("Gate34 static resources differ from V19")
    static = old["static_resources"]["rows2-control3"]
    if static["REG"] != ROWS2["registersPerThread"] or static["SHARED"] != 0:
        raise ValueError("Unexpected Rows2 static resources")
    dirs = dict(reference=reference,rows2=rows2)
    before = {n:b.inventory(p) for n,p in dirs.items()}
    envs = {n:b.runtime_env(p,ctx["toolkit"],os.environ)[0] for n,p in dirs.items()}
    tool = shutil.which("ncu")
    if not tool:
        raise RuntimeError("NCU required")
    tool = str(Path(tool).resolve())
    out = v4.session(ROOT/"LocalData"/"Tuning")
    private = ROOT/"LocalData"/"ProfilingPrivate"/out.name
    private.mkdir(parents=True,exist_ok=False)
    print(f"V20 session: {out}\nPrivate reports: {private}",flush=True)
    settings.update(launch_skip=ordinal["launch_skip"],ordinal_evidence=ordinal,
                    gpu=ctx["gpu"],nvcc_version=ctx["nvcc"],runtime_artifacts=before,
                    model_artifacts=ctx["models"],comparison_sha256=old["comparison_sha256"])
    helptext = v4.call([tool,"--help"])
    query = ["--config-file","off","--devices","0","--query-metrics-mode","all"]
    v10.guard_tools(helptext,query)
    v6.run_logged([tool,*query],private/"available-metrics.txt",envs["reference"],90)
    metrics = selected_metrics(v10.decode_raw((private/"available-metrics.txt").read_bytes())[0], timing)
    v10.guard_tools(helptext,[*v10.profiler_args(settings,TARGET,metrics,"report"),*v10.IMPORT_ARGS])
    for n,p in dirs.items():
        help_server = subprocess.check_output([str(p/"llama-server.exe"),"--help"],cwd=p,env=envs[n],
                                    stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,timeout=60).decode("utf-8",errors="replace")
        v10.guard_tools(help_server,[*v6.SERVER_FLAGS,*settings["flags"]])
    settings.update(tool_version=v4.call([tool,"--version"]).strip(),metrics_collected=metrics)
    v4.write_json(out/"RunManifest.json",settings)
    rows=[]; dependency_cache={}
    for item in settings["schedule"]:
        n=item["runtime"]; tag=f"{n}-control3-r{item['run']}"
        print(f"[{len(rows)+1}/{len(settings['schedule'])}] {tag}, skip {settings['launch_skip']}",flush=True)
        v4.require_free_port(); v15.guard()
        trace=private/tag; log=trace.with_suffix(".log"); sym=v13.symbol(TARGET,n)
        args=[tool,*v10.profiler_args(settings,TARGET,metrics,trace,sym),
              *v6.server_args(dirs[n]/"llama-server.exe",ctx["model"],settings)]
        audited={}
        def ready():
            audited.update(v13.module_audit(log,ctx["pwsh"],dirs[n],ctx["toolkit"],private/(tag+"-modules.json"),dependency_cache))
        with v4.Sampler() as sampler:
            start=time.monotonic()
            status=v10.bounded_capture(args,log,envs[n],settings,on_ready=ready,cwd=dirs[n])
        v18.sample_guard(sampler)
        v10.gpu_samples(out/(tag+"-gpu.csv"),sampler,start)
        v15.guard()
        # Import full dimensions, then verify exact separately for each binary.
        row=v10.import_capture(tool,envs[n],settings,item,trace,trace.with_suffix(".csv"),status,
                               recovered=True,expected_symbol=sym,
                               required_metrics=TIMING_METRICS if timing else v10.REQUIRED)
        row.update(runtime=n,possible_shapes=validate_row(row,n),module_check=audited)
        if a.timing_only:
            duration_ns(row)
        rows.append(row); v4.write_json(out/"PartialCounters.json",rows)
    if before!={n:b.inventory(p) for n,p in dirs.items()} or any(v12.build.fingerprint(Path(p))!=h for p,h in dependency_cache.items()):
        raise RuntimeError("Runtime/dependency changed")
    if {p.name:v12.build.fingerprint(p) for p in (ctx["model"],ctx["projector"])}!=v12.REFERENCE_MODELS:
        raise RuntimeError("Model artifacts changed")
    v13.v9.check_dll(ctx["install"]/"Runtime"/v12.DLL)
    if a.timing_only:
        summary=timing_summary(rows,settings)
        report=render_timing(summary)
        v4.write_json(out/"PerformanceSummary.json",dict(schema=20,kind=TIMING_KIND,data=rows,
                            pairs=summary["pairs"],timing_summary=summary,ordinal_evidence=ordinal,deploy=False))
        (out/"PerformanceSummary.md").write_text(report,encoding="utf-8")
        (out/"PartialCounters.json").unlink()
        v4.write_json(out/"Completed.json",dict(schema=20,kind=TIMING_KIND,complete=True,
                            profiled=True,tool="compute",captures=len(rows),deploy=False))
        print(report,flush=True); print(f"Completed: {out}",flush=True)
        v5.publish(out,a.no_publish)
        return
    if a.probe:
        row=rows[0]
        duration=row["metrics"][TIMING_METRICS[0]]
        report=("# V20 — minimal timing probe\n\n"
                "Gate34 only; matched large Control3 launch. No Rows2 comparison or spill counters.\n\n"
                f"Duration: {duration['value']} {duration['unit']}\n"
                f"Reported replay passes: {row['reported_replay_pass_counts']}\n"
                "This is diagnostic profiler timing, not native throughput.\n")
        v4.write_json(out/"PerformanceSummary.json",dict(schema=20,kind=PROBE_KIND,data=rows,
                            pairs=[],ordinal_evidence=ordinal,deploy=False))
        (out/"PerformanceSummary.md").write_text(report,encoding="utf-8")
        (out/"PartialCounters.json").unlink()
        v4.write_json(out/"Completed.json",dict(schema=20,kind=PROBE_KIND,complete=True,
                            profiled=True,tool="compute",captures=1,deploy=False))
        print(report,flush=True); print(f"Completed: {out}",flush=True)
        v5.publish(out,a.no_publish)
        return
    pairs=[v13.compare(next(r for r in rows if r["runtime"]=="reference" and r["run"]==i),
                        next(r for r in rows if r["runtime"]=="rows2" and r["run"]==i)) for i in range(1,a.runs+1)]
    if not all(p["compatible_geometry"] for p in pairs):
        raise ValueError("No comparable inferred geometry")
    v4.write_json(out/"PerformanceSummary.json",dict(schema=20,kind=KIND,data=rows,pairs=pairs,ordinal_evidence=ordinal,deploy=False))
    report=render(rows,pairs)
    (out/"PerformanceSummary.md").write_text(report,encoding="utf-8")
    (out/"PartialCounters.json").unlink()
    v4.write_json(out/"Completed.json",dict(schema=20,kind=KIND,complete=True,profiled=True,tool="compute",captures=len(rows),deploy=False))
    print(report,flush=True); print(f"Completed: {out}",flush=True)
    v5.publish(out,a.no_publish)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--install-root",default=str(v4.DEFAULT_ROOT))
    p.add_argument("--runs",type=int,default=1)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--plan-only",action="store_true")
    mode.add_argument("--ordinal-only",action="store_true")
    profile=p.add_mutually_exclusive_group()
    profile.add_argument("--probe",action="store_true",help="Gate34 duration and geometry only; no comparison")
    profile.add_argument("--timing-only",action="store_true",help="Paired Gate34/Rows2 single-pass duration and geometry")
    p.add_argument("--no-publish",action="store_true")
    main(p.parse_args())
