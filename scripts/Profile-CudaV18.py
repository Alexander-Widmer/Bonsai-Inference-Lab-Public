"""Bounded Gate34 Nsight node trace with paired prefill-dominated/full requests."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sqlite3
import statistics
import subprocess
import time
from collections import defaultdict
from contextlib import closing
from types import SimpleNamespace

spec=importlib.util.spec_from_file_location("v15",Path(__file__).with_name("Experiment-EfficiencyV15.py"))
v15=importlib.util.module_from_spec(spec);spec.loader.exec_module(v15)
v4,v5,v6,b,ROOT=v15.v4,v15.v5,v15.v6,v15.b,v15.ROOT
spec=importlib.util.spec_from_file_location("v7",Path(__file__).with_name("Compare-CudaTracesV7.py"))
v7=importlib.util.module_from_spec(spec);spec.loader.exec_module(v7)
CAPTURE=300
REQUEST_TIMEOUT=60
DEADLINE_MARGIN=10
FINALIZATION_GRACE=60
GAP=5
SPLIT_NS=2_000_000_000
TOLERANCE_NS=100_000_000
COUNTS=(256,256,1,128,128,1)


def plan():
    return dict(schema=18,kind="gate34-differential-cuda-trace-v18",prior_session="2026-12-18_16-07-34",
                build_session=v15.SESSION,expected_dll=v15.DLL,driver=v15.v14.DRIVER,
                flags=v15.flags("draft2"),power_limit_w=100,production_changes=False,deploy=False,
                sampling=v15.SAMPLING,workload="long",prompt_sha256=hashlib.sha256(v4.PROMPTS["long"].encode()).hexdigest(),
                schedule=[dict(sequence=i+1,tokens=n,phase="warmup" if i<2 else "probe")
                          for i,n in enumerate(COUNTS)],
                capture_seconds=CAPTURE,request_timeout_seconds=REQUEST_TIMEOUT,
                deadline_margin_seconds=DEADLINE_MARGIN,finalization_grace_seconds=FINALIZATION_GRACE,
                idle_gap_seconds=GAP,split_gap_seconds=SPLIT_NS/1e9,
                cuda_graph_trace="node",trace="cuda",profiler_replay=False,
                scope="Differential 128-token vs 1-token request kernel census; not exact decode phase or native speed.")


def profiler_args(report):
    return v6.profiler_args({"tool":"systems","capture_seconds":CAPTURE,"cuda_graph_trace":"node"},report)


def request_evidence(response,n):
    t=response["timings"]
    if type(t.get("predicted_n")) is not int or t["predicted_n"]!=n or type(t.get("prompt_n")) is not int or t["prompt_n"]<=0:
        raise ValueError("Incomplete completion or prompt")
    if not isinstance(response.get("content"),str):
        raise ValueError("Missing completion content")
    if n>1:
        e=v6.completion_evidence(response,n)
        if e["draft_tokens"] is None or e["accepted_draft_tokens"] is None:
            raise ValueError("Missing draft counters")
        return e
    # A one-token request may legitimately generate no draft tokens.
    d=t.get("draft_n"); a=t.get("draft_n_accepted")
    if d is not None and (type(d) is not int or d<0):
        raise ValueError("Invalid draft counter")
    if a is not None and (type(a) is not int or d is None or not 0<=a<=d):
        raise ValueError("Invalid accepted counter")
    return dict(completion_tokens=n,prompt_tokens=t["prompt_n"],draft_tokens=d,
                accepted_draft_tokens=a,output_sha256=hashlib.sha256(response["content"].encode()).hexdigest())


def listener_modules(ctx,private):
    # Inspect actual server on the isolated port, not the profiler wrapper PID.
    command=("$pids = @(Get-NetTCPConnection -LocalAddress 127.0.0.1 -LocalPort 8081 "
             "-State Listen -ErrorAction Stop | Select-Object -ExpandProperty OwningProcess -Unique); "
             "if ($pids.Count -ne 1) { throw 'Unexpected listener' }; "
             "$p = Get-Process -Id $pids[0] -ErrorAction Stop; "
             "@{pid=$p.Id;path=$p.Path} | ConvertTo-Json -Compress")
    data=json.loads(subprocess.run([ctx["pwsh"],"-NoProfile","-NonInteractive","-Command",command],
                                   capture_output=True,text=True,encoding="utf-8",check=True,timeout=20).stdout)
    if Path(data["path"]).resolve()!=(ctx["candidate"]/"llama-server.exe").resolve():
        raise ValueError("Unexpected server executable")
    modules=b.loaded_modules(SimpleNamespace(pid=int(data["pid"])),ctx["pwsh"],ctx["candidate"].resolve(),
                             ctx["toolkit"],private/"verified-modules.json",{})
    v15.v12.validate_dependencies(modules)
    return modules


def sample_guard(sampler):
    if not sampler.rows:
        raise RuntimeError("No GPU telemetry")
    if sampler.proc.poll() is None and time.monotonic()-sampler.rows[-1][0]>5:
        raise RuntimeError("GPU telemetry stalled")
    for _,c in sampler.rows:
        cap,temp=float(c[2]),float(c[7])
        if not math.isfinite(cap) or not math.isfinite(temp) or abs(cap-100)>.5 or temp>=80:
            raise RuntimeError("GPU cap or temperature guard failed")


def require_request_budget(elapsed_seconds,sequence):
    remaining=CAPTURE-elapsed_seconds
    if remaining<REQUEST_TIMEOUT+DEADLINE_MARGIN:
        raise RuntimeError(
            f"V18 capture budget insufficient before request {sequence}: "
            f"{remaining:.1f}s remaining, need {REQUEST_TIMEOUT+DEADLINE_MARGIN}s. "
            "No incomplete experiment published; inspect private trace.")
    return remaining


def capture(ctx,p,tool,private,out):
    report=private/"trace"
    cmd=[tool,*profiler_args(report),*v6.server_args(ctx["candidate"]/"llama-server.exe",ctx["model"],p)]
    events=[]
    with (private/"profiler.log").open("wb") as log, v4.Sampler() as sampler:
        origin=time.monotonic_ns()
        proc=subprocess.Popen(cmd,cwd=ctx["candidate"],env=ctx["env"],stdin=subprocess.DEVNULL,
                              stdout=log,stderr=subprocess.STDOUT)
        try:
            v5.wait_ready(proc)
            modules=listener_modules(ctx,private)
            for item in p["schedule"]:
                # Idle gaps intentionally exceed the segmentation threshold.
                time.sleep(GAP)
                v15.guard();sample_guard(sampler)
                if proc.poll() is not None: raise RuntimeError("Profiler ended early")
                start=time.monotonic_ns()-origin
                remaining=require_request_budget(start/1e9,item["sequence"])
                print(f"V18 request {item['sequence']}: {remaining:.1f}s capture budget remaining",flush=True)
                try:
                    response=v4.request("completion",v6.completion_body({"workload":"long","tokens":item["tokens"]}),timeout=REQUEST_TIMEOUT)
                except OSError as exc:
                    raise RuntimeError(
                        f"V18 request {item['sequence']} lost connection or timed out "
                        f"after {(time.monotonic_ns()-origin)/1e9:.1f}s of {CAPTURE}s capture. "
                        "Check profiler.log; partial results remain private.") from exc
                end=time.monotonic_ns()-origin
                e=request_evidence(response,item["tokens"])
                events.append(dict(item,start_ns=start,end_ns=end,**e))
                v4.write_json(private/f"request-{item['sequence']}.json",response)
                v4.write_json(private/"request-windows.json",events)
                sample_guard(sampler);v15.guard()
                print(f"V18 capture {item['sequence']}/{len(COUNTS)}: {item['tokens']} tokens, {((end-start)/1e9):.2f} s (profiled)",flush=True)
            print("All six requests complete; waiting for bounded trace finalization.",flush=True)
            deadline=origin/1e9+CAPTURE+FINALIZATION_GRACE
            while proc.poll() is None:
                sample_guard(sampler)
                if time.monotonic()>deadline: raise RuntimeError("Profiler finalization timeout")
                time.sleep(1)
            if proc.returncode: raise RuntimeError("Nsight failed; check private log")
        finally:
            v6.terminate_owned(proc)
    sample_guard(sampler);v15.guard()
    v4.require_free_port()
    with (out/"profiling-gpu.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["relative_seconds",*v4.GPU_FIELDS])
        writer.writerows((t-origin/1e9,*cells) for t,cells in sampler.rows)
    return events,modules


def new_group(start):
    return dict(start_ns=start,end_ns=start,calls=0,total_ns=0,active_ns=0,kernels=defaultdict(lambda:[0,0]))


def kernel_groups(db):
    """Read only; coalesce overlapping GPU intervals, split at >=2 s idle."""
    groups=[]
    with closing(sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True)) as con:
        con.execute("PRAGMA query_only=ON");con.execute("PRAGMA trusted_schema=OFF")
        if not {"start","end","demangledName"}<=v7.columns(con,v7.TABLE) or not {"id","value"}<=v7.columns(con,"StringIds"):
            raise ValueError("Unsupported Systems sqlite schema")
        sql=(f'SELECT k.start,k.end,s.value FROM "{v7.TABLE}" k LEFT JOIN StringIds s '
             'ON k.demangledName=s.id ORDER BY k.start,k.end')
        g=None
        for start,end,name in con.execute(sql):
            if not isinstance(start,int) or not isinstance(end,int) or end<=start or not isinstance(name,str):
                raise ValueError("Invalid kernel record")
            if g is None or start-g["end_ns"]>=SPLIT_NS:
                g=new_group(start);groups.append(g)
            g["active_ns"]+=max(0,end-max(start,g["end_ns"]))
            g["end_ns"]=max(g["end_ns"],end)
            g["calls"]+=1;g["total_ns"]+=end-start
            k=g["kernels"][name];k[0]+=1;k[1]+=end-start
        if not groups: raise ValueError("No CUDA node records")
    return groups


def align(groups,events):
    # Unknown constant host/trace-origin offset. Require exactly one contiguous
    # match and a common feasible offset for *every* request, not just nearest gap.
    if len(events)!=len(COUNTS) or [e["completion_tokens"] for e in events]!=list(COUNTS):
        raise ValueError("Incomplete capture schedule")
    if any(e["end_ns"]<=e["start_ns"] for e in events) or any(
            y["start_ns"]-x["end_ns"]<int((GAP-.1)*1e9) for x,y in zip(events,events[1:])):
        raise ValueError("Invalid host intervals")
    matches=[]
    for i in range(len(groups)-len(events)+1):
        seq=groups[i:i+len(events)]
        lower=max(e["start_ns"]-g["start_ns"]-TOLERANCE_NS for g,e in zip(seq,events))
        upper=min(e["end_ns"]-g["end_ns"]+TOLERANCE_NS for g,e in zip(seq,events))
        if lower<=upper:
            matches.append((i,seq,lower,upper))
    if len(matches)!=1 or matches[0][0]+len(events)!=len(groups):
        raise ValueError("No unique terminal request-group alignment; trace retained privately")
    _,seq,lo,hi=matches[0]
    # Check all preceding groups cannot be within first host request for any
    # feasible offset. Refuse arbitrary launch attribution near boundaries.
    earlier=groups[:-len(events)]
    if earlier and earlier[-1]["end_ns"]+hi>=events[0]["start_ns"]-TOLERANCE_NS:
        raise ValueError("Startup or warmup boundary ambiguous")
    for i,g in enumerate(seq):
        if i and g["start_ns"]+lo<=events[i-1]["end_ns"]+TOLERANCE_NS:
            raise ValueError("Previous request boundary ambiguous")
        if i+1<len(events) and g["end_ns"]+hi>=events[i+1]["start_ns"]-TOLERANCE_NS:
            raise ValueError("Next request boundary ambiguous")
    return seq,hi-lo,len(earlier)


def summarize(groups,events):
    seq,uncertainty,ignored=align(groups,events)
    probes=events[2:]
    if len({e["prompt_tokens"] for e in probes})!=1:
        raise ValueError("Unequal prompt token counts")
    for n in (1,128):
        if len({e["output_sha256"] for e in probes if e["completion_tokens"]==n})!=1:
            raise ValueError("Non-reproducible same-length output")
    if len({(e["draft_tokens"],e["accepted_draft_tokens"]) for e in probes if e["completion_tokens"]==128})!=1:
        raise ValueError("Non-reproducible draft counters")
    paired=[]
    for a,z in ((2,3),(5,4)):
        short,long=seq[a],seq[z]
        delta=long["total_ns"]-short["total_ns"]
        if delta<=0: raise ValueError("Nonpositive differential kernel time")
        by=[]
        for name in short["kernels"].keys()|long["kernels"].keys():
            x=short["kernels"].get(name,(0,0));y=long["kernels"].get(name,(0,0))
            by.append(dict(name=name,delta_calls=y[0]-x[0],delta_ns=y[1]-x[1],
                           delta_ns_per_extra_token=(y[1]-x[1])/127))
        by.sort(key=lambda k:(-k["delta_ns"],k["name"]))
        paired.append(dict(short_sequence=a+1,long_sequence=z+1,extra_tokens=127,
                           delta_kernel_ns=delta,delta_kernel_ns_per_extra_token=delta/127,
                           delta_active_ns=long["active_ns"]-short["active_ns"],
                           delta_calls=long["calls"]-short["calls"],top=by[:20]))
    requests=[dict(sequence=e["sequence"],phase=e["phase"],tokens=e["completion_tokens"],
                   kernel_calls=g["calls"],kernel_sum_ns=g["total_ns"],kernel_union_ns=g["active_ns"],
                   kernel_span_ns=g["end_ns"]-g["start_ns"],**{"evidence":{k:v for k,v in e.items() if k not in ("start_ns","end_ns")}})
              for e,g in zip(events,seq)]
    return dict(requests=requests,pairs=paired,ignored_startup_groups=ignored,
                feasible_offset_width_ns=uncertainty,
                mean_delta_kernel_ns_per_extra_token=statistics.mean(x["delta_kernel_ns_per_extra_token"] for x in paired),
                scope="One-token prefill-dominated reference subtraction; approximate incremental decode workload, not exact phase boundaries.")


def render(p,data):
    lines=["# V18 — Gate34 differential CUDA node trace","",data["scope"],
           "Profiled durations are diagnostic; not native throughput measurements.",""]
    for i,pair in enumerate(data["pairs"],1):
        lines += [f"## Pair {i}: incremental kernel census per extra token",
                  f"Total kernel delta: {pair['delta_kernel_ns_per_extra_token']/1e6:.3f} ms/extra token.",
                  "", "| Kernel | Delta calls | Delta us/extra token |","|---|---:|---:|"]
        for k in pair["top"][:12]:
            name=k["name"].replace("|","\\|").replace("\n"," ").replace("\r"," ")
            lines.append(f"| {name} | {k['delta_calls']} | {k['delta_ns_per_extra_token']/1e3:.3f} |")
        lines.append("")
    lines += ["Kernel duration sums may overlap. Signed differences are not direct hardware-counter measurements.",
              "No model weights, presets, power, clocks or firmware modified. Raw responses and traces private."]
    return "\n".join(lines)+"\n"


def main(a):
    p=plan()
    if a.plan_only:
        print(json.dumps(p,indent=2));return
    v15.v14.verify_evidence(ROOT)
    ctx=v15.preflight(a)
    for directory in (ROOT/"LocalData",ROOT/"LocalData"/"Tuning",ROOT/"LocalData"/"ProfilingPrivate"):
        v15.v12.require_local(directory)
    tool=shutil.which("nsys")
    if not tool: raise RuntimeError("Nsight Systems CLI missing")
    helptext=v4.call([tool,"profile","--help"])
    if any(not v6.has_option(helptext,flag.split("=")[0]) for flag in profiler_args(Path("trace")) if flag.startswith("--")):
        raise RuntimeError("Required Nsight option unavailable")
    p.update(gpu=ctx["gpu"],runtime_artifacts=ctx["inventory"],model_artifacts=ctx["models"],
             profiler_version=v4.call([tool,"--version"]).strip(),removed_environment_keys=ctx["removed"])
    out=v4.session(ROOT/"LocalData"/"Tuning")
    private=ROOT/"LocalData"/"ProfilingPrivate"/out.name
    private.mkdir(parents=True,exist_ok=False)
    print(f"V18 session: {out}\nPrivate trace: {private}",flush=True)
    v4.write_json(out/"RunManifest.json",p)
    events,modules=capture(ctx,p,tool,private,out)
    db=v7.ensure_sqlite(private)
    before=v7.sha(db)
    data=summarize(kernel_groups(db),events)
    if v7.sha(db)!=before: raise RuntimeError("Trace changed during analysis")
    if b.inventory(ctx["candidate"])!=ctx["inventory"] or {x.name:v15.build.fingerprint(x) for x in (ctx["model"],ctx["projector"])}!=ctx["models"]:
        raise RuntimeError("Artifacts changed")
    v15.v14.v9.check_dll(ctx["install"]/"Runtime"/"ggml-cuda.dll")
    summary=dict(p,**data,module_checks=modules,sqlite_sha256=before,trace_sha256=v7.sha(private/"trace.nsys-rep"))
    v4.write_json(out/"PerformanceSummary.json",summary)
    report=render(p,data)
    (out/"PerformanceSummary.md").write_text(report,encoding="utf-8")
    v4.write_json(out/"Completed.json",dict(schema=18,complete=True,kind=p["kind"],deploy=False))
    print(report,flush=True)
    v5.publish(out,a.no_publish)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-root",default=str(v4.DEFAULT_ROOT))
    parser.add_argument("--plan-only",action="store_true")
    parser.add_argument("--no-publish",action="store_true")
    main(parser.parse_args())
