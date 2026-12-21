"""V21: bounded no-replay Systems comparison, Gate34 versus validated Rows2."""
import argparse
from collections import defaultdict
from contextlib import closing
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sqlite3
import statistics
import subprocess

spec=importlib.util.spec_from_file_location("v20",Path(__file__).with_name("Profile-CudaV20.py"))
v20=importlib.util.module_from_spec(spec);spec.loader.exec_module(v20)
v18,v19,v13,v15=v20.v18,v20.v19,v20.v13,v20.v15
v4,v5,v6,v7,b,ROOT=v18.v4,v18.v5,v18.v6,v18.v7,v18.b,v18.ROOT
KIND="gate34-rows2-differential-trace-v21"
RUNTIMES=("reference","rows2")
LABELS={"reference":"Gate34","rows2":"Rows2"}
TEMPLATES={"reference":(3,4,1,0),"rows2":(3,2,1,0)}
GEOMETRY={"reference":v20.LARGE,"rows2":v20.ROWS2}


def plan(reverse=False):
    p=v18.plan()
    p.update(schema=21,kind=KIND,reference_session=v15.SESSION,reference_dll=v15.DLL,
             candidate_session=v13.CANDIDATE,candidate_dll=v13.DLL,
             order=list(reversed(RUNTIMES)) if reverse else list(RUNTIMES),
             expected_geometry=GEOMETRY,templates={n:list(t) for n,t in TEMPLATES.items()},
             scope="Two fresh isolated Systems node traces; signed 128-minus-1-token differential. "
                   "No replay, hardware counters, exact phase attribution, or native throughput claim.")
    return p


def geometry_census(db,seq,runtime):
    """Verify counts and durations against aligned full kernel groups."""
    wanted=TEMPLATES[runtime]
    data=[defaultdict(lambda:[0,0]) for _ in seq]
    def matches(name):
        m=v19.PATTERN.search(name) if isinstance(name,str) else None
        return bool(m and tuple(map(int,m.groups()))==wanted)
    with closing(sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True)) as con:
        con.execute("PRAGMA query_only=ON");con.execute("PRAGMA trusted_schema=OFF")
        if not {"start","end","demangledName",*v19.FIELDS}<=v7.columns(con,v7.TABLE):
            raise ValueError("Trace lacks launch geometry")
        sql=(f'SELECT k.start,k.end,s.value,{",".join("k."+f for f in v19.FIELDS)} '
             f'FROM "{v7.TABLE}" k LEFT JOIN StringIds s ON k.demangledName=s.id ORDER BY k.start,k.end')
        index=0
        for start,end,name,*shape in con.execute(sql):
            if not matches(name):
                continue
            if end<=start or any(type(x) is not int or x<=0 for x in shape[:6]) or any(type(x) is not int or x<0 for x in shape[6:]):
                raise ValueError("Invalid target geometry")
            while index<len(seq) and start>=seq[index]["end_ns"]:
                index+=1
            if index>=len(seq) or start<seq[index]["start_ns"]:
                continue
            if end>seq[index]["end_ns"]:
                raise ValueError("Kernel overlaps a request boundary")
            row=data[index][(name,tuple(shape))]
            row[0]+=1;row[1]+=end-start
    result=[]
    for group,by in zip(seq,data):
        sums=defaultdict(lambda:[0,0])
        target=[0,0]
        geometries=[]
        for (name,shape),values in sorted(by.items()):
            sums[name][0]+=values[0];sums[name][1]+=values[1]
            launch=dict(zip(v19.FIELDS,shape))
            if launch==GEOMETRY[runtime]:
                target[0]+=values[0];target[1]+=values[1]
            geometries.append(dict(kernel=name,launch=launch,calls=values[0],total_ns=values[1]))
        expected={n:v for n,v in group["kernels"].items() if matches(n)}
        if dict(sums)!=expected:
            raise ValueError("Geometry census does not reproduce aligned group totals")
        result.append(dict(large_calls=target[0],large_ns=target[1],geometries=geometries))
    return result


def capture_summary(db,events,runtime):
    groups=v18.kernel_groups(db)
    summary=v18.summarize(groups,events)
    seq,_,_=v18.align(groups,events)
    geo=geometry_census(db,seq,runtime)
    pairs=[]
    for i,(a,z) in enumerate(v19.PAIRS):
        short,long=geo[a],geo[z]
        calls=long["large_calls"]-short["large_calls"]
        ns=long["large_ns"]-short["large_ns"]
        pairs.append(dict(pair=i+1,short_calls=short["large_calls"],long_calls=long["large_calls"],
                          delta_calls=calls,delta_ns=ns,delta_ns_per_extra_token=ns/127,
                          mean_ns_per_incremental_call=ns/calls if calls>0 and ns>0 else None,
                          total_delta_kernel_ns_per_extra_token=summary["pairs"][i]["delta_kernel_ns_per_extra_token"]))
    return dict(runtime=runtime,requests=summary["requests"],target_geometry=GEOMETRY[runtime],
                target_requests=geo,target_pairs=pairs,within_runtime=summary)


def compare(a,c):
    if (a["runtime"],c["runtime"])!=RUNTIMES:
        raise ValueError("Expected Gate34 and Rows2")
    # Compare prompt length, requested completion count, exact text hash and
    # draft counters across all six requests. Mismatches are diagnostic only.
    fields=("prompt_tokens","completion_tokens","output_sha256","draft_tokens","accepted_draft_tokens")
    e=[r["evidence"] for r in a["requests"]];f=[r["evidence"] for r in c["requests"]]
    if len(e)!=6 or len(f)!=6 or len(a["target_pairs"])!=2 or len(c["target_pairs"])!=2:
        raise ValueError("Incomplete comparison")
    matches=[all(x[k]==y[k] for k in fields) for x,y in zip(e,f)]
    pairs=[]
    for x,y in zip(a["target_pairs"],c["target_pairs"]):
        valid=(all(matches) and x["short_calls"]==y["short_calls"]==0
               and x["delta_calls"]==y["delta_calls"]>0 and
               x["delta_ns"]>0 and y["delta_ns"]>0)
        pairs.append(dict(pair=x["pair"],reference=x,rows2=y,comparable=valid,
                          large_latency_change_pct=100*(y["delta_ns"]/x["delta_ns"]-1) if valid else None,
                          total_kernel_delta_change_pct=100*(y["total_delta_kernel_ns_per_extra_token"]/
                                                             x["total_delta_kernel_ns_per_extra_token"]-1) if valid else None))
    valid=all(p["comparable"] for p in pairs) and len({p["reference"]["delta_calls"] for p in pairs})==1
    return dict(request_evidence_matches=matches,comparable=valid,pairs=pairs,
                mean_large_latency_change_pct=statistics.mean(p["large_latency_change_pct"] for p in pairs) if valid else None,
                mean_total_kernel_delta_change_pct=statistics.mean(p["total_kernel_delta_change_pct"] for p in pairs) if valid else None,
                proven_same_tensor=False,native_throughput_measured=False,deploy=False)


def render(summary):
    c=summary["comparison"]
    lines=["# V21 — Gate34 / Rows2 no-replay differential trace","",
           "Negative change means lower traced duration. No native throughput claim.","",
           f"Request evidence matches: {sum(c['request_evidence_matches'])}/6.",
           f"Comparable differential pairs: {c['comparable']}.","",
           "| Pair | Gate34 large calls | Rows2 large calls | Gate34 mean µs/call | Rows2 mean µs/call | Change |",
           "|---:|---:|---:|---:|---:|---:|"]
    fmt=lambda x: f"{x/1000:.3f}" if x is not None else "n/a"
    for p in c["pairs"]:
        a,z=p["reference"],p["rows2"]
        change=f"{p['large_latency_change_pct']:+.2f}%" if p["comparable"] else "n/a"
        lines.append(f"| {p['pair']} | {a['delta_calls']} | {z['delta_calls']} | {fmt(a['mean_ns_per_incremental_call'])} | {fmt(z['mean_ns_per_incremental_call'])} | {change} |")
    if c["comparable"]:
        lines += ["",f"Mean large kernel change: {c['mean_large_latency_change_pct']:+.2f}%.",
                  f"Mean whole-trace incremental kernel sum change: {c['mean_total_kernel_delta_change_pct']:+.2f}%."]
    else:
        lines += ["","Evidence or workload/geometry count mismatch; no aggregate speedup conclusion."]
    lines += ["","The two all-model binaries differ in more than Control3. Compatible geometry does not prove same tensor or decode phase. "
              "Signed kernel sums may overlap. Native quality, sustained performance and any targeted patch remain separate experiments.",""]
    return "\n".join(lines)


def main(a):
    p=plan(a.reverse)
    if a.plan_only:
        print(json.dumps(p,indent=2));return
    v15.v14.verify_evidence(ROOT)
    ctx=v15.preflight(a)
    evidence=v13.plan("control3",1,0)
    rows2=v13.evidence(evidence)["rows2"]
    dirs={"reference":ctx["candidate"],"rows2":rows2}
    for directory in (ROOT/"LocalData",ROOT/"LocalData"/"Tuning",ROOT/"LocalData"/"ProfilingPrivate"):
        v15.v12.require_local(directory)
    before={n:b.inventory(d) for n,d in dirs.items()}
    envs={n:b.runtime_env(d,ctx["toolkit"],os.environ)[0] for n,d in dirs.items()}
    tool=shutil.which("nsys")
    if not tool:
        raise RuntimeError("Nsight Systems CLI missing")
    helptext=v4.call([tool,"profile","--help"])
    if any(not v6.has_option(helptext,flag.split("=")[0]) for flag in v18.profiler_args(Path("trace")) if flag.startswith("--")):
        raise RuntimeError("Required Nsight option unavailable")
    for n,d in dirs.items():
        server_help=subprocess.check_output([str(d/"llama-server.exe"),"--help"],cwd=d,env=envs[n],
                          stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,timeout=60).decode("utf-8",errors="replace")
        v20.v10.guard_tools(server_help,[*v6.SERVER_FLAGS,*p["flags"]])
    p.update(gpu=ctx["gpu"],runtime_artifacts=before,model_artifacts=ctx["models"],comparison_sha256=evidence["comparison_sha256"],
             profiler_version=v4.call([tool,"--version"]).strip())
    out=v4.session(ROOT/"LocalData"/"Tuning")
    private=ROOT/"LocalData"/"ProfilingPrivate"/out.name
    private.mkdir(parents=True,exist_ok=False)
    print(f"V21 session: {out}\nPrivate traces: {private}",flush=True)
    v4.write_json(out/"RunManifest.json",p)
    captures={}
    for n in p["order"]:
        print(f"Tracing {LABELS[n]} (six V18 requests, bounded 300 s capture)",flush=True)
        v4.require_free_port();v15.guard()
        loc=private/n
        loc.mkdir()
        local_ctx=dict(ctx,candidate=dirs[n],inventory=before[n],env=envs[n])
        events,modules=v18.capture(local_ctx,p,tool,loc,loc)
        db=v7.ensure_sqlite(loc)
        dbsha=v7.sha(db)
        result=capture_summary(db,events,n)
        if v7.sha(db)!=dbsha:
            raise RuntimeError("Trace changed during analysis")
        result.update(module_checks=modules,sqlite_sha256=dbsha,trace_sha256=v7.sha(loc/"trace.nsys-rep"))
        captures[n]=result
        v4.write_json(loc/"capture-summary.json",result)
        if b.inventory(dirs[n])!=before[n]:
            raise RuntimeError("Runtime changed during capture")
    if before!={n:b.inventory(d) for n,d in dirs.items()} or {x.name:v15.build.fingerprint(x) for x in (ctx["model"],ctx["projector"])}!=ctx["models"]:
        raise RuntimeError("Runtime/model artifacts changed")
    v15.v14.v9.check_dll(ctx["install"]/"Runtime"/"ggml-cuda.dll")
    v15.guard()
    summary=dict(p,captures=captures,comparison=compare(captures["reference"],captures["rows2"]))
    for n in RUNTIMES:
        shutil.copyfile(private/n/"profiling-gpu.csv",out/(n+"-profiling-gpu.csv"))
    v4.write_json(out/"PerformanceSummary.json",summary)
    report=render(summary)
    (out/"PerformanceSummary.md").write_text(report,encoding="utf-8")
    v4.write_json(out/"Completed.json",dict(schema=21,complete=True,kind=KIND,deploy=False))
    print(report,flush=True);print(f"Completed: {out}",flush=True)
    v5.publish(out,a.no_publish)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-root",default=str(v4.DEFAULT_ROOT))
    parser.add_argument("--plan-only",action="store_true")
    parser.add_argument("--reverse",action="store_true",help="Rows2 first for counterbalanced repeat")
    parser.add_argument("--no-publish",action="store_true")
    main(parser.parse_args())
