"""V37: native Gate34 ubatch-headroom experiment, no CUDA rebuild or deployment."""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

spec=importlib.util.spec_from_file_location("v15",Path(__file__).with_name("Experiment-EfficiencyV15.py"))
v15=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v15)
v4,b,v5,v6,v12,ROOT=v15.v4,v15.b,v15.v5,v15.v6,v15.v12,v15.ROOT
PRIOR="2026-12-18_20-07-42"
PRIOR_COMMIT="3c7dead777bba9be3a5e0168ec76cf55be61575a"
PRIOR_FILES={
    "PerformanceSummary.json":"f50379b4898642ad67d2efd18b855cea6e4f3e7d5f8c68ee85c515932f739007",
    "Completed.json":"6f382df70a05073fb3858b9bb9abb8201427480ab6c8604db260f99e496ca692",
    "Results.csv":"9adab423f5d9c15abf1944b249c5066894a58aa253f92ed7a533da73111edc07",
}
CONTEXTS={"default":16384,"ub128":16384}
ORDER=("default","ub128","ub128","default","default","ub128","ub128","default")
WORKLOADS=("short","long","vision")
SLOW_TPS=40
EXPECTED={
    "short":(20,512,441,283,"ead41cb885b780d0071d2bbfbe6698a54b6c4b71beeb829e8db2194bdd2e6a69"),
    "long":(2797,512,366,327,"e17a3bd210e0da5eb186e52ed8a65fa23cdc6814c1826d088a69a12e18e76f10"),
    "vision":(1379,597,431,378,"cc8a6590b7cf4d9aa9931a439b40036e32d536e92112cd7f5eaedf4641b51c77"),
}


def plan():
    fixture,_,prompt=b.vision.load_fixture()
    return dict(schema=37,kind="gate34-ubatch-headroom-v37",build_session=v15.SESSION,
                prior_session=PRIOR,prior_commit=PRIOR_COMMIT,expected_dll=v15.DLL,
                driver=v15.v14.DRIVER,power_limit_w=100,production_changes=False,deploy=False,
                # The pinned common logger maps llama context INFO to TRACE (4).
                mode="vision",flags={k:{**v15.flags("draft2"),"--ctx-size":str(n),
                                       "--verbosity":"4",
                                       **({"--ubatch-size":"128"} if k=="ub128" else {})}
                                     for k,n in CONTEXTS.items()},
                sampling=v15.SAMPLING,text_tokens=512,vision_max_tokens=4096,
                fixture_sha256=fixture["sha256"],vision_prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                prompt_sha256={k:hashlib.sha256(x.encode()).hexdigest() for k,x in v4.PROMPTS.items()},
                schedule=[dict(block=i+1,round=1+i//2,profile=p,warmup=["long"],
                               measure=list(WORKLOADS if (i//2)%2==0 else reversed(WORKLOADS)))
                          for i,p in enumerate(ORDER)],
                requests=24,warmup_requests=8,slow_threshold_tps=SLOW_TPS,
                note="All servers load the projector, even for native text completion. No exclusion of slow runs.",
                wddm_scope="Optional per-owned-server process memory, summed across reported adapters; not measured page faults or physical residency.")


def prior_evidence():
    root=ROOT/"LocalData"/"Tuning"/PRIOR
    v12.require_local(root)
    for path,digest in PRIOR_FILES.items():
        v12.pinned_file(root/path,digest)
    s=v12.read_json(root/"PerformanceSummary.json")
    c=v12.read_json(root/"Completed.json")
    if (s["schema"]!=22 or s["reference_session"]!=v15.SESSION or
        s["runtime_artifacts"]["reference"]["ggml-cuda.dll"]!=v15.DLL or
        s["gpu"]["power_limit_w"]!=100 or not s["equivalence_pass"] or
        c["complete"] is not True or c["rows"]!=24 or c["decision"]!="NO_CLEAR_IMPROVEMENT"):
        raise ValueError("Expected exact completed V22 evidence")


def verify_ubatch(log,profile):
    matches=re.findall(r"(?m)\bn_ubatch[ \t]*=[ \t]*(\d+)[ \t]*\r?$",log)
    if not matches:
        raise RuntimeError("No n_ubatch in server log")
    # First llama context is the main model. Draft contexts may differ.
    value=int(matches[0])
    if (profile=="ub128" and value!=128) or (profile=="default" and value<=128):
        raise RuntimeError(f"Unexpected main n_ubatch for {profile}: {value}")
    return value


@contextlib.contextmanager
def server(ctx,profile,private,tag,p):
    path=ctx["candidate"]
    f=p["flags"][profile]
    args=[str(path/"llama-server.exe"),"--host","127.0.0.1","--port",str(v4.PORT),
          "--model",str(ctx["model"]),"--alias","Bonsai-V11","--jinja","--mmproj",str(ctx["projector"])]
    args += [x for kv in f.items() for x in kv]
    v4.require_free_port()
    v15.guard()
    logpath=private/(tag+"-server.log")
    with logpath.open("wb") as log:
        proc=subprocess.Popen(args,cwd=path,env=ctx["env"],stdin=subprocess.DEVNULL,stdout=log,
                              stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            v5.wait_ready(proc)
            modules=b.loaded_modules(proc,ctx["pwsh"],path.resolve(),ctx["toolkit"],private/(tag+"-modules.json"),{})
            v12.validate_dependencies(modules)
            ready=logpath.read_text(encoding="utf-8",errors="replace")
            slots=re.findall(r"\bn_ctx_slot\s*=\s*(\d+)",ready)
            if not slots or any(int(n)!=CONTEXTS[profile] for n in slots):
                raise RuntimeError("Could not verify actual server slot context; inspect private log")
            try:
                actual=verify_ubatch(ready,profile)
            except RuntimeError as exc:
                raise RuntimeError(f"{profile}: {exc}. Inspect {logpath}") from exc
            yield proc,dict(modules,actual_ubatch=actual,profile=profile)
        finally:
            v6.terminate_owned(proc)


@contextlib.contextmanager
def wddm_sampler(ctx,pid,private,tag):
    raw=private/(tag+"-wddm.jsonl")
    err=private/(tag+"-wddm.stderr.log")
    with raw.open("wb") as stream,err.open("wb") as errors:
        proc=None
        try:
            proc=subprocess.Popen([ctx["pwsh"],"-NoProfile","-NonInteractive","-ExecutionPolicy","Bypass","-File",
                str(Path(__file__).with_name("Sample-WddmV23.ps1")),"-TargetPid",str(pid)],
                stdin=subprocess.DEVNULL,stdout=stream,stderr=errors,
                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            yield raw
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill(); proc.wait(timeout=5)


def memory_samples(path):
    rows=[]
    for line in path.read_text(encoding="utf-8-sig",errors="replace").splitlines():
        try:
            r=json.loads(line)
            if (type(r["time_ms"]) is int and r["available"] is True and
                all(type(r[k]) is int and r[k]>=0 for k in ("dedicated_bytes","shared_bytes","committed_bytes"))):
                rows.append(r)
        except (ValueError,KeyError,TypeError):
            continue
    return rows


def memory_stats(samples,start_ms,end_ms):
    r=[x for x in samples if start_ms<=x["time_ms"]<=end_ms]
    s=dict(samples=len(r),available=bool(r))
    for k in ("dedicated_bytes","shared_bytes","committed_bytes"):
        values=[x[k]/1048576 for x in r]
        s[k.replace("_bytes","_median_mib")]=statistics.median(values) if values else None
        s[k.replace("_bytes","_peak_mib")]=max(values) if values else None
    return s


def signature(row):
    return (row["PromptTokens"],row["Tokens"],row["DraftTokens"],row["AcceptedDraftTokens"],row["OutputSHA256"])


def equivalent(row):
    return (row["Status"]=="OK" and row["ProcessedPromptTokens"]==row["PromptTokens"] and
            signature(row)==EXPECTED[row["Workload"]] and
            (row["Workload"]!="vision" or (row["QualityStatus"]=="PASS" and row["CorrectFields"]==17)))


def summarize(rows,telemetry,p):
    if len(rows)!=p["requests"] or len(telemetry)!=len(rows):
        raise ValueError("Incomplete measurements")
    if len({r["Sequence"] for r in rows})!=len(rows) or {t["sequence"] for t in telemetry}!={r["Sequence"] for r in rows}:
        raise ValueError("Unmatched telemetry")
    groups=[]
    for profile in CONTEXTS:
        for workload in WORKLOADS:
            r=[x for x in rows if x["Profile"]==profile and x["Workload"]==workload]
            if len(r)!=4 or {x["Run"] for x in r}!={1,2,3,4}:
                raise ValueError("Missing balanced cell")
            speed=[x["Generation"] for x in r]
            if any(not math.isfinite(x) or x<=0 for x in speed): raise ValueError("Invalid throughput")
            energy=[x["EnergyJ"] for x in r]
            tt=[t for t in telemetry if t["sequence"] in {x["Sequence"] for x in r}]
            groups.append(dict(profile=profile,workload=workload,mean_tps=statistics.mean(speed),
                median_seconds=statistics.median(x["Seconds"] for x in r),median_tps=statistics.median(speed),min_tps=min(speed),max_tps=max(speed),
                slow_runs=sum(x<SLOW_TPS for x in speed),all_at_least_70=min(speed)>=70,
                tokens_per_j=sum(x["Tokens"] for x in r)/sum(energy) if all(e and e>0 for e in energy) else None,
                peak_vram_mib=max(x["PeakVRAMMiB"] for x in r),
                minimum_headroom_mib=p["gpu"]["vram_mib"]-max(x["PeakVRAMMiB"] for x in r),
                exact_v22=all(equivalent(x) for x in r),
                wddm_observed_requests=sum(t["wddm"]["available"] for t in tt)))
    pairs=[]
    for workload in WORKLOADS:
        for n in range(1,5):
            a,c=[next(r for r in rows if r["Profile"]==q and r["Workload"]==workload and r["Run"]==n) for q in CONTEXTS]
            pairs.append(dict(workload=workload,round=n,delta_tps_pct=100*(c["Generation"]/a["Generation"]-1),
                comparable=equivalent(a) and equivalent(c),baseline_slow=a["Generation"]<SLOW_TPS,
                candidate_slow=c["Generation"]<SLOW_TPS))
    exact=all(g["exact_v22"] for g in groups)
    old=[g for g in groups if g["profile"]=="default"]
    new=[g for g in groups if g["profile"]=="ub128"]
    slow_old=sum(g["slow_runs"] for g in old); slow_new=sum(g["slow_runs"] for g in new)
    if not exact: decision="EQUIVALENCE_FAILED"
    elif slow_new<=slow_old and (slow_new<slow_old or all(c["minimum_headroom_mib"] >= a["minimum_headroom_mib"]+64 for a,c in zip(old,new))) and all(a["tokens_per_j"] is not None and c["tokens_per_j"] is not None and
        c["median_seconds"]<=1.03*a["median_seconds"] and c["median_tps"]>=.97*a["median_tps"] and c["tokens_per_j"]>=.97*a["tokens_per_j"] for a,c in zip(old,new)):
        decision="HEADROOM_PROMISING_REPLICATE"
    else: decision="NO_CLEAR_HEADROOM_BENEFIT"
    return dict(groups=groups,pairs=pairs,telemetry=telemetry,exact_v22=exact,slow_baseline=slow_old,
                slow_candidate=slow_new,decision=decision,deploy=False)


def render(s):
    lines=["# V37 — Gate34 microbatch headroom","",
           "| Profile | Workload | Mean t/s | Median | Median seconds | Min | Slow (<40) | Tokens/J | Headroom MiB | Exact | WDDM requests |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for g in s["groups"]:
        e="n/a" if g["tokens_per_j"] is None else f'{g["tokens_per_j"]:.4f}'
        lines.append(f'| {g["profile"]} | {g["workload"]} | {g["mean_tps"]:.2f} | {g["median_tps"]:.2f} | {g["median_seconds"]:.2f} | {g["min_tps"]:.2f} | {g["slow_runs"]}/4 | {e} | {g["minimum_headroom_mib"]:.0f} | {g["exact_v22"]} | {g["wddm_observed_requests"]}/4 |')
    lines+=["",f'**{s["decision"]}**; slow runs {s["slow_baseline"]}/12 vs {s["slow_candidate"]}/12.',
            "No slow-run exclusions. WDDM process memory is optional and not proof of migration or paging.",
            "Both profiles retain 16K and GPU vision. Compare request latency as well as decode speed.",
            "Same Gate34 DLL, MTP and KV formats; no hardware or production changes."]
    return "\n".join(lines)+"\n"


def benchmark(ctx,a,p):
    for d in (ROOT/"LocalData",ROOT/"LocalData"/"Tuning",ROOT/"LocalData"/"RuntimePrivate"):
        v12.require_local(d)
    reasons=v15.probe_reasons()
    v4.GPU_FIELDS=v15.BASE_FIELDS+reasons
    out=v4.session(ROOT/"LocalData"/"Tuning")
    private=ROOT/"LocalData"/"RuntimePrivate"/out.name
    private.mkdir(parents=True,exist_ok=False)
    p.update(gpu=ctx["gpu"],runtime_artifacts=ctx["inventory"],model_artifacts=ctx["models"],
             nvcc_version=ctx["nvcc"],optional_clock_reasons=list(reasons))
    v4.write_json(out/"RunManifest.json",p)
    print(f"V37 session: {out}",flush=True)
    rows=[]; warm=[]; telemetry=[]; modules=[]; sequence=0
    fixture=b.vision.load_fixture()
    for block in p["schedule"]:
        tag=f'block-{block["block"]}'; profile=block["profile"]; pending=[]
        with server(ctx,profile,private,tag,p) as (proc,checked):
            modules.append(checked)
            with wddm_sampler(ctx,proc.pid,private,tag) as raw:
                for phase in ("warmup","measure"):
                    for workload in block[phase]:
                        sequence+=1
                        entry=dict(sequence=sequence,runtime=profile,round=block["round"])
                        start=int(time.time()*1000)
                        row=b.measured(entry,workload,p,fixture,out,private)
                        end=int(time.time()*1000)
                        stat=v15.sample_stats(out/f"{sequence:02d}-{profile}-{workload}-gpu.csv",row["Seconds"])
                        if phase=="measure":
                            rows.append(row); b.save_rows(out,rows)
                            pending.append((sequence,start,end,stat))
                        else: warm.append(row)
                        print(f'{tag} {profile} {phase} {workload}: {row["Generation"]:.2f} t/s',flush=True)
                        v15.guard()
            samples=memory_samples(raw)
            for seq,start,end,stat in pending:
                telemetry.append(dict(sequence=seq,**stat,wddm=memory_stats(samples,start,end)))
    if len(warm)!=p["warmup_requests"]: raise ValueError("Incomplete warmup")
    if b.inventory(ctx["candidate"])!=ctx["inventory"] or {x.name:v15.build.fingerprint(x) for x in (ctx["model"],ctx["projector"])}!=ctx["models"]:
        raise RuntimeError("Artifact changed")
    v15.v14.v9.check_dll(ctx["install"]/"Runtime"/"ggml-cuda.dll")
    if len({m["actual_ubatch"] for m in modules if m["profile"]=="default"})!=1:
        raise ValueError("Unstable baseline microbatch")
    result=dict(p,**summarize(rows,telemetry,p),warmup_rows=warm,module_checks=modules)
    v4.write_json(out/"PerformanceSummary.json",result)
    report=render(result)
    (out/"PerformanceSummary.md").write_text(report,encoding="utf-8")
    v4.write_json(out/"Completed.json",dict(schema=37,complete=True,kind=p["kind"],rows=len(rows),decision=result["decision"],deploy=False))
    print(report,flush=True)
    v5.publish(out,a.no_publish)


def main(a):
    p=plan()
    if a.plan_only:
        print(json.dumps(p,indent=2)); return
    prior_evidence()
    ctx=v15.preflight(a)
    benchmark(ctx,a,p)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-root",default=str(v4.DEFAULT_ROOT))
    parser.add_argument("--plan-only",action="store_true")
    parser.add_argument("--no-publish",action="store_true")
    main(parser.parse_args())
