"""V16: isolated MTP probability-threshold screening on the validated Gate34 runtime."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics

spec = importlib.util.spec_from_file_location("v15", Path(__file__).with_name("Experiment-EfficiencyV15.py"))
v15 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v15)
v4, b, v5, ROOT = v15.v4, v15.b, v15.v5, v15.ROOT
THRESHOLDS = {"p010": "0.10", "p025": "0.25", "p050": "0.50"}
BASELINE = "p025"
ORDER = (BASELINE, "p010", "p050", "p050", "p010", BASELINE)
TOKENS = 512
WORKLOADS = ("long", "short", "long", "short")


def plan():
    return dict(schema=16,kind="gate34-mtp-threshold-v16",build_session=v15.SESSION,
                evidence_session=v15.EVIDENCE,prior_session="2026-12-18_15-01-32",
                expected_dll=v15.DLL,driver=v15.v14.DRIVER,power_limit_w=100,
                production_changes=False,deploy=False,mode="text",text_tokens=TOKENS,
                sampling=v15.SAMPLING,thresholds=THRESHOLDS,
                prompt_sha256={k:hashlib.sha256(x.encode()).hexdigest() for k,x in v4.PROMPTS.items()},
                flags={p:{**v15.flags("draft2"),"--spec-draft-p-min":t} for p,t in THRESHOLDS.items()},
                schedule=[dict(block=i+1,round=1+i//3,profile=p,
                               warmup=["long"]*(8 if i==0 else 4),
                               measure=list(WORKLOADS if i<3 else reversed(WORKLOADS)))
                          for i,p in enumerate(ORDER)],
                requests=24,warmup_requests=28,baseline=BASELINE,
                warmup_note="First block contains four extra conditioning requests; no equilibrium claimed.")


def stats(rows):
    if not rows or any(r["Status"]!="OK" or r["Tokens"]!=TOKENS for r in rows):
        raise ValueError("Missing or unsuccessful fixed-length requests")
    emitted=sum(r["Tokens"] for r in rows)
    drafts=sum(r["DraftTokens"] for r in rows)
    accepted=sum(r["AcceptedDraftTokens"] for r in rows)
    rates=[r["Generation"] for r in rows]
    joules=[r["EnergyJ"] for r in rows]
    return dict(runs=len(rows),mean_tps=statistics.mean(rates),min_tps=min(rates),max_tps=max(rates),
                all_at_least_70=min(rates)>=70,
                wall_tps=emitted/sum(r["Seconds"] for r in rows),
                mean_prompt_tps=statistics.mean(r["PromptTPS"] for r in rows),
                tokens_per_j=emitted/sum(joules) if all(j is not None and j>0 for j in joules) else None,
                draft_acceptance=accepted/drafts if drafts else None,
                draft_per_emitted=drafts/emitted,accepted_per_emitted=accepted/emitted,
                nonaccepted_per_emitted=(drafts-accepted)/emitted,
                peak_vram_mib=max(r["PeakVRAMMiB"] for r in rows),
                peak_temp_c=max(r["PeakTemperatureC"] for r in rows),
                exact_within_group=len({r["OutputSHA256"] for r in rows})==1)


def summarize(rows,warm,telemetry,p):
    groups=[]; blocks=[]; comparisons=[]
    baseline=p["baseline"]
    profiles=p["flags"]
    if len(rows)!=p["requests"] or len(warm)!=p["warmup_requests"]:
        raise ValueError("Incomplete experiment schedule")
    for block in p["schedule"]:
        n=block["block"]; profile=block["profile"]
        w=[r for r in warm if r["Run"]==n and r["Profile"]==profile]
        if len(w)!=len(block["warmup"]) or any(r["Workload"]!="long" for r in w):
            raise ValueError("Incomplete block warmup")
        # A descriptive stability check, never an exclusion or temperature control.
        temp_delta=abs(w[-1]["AfterTempC"]-w[-2]["AfterTempC"])
        speed_delta=abs(w[-1]["Generation"]/w[-2]["Generation"]-1)
        entry=dict(block=n,round=block["round"],profile=profile,warmup_end_c=w[-1]["AfterTempC"],
                   warmup_last_temp_delta_c=temp_delta,warmup_last_relative_tps_delta=speed_delta,
                   warmup_stability_hint=temp_delta<=1 and speed_delta<=.03)
        for workload in ("long","short"):
            r=[x for x in rows if x["Run"]==n and x["Profile"]==profile and x["Workload"]==workload]
            if len(r)!=2: raise ValueError("Incomplete block workload")
            blocks.append(dict(entry,workload=workload,**stats(r)))
    for workload in ("long","short"):
        wr=[r for r in rows if r["Workload"]==workload]
        if len({(r["PromptTokens"],r["ProcessedPromptTokens"],r["Tokens"]) for r in wr})!=1:
            raise ValueError("Unequal token counts across profiles; no like-for-like comparison")
        hashes={r["OutputSHA256"] for r in wr if r["Profile"]==baseline}
        for profile in profiles:
            r=[x for x in wr if x["Profile"]==profile]
            g=dict(profile=profile,workload=workload,**stats(r),
                   exact_to_baseline=len(hashes)==1 and {x["OutputSHA256"] for x in r}==hashes)
            groups.append(g)
            if profile==baseline: continue
            pairs=[]
            for rnd in (1,2):
                anchor,candidate=[next(x for x in blocks if x["round"]==rnd and x["profile"]==q and x["workload"]==workload)
                                    for q in (baseline,profile)]
                e0,e1=anchor["tokens_per_j"],candidate["tokens_per_j"]
                pairs.append(dict(round=rnd,delta_tps_pct=100*(candidate["mean_tps"]/anchor["mean_tps"]-1),
                                  delta_tokens_per_j_pct=100*(e1/e0-1) if e0 and e1 else None))
            comparisons.append(dict(profile=profile,workload=workload,pairs=pairs,
                                    mean_paired_tps_delta_pct=statistics.mean(x["delta_tps_pct"] for x in pairs),
                                    faster_in_both_rounds=all(x["delta_tps_pct"]>0 for x in pairs)))
    return dict(groups=groups,blocks=blocks,comparisons=comparisons,telemetry=telemetry,
                decision="SCREENING_ONLY",deploy=False,
                quality_scope="Fixed-length text output hashes; not coding or vision validation.")


def render(s):
    lines=["# V16 — Gate34 MTP threshold screening","",
           "| P-min | Workload | Mean t/s | Min t/s | All ≥70 | GPU tokens/J | Accepted % | Nonaccepted draft/output | Exact vs baseline |",
           "|---|---|---:|---:|---|---:|---:|---:|---|"]
    for g in s["groups"]:
        eff="—" if g["tokens_per_j"] is None else f"{g['tokens_per_j']:.4f}"
        acc="—" if g["draft_acceptance"] is None else f"{100*g['draft_acceptance']:.2f}"
        lines.append(f"| {THRESHOLDS[g['profile']]} | {g['workload']} | {g['mean_tps']:.2f} | {g['min_tps']:.2f} | {g['all_at_least_70']} | {eff} | {acc} | {g['nonaccepted_per_emitted']:.3f} | {g['exact_to_baseline']} |")
    lines+=["","| P-min | Workload | Round 1 delta | Round 2 delta | Mean paired delta |",
            "|---|---|---:|---:|---:|"]
    for c in s["comparisons"]:
        a,b_=c["pairs"]
        lines.append(f"| {THRESHOLDS[c['profile']]} | {c['workload']} | {a['delta_tps_pct']:+.2f}% | {b_['delta_tps_pct']:+.2f}% | {c['mean_paired_tps_delta_pct']:+.2f}% |")
    lines+=["","Warm-up excluded; stability flags are diagnostic, not evidence of equilibrium.",
            "Draft counters measure tokens, not kernel dispatches. Different output hashes are reported, not silently treated as quality-equivalent.",
            "GPU energy includes prompt and wall time; no profiling replay or automatic deployment."]
    return "\n".join(lines)+"\n"


def threshold_server(ctx,profile,private,tag):
    return v15.server(ctx,"draft2","text",private,tag,p_min=THRESHOLDS[profile])


def benchmark(ctx,a,p,*,start_server=threshold_server,summarize_report=summarize,render_report=render):
    for directory in (ROOT/"LocalData",ROOT/"LocalData"/"Tuning",ROOT/"LocalData"/"RuntimePrivate"):
        v15.v12.require_local(directory)
    reasons=v15.probe_reasons()
    v4.GPU_FIELDS=v15.BASE_FIELDS+reasons
    out=v4.session(ROOT/"LocalData"/"Tuning")
    private=ROOT/"LocalData"/"RuntimePrivate"/out.name
    private.mkdir(parents=True,exist_ok=False)
    p.update(gpu=ctx["gpu"],runtime_artifacts=ctx["inventory"],model_artifacts=ctx["models"],
             nvcc_version=ctx["nvcc"],removed_environment_keys=ctx["removed"],optional_clock_reasons=list(reasons))
    v4.write_json(out/"RunManifest.json",p)
    print(f"V{p['schema']} session: {out}",flush=True)
    rows=[]; warm=[]; telemetry=[]; modules=[]; sequence=0
    fixture=b.vision.load_fixture()
    settings=dict(text_tokens=TOKENS,vision_max_tokens=4096,sampling=v15.SAMPLING)
    for block in p["schedule"]:
        profile=block["profile"]
        with start_server(ctx,profile,private,f"block-{block['block']}") as (_,checked):
            modules.append(checked)
            for phase in ("warmup","measure"):
                for workload in block[phase]:
                    sequence+=1
                    entry=dict(sequence=sequence,runtime=profile,round=block["block"])
                    row=b.measured(entry,workload,settings,fixture,out,private)
                    stat=v15.sample_stats(out/f"{sequence:02d}-{profile}-{workload}-gpu.csv",row["Seconds"])
                    telemetry.append(dict(sequence=sequence,block=block["block"],phase=phase,profile=profile,workload=workload,**stat))
                    if phase=="measure":
                        rows.append(row); b.save_rows(out,rows)
                    else:
                        warm.append(row)
                        v4.write_json(private/"warmup-progress.json",warm)
                    print(f"Block {block['block']}/{len(p['schedule'])} {profile} {phase} {workload}: {row['Generation']:.2f} t/s | {row['AfterTempC']:.1f} C",flush=True)
                    v15.guard()
    if b.inventory(ctx["candidate"])!=ctx["inventory"] or {x.name:v15.build.fingerprint(x) for x in (ctx["model"],ctx["projector"])}!=ctx["models"]:
        raise RuntimeError("Artifacts changed")
    v15.v14.v9.check_dll(ctx["install"]/"Runtime"/"ggml-cuda.dll")
    summary={**p,**summarize_report(rows,warm,telemetry,p),"warmup_rows":warm,"module_checks":modules}
    v4.write_json(out/"PerformanceSummary.json",summary)
    report=render_report(summary)
    (out/"PerformanceSummary.md").write_text(report,encoding="utf-8")
    v4.write_json(out/"Completed.json",dict(schema=p["schema"],complete=True,kind=p["kind"],rows=len(rows),deploy=False))
    print(report,flush=True)
    v5.publish(out,a.no_publish)


def main(a):
    p=plan()
    if a.plan_only:
        print(json.dumps(p,indent=2)); return
    v15.v14.verify_evidence(ROOT)
    benchmark(v15.preflight(a),a,p)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-root",default=str(v4.DEFAULT_ROOT))
    parser.add_argument("--plan-only",action="store_true")
    parser.add_argument("--no-publish",action="store_true")
    main(parser.parse_args())
