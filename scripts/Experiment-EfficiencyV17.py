"""V17: isolated target KV-cache format screening at the existing 100 W cap."""
import argparse
import importlib.util
import json
from pathlib import Path
import statistics

spec = importlib.util.spec_from_file_location("v16", Path(__file__).with_name("Experiment-EfficiencyV16.py"))
v16 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v16)
v15, v4, ROOT = v16.v15, v16.v4, v16.ROOT

CACHE_FORMATS = {
    "q8": ("q8_0", "q8_0"),
    "q4k": ("q4_0", "q8_0"),
    "q4v": ("q8_0", "q4_0"),
}
ORDER = ("q8", "q4k", "q4v", "q4v", "q4k", "q8")
PRIOR_SESSION = "2026-12-18_15-47-32"


def plan():
    p = v16.plan()
    p.pop("thresholds")
    p.update(schema=17,kind="gate34-target-kv-v17",prior_session=PRIOR_SESSION,
             baseline="q8",cache_formats={k:dict(k=v[0],v=v[1]) for k,v in CACHE_FORMATS.items()},
             flags={name:{**v15.flags("draft2"),"--cache-type-k":k,"--cache-type-v":v}
                    for name,(k,v) in CACHE_FORMATS.items()},
             schedule=[dict(block=i+1,round=1+i//3,profile=name,
                            warmup=["long"]*(8 if i==0 else 4),
                            measure=list(v16.WORKLOADS if i<3 else reversed(v16.WORKLOADS)))
                       for i,name in enumerate(ORDER)])
    return p


def start_server(ctx,profile,private,tag):
    return v15.server(ctx,"draft2","text",private,tag,p_min="0.25",cache_variant=profile)


def summarize(rows,warm,telemetry,p):
    s = v16.summarize(rows,warm,telemetry,p)
    total = float(p["gpu"]["vram_mib"])
    for group in s["groups"]:
        group["minimum_sampled_headroom_mib"] = total-group["peak_vram_mib"]
        active = [t for t in telemetry if t["phase"]=="measure" and t["profile"]==group["profile"]
                  and t["workload"]==group["workload"] and t["active_samples"]>0]
        for key in ("mean_clock_mhz","mean_memory_clock_mhz","mean_power_w","mean_temp_c"):
            vals = [(t[key],t["active_samples"]) for t in active if t.get(key) is not None]
            group[key] = sum(value*n for value,n in vals)/sum(n for _,n in vals) if vals else None
    for c in s["comparisons"]:
        anchor,candidate = [next(g for g in s["groups"] if g["profile"]==name and g["workload"]==c["workload"])
                            for name in (p["baseline"],c["profile"])]
        c["peak_vram_saved_mib"] = anchor["peak_vram_mib"]-candidate["peak_vram_mib"]
        c["energy_improved_both_rounds"] = all(pair["delta_tokens_per_j_pct"] is not None and
                                             pair["delta_tokens_per_j_pct"]>0 for pair in c["pairs"])
        c["exact_to_baseline"] = candidate["exact_to_baseline"]
        c["performance_candidate"] = c["faster_in_both_rounds"] and c["energy_improved_both_rounds"]
    s["quality_scope"] = "Reduced target KV precision can change output; text hashes do not validate coding, vision or long-context recall."
    return s


def render(s):
    def fmt(n,d=2):
        return "—" if n is None else f"{n:.{d}f}"
    lines = ["# V17 — Gate34 target KV-cache screening","",
             "| Profile (K/V) | Workload | Mean t/s | Min t/s | GPU tokens/J | Peak VRAM MiB | Headroom MiB | Active clock MHz | Exact vs q8 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for g in s["groups"]:
        k,v = CACHE_FORMATS[g["profile"]]
        lines.append(f"| {k}/{v} | {g['workload']} | {fmt(g['mean_tps'])} | {fmt(g['min_tps'])} | {fmt(g['tokens_per_j'],4)} | {fmt(g['peak_vram_mib'],0)} | {fmt(g['minimum_sampled_headroom_mib'],0)} | {fmt(g['mean_clock_mhz'],0)} | {g['exact_to_baseline']} |")
    lines += ["","| Variant | Workload | Round 1 t/s delta | Round 2 t/s delta | Peak MiB saved | Speed & energy improved both rounds |",
              "|---|---|---:|---:|---:|---|"]
    for c in s["comparisons"]:
        a,b = c["pairs"]
        lines.append(f"| {c['profile']} | {c['workload']} | {a['delta_tps_pct']:+.2f}% | {b['delta_tps_pct']:+.2f}% | {c['peak_vram_saved_mib']:.0f} | {c['performance_candidate']} |")
    lines += ["","All profiles retain 16k context, draft2, p-min 0.25 and q4_0 draft KV.",
              "Peak VRAM is GPU-wide sampled allocation, not evidence of paging or cache-only memory savings.",
              "Active clocks are request-wide samples, not decode-only or causal evidence.",
              "Warmup excluded; no quality equivalence inferred from speed or hashes. No deployment."]
    return "\n".join(lines)+"\n"


def main(a):
    p=plan()
    if a.plan_only:
        print(json.dumps(p,indent=2))
        return
    v15.v14.verify_evidence(ROOT)
    ctx=v15.preflight(a)
    v16.benchmark(ctx,a,p,start_server=start_server,summarize_report=summarize,render_report=render)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-root",default=str(v4.DEFAULT_ROOT))
    parser.add_argument("--plan-only",action="store_true")
    parser.add_argument("--no-publish",action="store_true")
    main(parser.parse_args())
