"""Recompute V42/V43 paired results from the published CSVs. Python 3.10+."""
import csv
import itertools
import json
import math
import statistics
from pathlib import Path

root = Path(__file__).resolve().parents[1]/"research"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(folder, filename):
    with (folder/filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify_energy(row, samples):
    t = [(float(x["relative_seconds"]),float(x["power.draw"])) for x in samples]
    check(len(t)==int(row["GpuSamples"]) and all(x["Profile"]==row["Profile"] and
          float(x["power.limit"])==float(row["CapW"]) for x in samples),"GPU sample mismatch")
    end = float(row["Seconds"])
    check(t[0][0]<=0 and t[-1][0]>=end,"Missing request boundaries")
    energy = 0
    for (a,p),(b,q) in zip(t,t[1:]):
        check(0 < b-a <= 1.5,"Invalid sample interval")
        lo,hi = max(0,a),min(end,b)
        if hi>lo:
            energy += (hi-lo)*(p+(q-p)*((hi+lo)/2-a)/(b-a))
    check(abs(energy-float(row["EnergyJ"]))<0.1,"Energy mismatch")
    check(abs(int(row["Tokens"])/energy-float(row["TokensPerJ"]))<0.0001,"Efficiency mismatch")


def report(version):
    folder = root/version
    v42 = version=="V42"
    rows = read(folder,"results.csv")
    config = json.loads((folder/"configuration.json").read_text())
    names = ["reference","gate34"] if v42 else list("ABC")
    orders = [names,names[::-1]]*5 if v42 else list(itertools.permutations(names))
    check(len(rows)==3*len(orders)*len(names),"Unexpected row count")
    for cap in ("100","150","200"):
        runs = [r for r in rows if r["CapW"]==cap]
        samples = read(folder,f"gpu-{cap}W.csv")
        check(sum(int(r["GpuSamples"]) for r in runs)==len(samples),"GPU row count")
        for i,(row,profile) in enumerate(zip(runs,itertools.chain.from_iterable(orders),strict=True)):
            check(row["Profile"]==profile and int(row["Run"])==1+i//len(names)
                  and int(row["Sequence"])==i+1,"Wrong order")
            check(int(row["Tokens"])==config["text_tokens"] and row["PromptTokens"]=="2797","Token count")
            check(abs(float(row["Generation"])*float(row["DecodeMs"])/1000-(int(row["Tokens"])-1))<0.1,"Decode timing")
            verify_energy(row,[s for s in samples if s["Sequence"]==row["Sequence"]])
        for left,right in itertools.combinations(names,2):
            a,b=([row for row in runs if row["Profile"]==n] for n in (left,right))
            matches=sum(x["OutputSHA256"]==y["OutputSHA256"] for x,y in zip(a,b))
            check(matches==(len(a) if v42 or left=="B" else 0),"Unexpected output comparison")
            def change(k):
                return [100*(float(y[k])/float(x[k])-1) for x,y in zip(a,b)]
            d=change("Generation")
            print(f"{version} {cap}W {right}/{left} mean {statistics.mean(d):+.2f}% "
                  f"median {statistics.median(d):+.2f}% wins {sum(x>0 for x in d)}/{len(d)} "
                  f"tokens/J {statistics.mean(change('TokensPerJ')):+.2f}% identical {matches}/{len(a)}")
    return config


if __name__=="__main__":
    a,b = report("V42"),report("V43")
    inv=a["runtime_artifacts"]
    check(inv["gate34"]==b["gate34"],"Gate34 inventory mismatch")
    check({k for k in inv["reference"] if inv["reference"][k]!=inv["gate34"][k]}=={"ggml-cuda.dll"},
          "Unmatched build")
    check(a["flags"]==b["flags"] and a["sampling"]==b["sampling"] and
          a["text_prompt_sha256"]["long"]==b["prompt_sha256"],"Different tuned settings")
