"""Gate34 power sensitivity. Read-only telemetry, manual 100 to 220 W sequence."""
import argparse
import contextlib
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import statistics
import subprocess
import time

spec = importlib.util.spec_from_file_location("v37", Path(__file__).with_name("Experiment-ResidencyV37.py"))
v37 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v37)
v15, v4, b, v5, v6, v12, ROOT = v37.v15, v37.v4, v37.b, v37.v5, v37.v6, v37.v12, v37.ROOT
v14, SESSION, DLL, build = v15.v14, v15.SESSION, v15.DLL, v15.build
PHASES = {"A100":100,"B125":125,"C150":150,"D175":175,"E200":200,"F220":220}
TASKS = ("short", "long", "vision", "extended")


def plan():
    base = v37.plan()
    flags = dict(base["flags"]["default"])
    flags["--ubatch-size"] = "512"
    return dict(schema=39, kind="gate34-power-sweep-v39", phases=PHASES,
                flags=flags, rounds=4, requests=96, warmups=24, extended_tokens=8192, extended_prompt="short",
                schedule=[list(TASKS if i%2==0 else reversed(TASKS)) for i in range(4)],
                projector_loaded=True, automatic_power_changes=False,
                **{k:base[k] for k in ("build_session","expected_dll","driver","sampling",
                    "text_tokens","vision_max_tokens","fixture_sha256","vision_prompt_sha256",
                    "prompt_sha256","production_changes","deploy")})


def require_cap(value, cap):
    if cap not in (*PHASES.values(),124,126,174,176) or not math.isfinite(float(value)) or abs(float(value)-cap) > (1.01 if cap in (125,175) else .5):
        raise RuntimeError(f"Expected {cap} W, measured {value} W. No settings changed.")


def guard(cap):
    rows = v4.gpu_query(("index","name","driver_version","power.limit","memory.total","temperature.gpu"))
    if len(rows)!=1 or "RTX 3060 Ti" not in rows[0][1] or rows[0][2]!=v14.DRIVER:
        raise RuntimeError("Expected one reference RTX 3060 Ti and the validated driver")
    index,name,driver,limit,memory,temp = rows[0]
    require_cap(limit,cap)
    if not math.isfinite(float(temp)) or float(temp)>=80:
        raise RuntimeError("Invalid GPU temperature or 80 C threshold reached")
    return dict(index=index,name=name,driver=driver,power_limit_w=float(limit),
                vram_mib=float(memory),temperature=float(temp))


def preflight(a,cap):
    if os.name!="nt": raise RuntimeError("Windows workstation required")
    for port in (8080,8081,8082):
        with socket.socket() as s:
            s.settimeout(.5)
            if s.connect_ex(("127.0.0.1",port))==0:
                raise RuntimeError(f"Port {port} is occupied")
    gpu=guard(cap)
    candidate,summary=v14.validate_candidate(ROOT,SESSION,"gate34")
    if summary["runtime_artifacts"]["ggml-cuda.dll"]!=DLL:
        raise ValueError("Actual Gate34 binary differs from published experiment")
    install=Path(a.install_root).resolve()
    model=install/"Models"/"Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
    projector=install/"Models"/"Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf"
    models={p.name:build.fingerprint(p) for p in (model,projector)}
    if models!=v12.REFERENCE_MODELS: raise ValueError("Model artifacts differ")
    v14.v9.check_dll(install/"Runtime"/"ggml-cuda.dll")
    toolkit, version=b.cuda_toolkit()
    env,removed=b.runtime_env(candidate,toolkit,os.environ)
    pwsh=shutil.which("pwsh")
    if not pwsh: raise RuntimeError("PowerShell 7 required")
    return dict(gpu=gpu,candidate=candidate,inventory=summary["runtime_artifacts"],model=model,
                projector=projector,models=models,install=install,toolkit=toolkit,env=env,pwsh=pwsh,
                nvcc=version,removed=removed)


@contextlib.contextmanager
def server(ctx,cap,private,tag,p):
    path=ctx["candidate"]
    f=p["flags"]
    args=[str(path/"llama-server.exe"),"--host","127.0.0.1","--port",str(v4.PORT),
          "--model",str(ctx["model"]),"--alias","Bonsai-V11","--jinja","--mmproj",str(ctx["projector"])]
    args += [x for kv in f.items() for x in kv]
    v4.require_free_port()
    guard(cap)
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
            if not slots or any(int(n)!=16384 for n in slots):
                raise RuntimeError("Could not verify actual server slot context; inspect private log")
            try:
                actual=v37.verify_ubatch(ready,"default")
            except RuntimeError as exc:
                raise RuntimeError(f"{cap} W: {exc}. Inspect {logpath}") from exc
            if actual != 512:
                raise RuntimeError("Expected n_ubatch=512")
            yield proc,dict(modules,actual_ubatch=actual)
        finally:
            v6.terminate_owned(proc)


def integrate_energy(samples,start,end,cap):
    """Trapezoid integration only when samples bracket the measured request."""
    data=[]
    for t,c in samples:
        try: power=float(c[1]);limit=float(c[2])
        except (ValueError,IndexError): continue
        if not math.isfinite(power) or not math.isfinite(limit): continue
        data.append((t,power,limit))
    if len(data)!=len(samples):
        raise RuntimeError("Invalid power telemetry")
    for _,_,limit in data:
        if abs(limit-cap)>.5: raise RuntimeError("Power cap changed")
    inside=[x for x in data if start<=x[0]<=end]
    before=[x for x in data if x[0]<=start]
    after=[x for x in data if x[0]>=end]
    span=end-start
    coverage=(inside[-1][0]-inside[0][0])/span if len(inside)>1 and span>0 else 0
    if not before or not after or len(inside)<2 or coverage<0.8:
        return None,coverage
    points=[before[-1],*[x for x in inside if start<x[0]<end],after[0]]
    if any(b[0]-a[0]>1.5 for a,b in zip(points,points[1:])): return None,coverage
    value=0.0
    for a,b in zip(points,points[1:]):
        lo=max(start,a[0]);hi=min(end,b[0])
        if hi<=lo:continue
        interp=lambda t:a[1]+(b[1]-a[1])*(t-a[0])/(b[0]-a[0])
        value+=(interp(lo)+interp(hi))/2*(hi-lo)
    return value,coverage

def stream_request(body, check_samples):
    # Only local native /completion. Count server-reported tokens, not SSE events.
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}),v4.NoRedirect())
    req = urllib.request.Request(f"http://127.0.0.1:{v4.PORT}/completion",
        data=json.dumps(dict(body,stream=True)).encode(),headers={"Content-Type":"application/json"})
    with opener.open(req,timeout=600) as response:
        return parse_stream(response,body["n_predict"],check_samples)


def parse_stream(lines, total, check_samples):
    parts, segments = [], []
    previous = None
    threshold = 2048
    start = time.monotonic()
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        event = json.loads(line[5:])
        check_samples()
        if "error" in event:
            raise RuntimeError("Local generation failed. Inspect private server log.")
        now = time.monotonic()
        n = event["tokens_predicted"]
        parts.append(event.get("content",""))
        if previous is None and n>0:
            previous = (n,now)
        if n>=threshold and previous and n>previous[0] and now>previous[1]:
            segments.append(dict(start_token=previous[0],end_token=n,
                                 tps=(n-previous[0])/(now-previous[1])))
            previous = (n,now)
            threshold += 2048
        if event.get("stop"):
            if n!=total or len(segments)!=total//2048:
                raise ValueError("Incomplete streaming token intervals")
            event["content"]="".join(parts)
            return event,segments
        if now-start>1200:
            raise TimeoutError("Generation exceeded 20 minutes")
    raise ValueError("Missing final streaming timings")


def measured(entry, workload, settings, fixture, out, private, cap):
    ref, image, prompt = fixture
    extended = workload=="extended"
    tokens = settings["extended_tokens"] if extended else settings["text_tokens"]
    segments = []
    tag = f"{entry['sequence']:02d}-{entry['runtime']}-{workload}"
    if workload == "vision":
        body = b.vision.request_body("Bonsai-V11", image, prompt, settings["vision_max_tokens"])
        endpoint = "v1/chat/completions"
    else:
        body = dict(prompt=v4.PROMPTS[settings["extended_prompt"] if extended else workload], n_predict=tokens,
                    ignore_eos=True, stream=False, **settings["sampling"])
        endpoint = "completion"
    before_temp = guard(cap)["temperature"]
    with v4.Sampler() as sampler:
        time.sleep(.65)
        start = time.monotonic()
        if extended:
            def check_samples():
                if sampler.rows:
                    cells = sampler.rows[-1][1]
                    if float(cells[7])>=80 or abs(float(cells[2])-cap)>.5:
                        raise RuntimeError("Temperature threshold or power limit changed during stream")
            response,segments = stream_request(body,check_samples)
        else:
            response = v4.request(endpoint, body, timeout=600)
        end = time.monotonic()
        time.sleep(.65)
    row = b.metrics(response, workload, tokens, ref["expected"])
    v4.write_json(private/(tag+"-response.json"), response)
    with (out/(tag+"-gpu.csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["relative_seconds", *v4.GPU_FIELDS])
        writer.writerows([[round(t-start, 6), *cells] for t, cells in sampler.rows])
    energy, coverage = integrate_energy(sampler.rows, start, end, cap)
    # Validate every collected power-cap sample, even if energy coverage is incomplete.
    if not sampler.rows or any(not all(math.isfinite(float(c[i])) for i in (2,3,7)) or abs(float(c[2])-cap)>.5 for _,c in sampler.rows):
        raise RuntimeError("GPU cap sample missing or outside the expected power limit")
    after_temp = guard(cap)["temperature"]
    row.update(Profile=entry["runtime"], Run=entry["round"], Workload=workload, Sequence=entry["sequence"],
               Seconds=round(end-start, 3), EnergyJ=round(energy,3) if energy and energy>0 else None,
               TokensPerJ=round(row["Tokens"]/energy,5) if energy and energy>0 else None,
               Coverage=round(coverage,3), GpuSamples=len(sampler.rows), Error="",
               BeforeTempC=before_temp, AfterTempC=after_temp, GPUCapVerified=True,
               PeakVRAMMiB=max(float(c[3]) for _,c in sampler.rows),
               PeakTemperatureC=max(float(c[7]) for _,c in sampler.rows))
    if max(before_temp, after_temp, row["PeakTemperatureC"]) >= 80:
        raise RuntimeError("Temperature reached 80 C; stopping experiment without changing hardware settings")
    return row,segments



def run_phase(a, name, out, private, p):
    cap = PHASES[name]
    ctx = preflight(a, cap)
    cap = round(ctx["gpu"]["power_limit_w"])
    print(f"{name}: measured cap {ctx['gpu']['power_limit_w']} W",flush=True)
    v4.GPU_FIELDS = v15.BASE_FIELDS + v15.probe_reasons()
    fixture = b.vision.load_fixture()
    data = dict(phase=name, gpu=ctx["gpu"], models=ctx["models"], runtime=ctx["inventory"],
                fields=list(v4.GPU_FIELDS), modules=[], rows=[], warmups=[], telemetry=[])
    sequence = list(PHASES).index(name)*20
    for rnd, tasks in enumerate(p["schedule"],1):
        with server(ctx,cap,private,f"{name}-{rnd}",p) as (_,checked):
            data["modules"].append(checked)
            for i,task in enumerate(["long", *tasks]):
                sequence += 1
                entry = dict(sequence=sequence,runtime=name,round=rnd)
                row,segments = measured(entry,task,p,fixture,out,private,cap)
                print(f'{name} {rnd} {task if i else "warmup"} {row["Generation"]:.2f} t/s',flush=True)
                if not i:
                    data["warmups"].append(row)
                    continue
                data["rows"].append(row)
                path = out/f"{sequence:02d}-{name}-{task}-gpu.csv"
                data["telemetry"].append(dict(sequence=sequence,segments=segments,**v15.sample_stats(path,row["Seconds"])))
    if b.inventory(ctx["candidate"]) != ctx["inventory"] or any(
        build.fingerprint(x)!=ctx["models"][x.name] for x in (ctx["model"],ctx["projector"])):
        raise RuntimeError("Runtime or model changed during measurement")
    guard(cap)
    return data


def summarize(data):
    groups, comparisons = [], []
    if [d["phase"] for d in data] != list(PHASES):
        raise ValueError("Expected 100 to 220 sequence")
    for d in data:
        name = d["phase"]
        require_cap(d["gpu"]["power_limit_w"],PHASES[name])
        if any(d[k]!=data[0][k] for k in ("models","runtime")):
            raise ValueError("Artifacts differ across phases")
        rows = d["rows"]
        stats = {t["sequence"]:t for t in d["telemetry"]}
        if (len(rows)!=16 or len(stats)!=16 or set(stats)!={r["Sequence"] for r in rows} or
            len(d["warmups"])!=4 or len(d["modules"])!=4 or
            any(r["Profile"]!=name or not r["GPUCapVerified"] for r in rows)):
            raise ValueError("Incomplete phase")
        for task in TASKS:
            cell = [r for r in rows if r["Workload"]==task]
            if len(cell)!=4 or {r["Run"] for r in cell}!={1,2,3,4}:
                raise ValueError("Missing workload or run")
            telemetry = [stats[r["Sequence"]] for r in cell]
            def avg(key):
                vals = [t[key] for t in telemetry]
                return statistics.mean(vals) if None not in vals else None
            reasons = {}
            for reason in v15.REASONS:
                vals = [next((v for k,v in t["active_reason_sample_fraction"].items()
                              if k.endswith("."+reason)),None) for t in telemetry]
                reasons[reason] = statistics.mean(vals) if None not in vals else None
            energy = [r["EnergyJ"] for r in cell]
            groups.append(dict(phase=name,task=task,tps=statistics.mean(r["Generation"] for r in cell),
                seconds=statistics.median(r["Seconds"] for r in cell),
                prompt_tps=statistics.mean(r["PromptTPS"] for r in cell),
                tokens_j=sum(r["Tokens"] for r in cell)/sum(energy) if all(energy) else None,
                watts=sum(energy)/sum(r["Seconds"] for r in cell) if all(energy) else None,
                peak_c=max(r["PeakTemperatureC"] for r in cell),peak_mib=max(r["PeakVRAMMiB"] for r in cell),
                gpu_mhz=avg("mean_clock_mhz"),memory_mhz=avg("mean_memory_clock_mhz"),
                gpu_pct=avg("mean_gpu_utilization"),memory_pct=avg("mean_memory_utilization"),
                reasons=reasons,slow=sum(r["Generation"]<40 for r in cell)))
    for task in TASKS:
        cells = [g for g in groups if g["task"]==task]
        base = cells[0]
        for d,g in zip(data,cells):
            rows = [r for phase in (data[0],d) for r in phase["rows"] if r["Workload"]==task]
            exact = len({(r["OutputSHA256"],r["PromptTokens"],r["ProcessedPromptTokens"],r["Tokens"]) for r in rows})==1
            valid = exact and all(r["Status"]=="OK" and r["ProcessedPromptTokens"]==r["PromptTokens"]
                        and (task!="vision" or r["CorrectFields"]==17) for r in rows)
            def change(key):
                return 100*(g[key]/base[key]-1) if g[key] and base[key] else None
            g["cap_w"]=d["gpu"]["power_limit_w"]
            if task=="extended":
                g["segment_tps"]=[statistics.median(t["segments"][i]["tps"] for t in d["telemetry"]
                                    if t.get("segments")) for i in range(4)]
            comparisons.append(dict(phase=g["phase"],task=task,outputs_match=exact,
                decode_pct=change("tps"),seconds_pct=change("seconds"),efficiency_pct=change("tokens_j"),
                status="CHECK_OUTPUT" if not valid else "MISSING_ENERGY" if change("tokens_j") is None else "COMPARABLE"))
    picks = {}
    for task in TASKS:
        eligible = [c["phase"] for c in comparisons if c["task"]==task and c["status"]=="COMPARABLE"]
        cells = [g for g in groups if g["phase"] in eligible and g["task"]==task]
        if len(cells)>=2:
            fastest = max(cells,key=lambda g:g["tps"])
            picks[task]=dict(fastest=fastest["phase"],efficient=max(cells,key=lambda g:g["tokens_j"])["phase"],
                lowest_within_5pct=next(g["phase"] for g in cells if g["tps"]>=.95*fastest["tps"]))
    return dict(groups=groups, comparisons=comparisons, picks=picks)


def render(s):
    lines = ["# V39 — Gate34 power sweep", "",
        "Per workload, only matching outputs with measured energy enter the selection.",
        "The lowest limit within 5% of peak speed is a screening heuristic. Ascending order can introduce drift.", "",
        "| Task | Fastest | Best tokens/J | Lowest within 5% |","|---|---|---|---|"]
    for task,pick in s["picks"].items():
        lines.append("| "+" | ".join([task,*pick.values()])+" |")
    lines += ["","Median streamed t/s after first token, using server token counts at interval boundaries.",
              "", "| Phase | Actual cap W | To 2048 | To 4096 | To 6144 | To 8192 |",
              "|---|---:|---:|---:|---:|---:|"]
    for g in s["groups"]:
        if "segment_tps" in g:
            lines.append("| "+" | ".join([g["phase"],str(g["cap_w"]),*[f"{n:.2f}" for n in g["segment_tps"]]])+" |")
    lines += ["","Changes vs 100 W. All slow requests retained.", "",
        "| Phase | Task | Decode % | Seconds % | Tokens/J % | Status |", "|---|---|---:|---:|---:|---|"]
    def fmt(n):
        return "n/a" if n is None else f"{n:.2f}"
    for c in s["comparisons"]:
        lines.append("| "+" | ".join([c["phase"],c["task"],*[fmt(c[k]) for k in
            ("decode_pct","seconds_pct","efficiency_pct")],c["status"]])+" |")
    lines += ["","| Phase | Task | t/s | Prompt t/s | Median s | W | Tokens/J | Peak C | Peak MiB | GPU MHz | Mem MHz | GPU % | Mem % | Power cap % | Slow <40 |",
              "|---|---|"+"---:|"*13]
    for g in s["groups"]:
        values = [g[k] for k in ("tps","prompt_tps","seconds","watts","tokens_j","peak_c","peak_mib",
                                  "gpu_mhz","memory_mhz","gpu_pct","memory_pct")]
        limit = g["reasons"]["sw_power_cap"]
        lines.append("| "+" | ".join([g["phase"],g["task"],*map(fmt,values),
                     fmt(None if limit is None else 100*limit),str(g["slow"])])+" |")
    return "\n".join(lines+["","Clocks, utilization and limit reasons use samples at >=90% GPU utilization.",
        "Memory utilization measures activity, not bandwidth saturation. Power and energy cover whole requests.",
        "Output checks apply to this fixture only. No automatic deployment.",""])


def main(a):
    p = plan()
    if a.plan_only:
        print(json.dumps(p,indent=2))
        return
    if os.name!="nt":
        raise RuntimeError("Windows workstation required")
    root = ROOT/"LocalData"
    for path in (root,root/"Tuning",root/"RuntimePrivate"):
        v12.require_local(path)
    if a.resume_session:
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{2}-[0-9]{2}-[0-9]{2}",a.resume_session):
            raise ValueError("Invalid V39 session")
        out = root/"Tuning"/a.resume_session
        v12.require_local(out)
        if v12.read_json(out/"RunManifest.json") != json.loads(json.dumps(p)):
            raise ValueError("V39 plan mismatch")
        if (out/"Completed.json").exists():
            raise ValueError("Already complete. Use Publish-Experiment.ps1 for publication retries.")
    else:
        out = v4.session(root/"Tuning")
        v4.write_json(out/"RunManifest.json",p)
    private = root/"RuntimePrivate"/out.name
    v12.require_local(private)
    private.mkdir(parents=True,exist_ok=bool(a.resume_session))
    print(f"V39 session {out.name}. Resume with -ResumeSession {out.name}",flush=True)
    data = []
    try:
        for name,cap in PHASES.items():
            path = out/(name+".json")
            if path.exists():
                print(f"Reusing completed {name}")
                phase = v12.read_json(path)
            else:
                while True:
                    input(f"{name}: Set {cap} W manually (125/175 allow +/-1 W), keep other settings unchanged, then press Enter. ")
                    try:
                        print(guard(cap))
                        break
                    except RuntimeError as exc:
                        print(exc, "Retry or Ctrl+C to stop.")
                phase = run_phase(a,name,out,private,p)
                tmp = path.with_suffix(".tmp")
                v4.write_json(tmp,phase)
                tmp.replace(path)
            data.append(phase)
            b.save_rows(out,[r for d in data for r in d["rows"]])
    finally:
        print("Check that your normal 100 W cap is restored. The script never sets it.",flush=True)
    summary = dict(p,**summarize(data))
    report = render(summary)
    v4.write_json(out/"PerformanceSummary.json",summary)
    (out/"PerformanceSummary.md").write_text(report,encoding="utf-8")
    v4.write_json(out/"Completed.json",dict(schema=39,kind=p["kind"],complete=True,rows=96,deploy=False))
    print(report,flush=True)
    v5.publish(out,a.no_publish)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-root",default=str(v4.DEFAULT_ROOT))
    parser.add_argument("--plan-only",action="store_true")
    parser.add_argument("--no-publish",action="store_true")
    parser.add_argument("--resume-session")
    main(parser.parse_args())
