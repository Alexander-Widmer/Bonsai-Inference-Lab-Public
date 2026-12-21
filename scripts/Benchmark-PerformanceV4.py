"""Bounded, sequential PTQ1_0 performance experiment at the existing GPU cap."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import socket
import subprocess
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = Path("C:/LocalAI/Bonsai27B")
PORT = 8081
BASE = {"--ctx-size": "16384", "--spec-draft-n-max": "1", "--spec-draft-window": "2048"}
VARIANTS = {
    "baseline": {},
    "ctx8192": {"--ctx-size": "8192"},
    "ctx12288": {"--ctx-size": "12288"},
    "window512": {"--spec-draft-window": "512"},
    "window1024": {"--spec-draft-window": "1024"},
    "draft2": {"--spec-draft-n-max": "2"},
    "ubatch128": {"--ubatch-size": "128"},
    "batch1024": {"--batch-size": "1024"},
    "baseline-end": {},
}
COMMON = {"--n-gpu-layers":"99", "--parallel":"1", "--flash-attn":"on",
          "--cache-type-k":"q8_0", "--cache-type-v":"q8_0",
          "--spec-type":"draft-mtp", "--spec-draft-type-k":"q4_0", "--spec-draft-type-v":"q4_0"}
GPU_FIELDS = ("timestamp","power.draw","power.limit","memory.used","memory.total",
              "utilization.gpu","utilization.memory","temperature.gpu","clocks.gr","clocks.mem")
PROMPTS = {
    "short": "Write a detailed technical tutorial about implementing reliable bounded caches in C#. Include examples and performance considerations.\n",
    "long": "\n".join(f"Record {i:04d}: a cache stores keys, values, timestamps and recency; consider concurrency, validation, capacity and eviction." for i in range(96)) +
            "\nExplain these records in a detailed C# engineering tutorial.\n",
}

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def plan(profiles=None, runs=2, tokens=512, mode="text"):
    names = list(VARIANTS) if not profiles else profiles.split(",")
    if len(names)!=len(set(names)) or not set(names)<=set(VARIANTS):
        raise ValueError("Unknown or duplicate profile")
    if "baseline" not in names: names.insert(0,"baseline")
    if names[0]!="baseline": raise ValueError("Baseline must be first")
    if "baseline-end" in names and names[-1]!="baseline-end": raise ValueError("Closing baseline must be last")
    if "baseline-end" not in names: names.append("baseline-end")
    return {"schema":4,"mode":mode,"runs":runs,"tokens":tokens,"power_limit_w":100,
            "workloads":list(PROMPTS),"prompt_sha256":{k:hashlib.sha256(v.encode()).hexdigest() for k,v in PROMPTS.items()},
            "profiles":[{"name":n,"flags":{**COMMON,**BASE,**VARIANTS[n]}} for n in names],
            "requests":len(names)*len(PROMPTS)*runs}

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def call(args,timeout=20):
    result=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                          encoding="utf-8",errors="replace",timeout=timeout,check=False)
    if result.returncode: raise RuntimeError(f"Command failed: {Path(args[0]).name} ({result.returncode})")
    return result.stdout

def gpu_query(fields):
    return list(csv.reader(call(["nvidia-smi", "--query-gpu="+",".join(fields),
                                "--format=csv,noheader,nounits"]).splitlines(),skipinitialspace=True))

def gpu_guard():
    rows=gpu_query(("index","name","driver_version","power.limit","memory.total"))
    if len(rows)!=1 or "RTX 3060 Ti" not in rows[0][1]:
        raise RuntimeError("Expected exactly one RTX 3060 Ti (reference workstation)")
    if abs(float(rows[0][3])-100)>0.5:
        raise RuntimeError("Set the existing 100 W GPU cap manually before running; no settings changed")
    return dict(index=rows[0][0],name=rows[0][1],driver=rows[0][2],power_limit_w=float(rows[0][3]),vram_mib=float(rows[0][4]))

def audit(exe,model,vision,private):
    version=call([str(exe),"--version"])
    helptext=call([str(exe),"--help"])
    (private/"runtime-help.txt").write_text(helptext,encoding="utf-8")
    artifacts={}
    for path in [exe,exe.parent/"ggml-cuda.dll",exe.parent/"llama-server-impl.dll",model]+([vision] if vision else []):
        if path.is_file(): artifacts[path.name]={"bytes":path.stat().st_size,"sha256":sha(path)}
    return dict(version=version.strip(),artifacts=artifacts,gpu=gpu_guard(),
                tools={flag:flag in helptext for flag in ("--spec-draft-window","--spec-draft-n-max","--batch-size","--ubatch-size","--image-min-tokens")}),helptext

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None

def request(endpoint,body=None,timeout=180):
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    req=urllib.request.Request(f"http://127.0.0.1:{PORT}/{endpoint}",
              data=json.dumps(body).encode() if body is not None else None,
              headers={"Content-Type":"application/json"})
    with opener.open(req,timeout=timeout) as response:
        data=response.read(2*1024*1024+1)
    if len(data)>2*1024*1024: raise ValueError("Response too large")
    return json.loads(data)

class Sampler:
    def __init__(self):
        self.rows=[];self.ready=threading.Event()
        self.proc=None;self.thread=None
    def __enter__(self):
        self.proc=subprocess.Popen(["nvidia-smi","--query-gpu="+",".join(GPU_FIELDS),
                    "--format=csv,noheader,nounits","-lms","500"],stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,text=True,encoding="utf-8",errors="replace",
                    creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        def read():
            for line in self.proc.stdout:
                if not line.endswith("\n"): continue
                cells=next(csv.reader([line],skipinitialspace=True))
                if len(cells)==len(GPU_FIELDS):
                    self.rows.append((time.monotonic(),cells));self.ready.set()
        self.thread=threading.Thread(target=read,daemon=True);self.thread.start()
        if not self.ready.wait(6):
            self.__exit__(None,None,None)
            raise RuntimeError("GPU telemetry unavailable; no unmeasured run")
        return self
    def __exit__(self,*_):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait(timeout=5)
        if self.thread:self.thread.join(timeout=5)
        if self.proc:self.proc.stdout.close()

def energy(samples,start,end):
    """Trapezoid integration only when samples bracket the measured request."""
    data=[]
    for t,c in samples:
        try: power=float(c[1]);limit=float(c[2])
        except (ValueError,IndexError): continue
        if not math.isfinite(power) or not math.isfinite(limit): continue
        data.append((t,power,limit))
    if any(abs(l-100)>0.5 for _,_,l in data):
        raise RuntimeError("GPU cap changed during measurement")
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

def measure(profile,workload,run,tokens,out):
    body=dict(prompt=PROMPTS[workload],n_predict=tokens,temperature=0,seed=42,
              top_k=20,top_p=.95,min_p=0,ignore_eos=True,cache_prompt=False,stream=False)
    with Sampler() as sampler:
        # Windows monotonic timestamps can coincide; collect a pre-request sample
        # with a margin before starting the measured interval.
        time.sleep(0.65)
        start=time.monotonic()
        response=request("completion",body)
        end=time.monotonic()
        time.sleep(0.65)
    path=out/f"{profile}-{workload}-{run}-gpu.csv"
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["relative_seconds",*GPU_FIELDS])
        w.writerows([[round(t-start,6),*cells] for t,cells in sampler.rows])
    joules,coverage=energy(sampler.rows,start,end)
    timings=response["timings"]
    n=timings["predicted_n"];p=timings["prompt_n"]
    content=response.get("content")
    if not isinstance(content,str):raise ValueError("Missing completion text")
    speed=float(timings["predicted_per_second"])
    if not math.isfinite(speed) or speed<=0:raise ValueError("Invalid generation rate")
    draft=timings.get("draft_n");accepted=timings.get("draft_n_accepted")
    return dict(Profile=profile,Workload=workload,Run=run,Status="OK" if n==tokens else "INCOMPLETE",
                Tokens=n,PromptTokens=p,Seconds=round(end-start,3),Generation=speed,
                PromptTPS=timings.get("prompt_per_second"),DraftTokens=draft,AcceptedDraftTokens=accepted,
                OutputSHA256=hashlib.sha256(content.encode()).hexdigest(),
                EnergyJ=round(joules,3) if joules and joules>0 else None,
                TokensPerJ=round(n/joules,5) if joules and joules>0 else None,
                Coverage=round(coverage,3),GpuSamples=len(sampler.rows),Error="")

FIELDS="Profile Workload Run Status Tokens PromptTokens Seconds Generation PromptTPS DraftTokens AcceptedDraftTokens OutputSHA256 EnergyJ TokensPerJ Coverage GpuSamples Error".split()

def save_rows(out,rows):
    tmp=out/"Results.tmp"
    with tmp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
    tmp.replace(out/"Results.csv")

def summarize(rows,settings):
    base={(r["Workload"],r["Run"]):r for r in rows if r["Profile"]=="baseline" and r["Status"]=="OK"}
    groups=[]
    for cfg in settings["profiles"]:
        name=cfg["name"]
        for workload in settings["workloads"]:
            items=[r for r in rows if r["Profile"]==name and r["Workload"]==workload and r["Status"]=="OK"]
            exact=sum(r["OutputSHA256"]==base.get((workload,r["Run"]),{}).get("OutputSHA256") and
                      r["PromptTokens"]==base.get((workload,r["Run"]),{}).get("PromptTokens") for r in items)
            valid=[r for r in items if r["EnergyJ"] is not None]
            groups.append(dict(profile=name,workload=workload,runs=len(items),expected=settings["runs"],
                output_matches=exact,mean_tps=round(statistics.mean(r["Generation"] for r in items),3) if items else None,
                mean_prompt_tps=round(statistics.mean(r["PromptTPS"] for r in items),3) if items and all(r["PromptTPS"] is not None for r in items) else None,
                mean_tokens_per_j=round(sum(r["Tokens"] for r in valid)/sum(r["EnergyJ"] for r in valid),5) if len(valid)==settings["runs"] else None,
                energy_runs=len(valid),
                min_tps=min((r["Generation"] for r in items),default=None),
                max_tps=max((r["Generation"] for r in items),default=None),
                stdev_tps=statistics.stdev(r["Generation"] for r in items) if len(items)>1 else None,
                draft_acceptance_pct=round(100*sum(r["AcceptedDraftTokens"] for r in items)/sum(r["DraftTokens"] for r in items),2)
                    if items and all(r.get("AcceptedDraftTokens") is not None and r.get("DraftTokens") is not None for r in items)
                    and sum(r["DraftTokens"] for r in items)>0 else None))
    for group in groups:
        baseline=next(g for g in groups if g["profile"]=="baseline" and g["workload"]==group["workload"])
        group["delta_pct"]=round(100*(group["mean_tps"]/baseline["mean_tps"]-1),2) if group["mean_tps"] and baseline["mean_tps"] else None
        group["all_runs_ok"]=group["runs"]==group["expected"]
    return groups

def summary_markdown(groups):
    lines=["# Performance V4 — fixed-length native completion","",
           "| Workload | Profile | OK | Mean t/s | Prompt t/s | Tokens/J | Baseline delta % | Output matches |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    def fmt(v):return "—" if v is None else f"{v:.2f}"
    for g in groups:
        lines.append(f"| {g['workload']} | {g['profile']} | {g['runs']}/{g['expected']} | {fmt(g['mean_tps'])} | {fmt(g['mean_prompt_tps'])} | {fmt(g['mean_tokens_per_j'])} | {fmt(g['delta_pct'])} | {g['output_matches']}/{g['expected']} |")
    lines+=["","Compare within each workload only. Compare closing baseline against opening baseline for drift.",
            "Exact text matches are not a quality test. GPU energy includes prompt processing, generation and request overhead, not whole-system energy.",
            "No winner is automatically deployed."]
    return "\n".join(lines)+"\n"

def require_free_port():
    for port in (8080,PORT):
        with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            if sock.connect_ex(("127.0.0.1",port))==0:
                raise RuntimeError(f"Port {port} occupied; stop existing inference")

def session(root):
    root.mkdir(parents=True,exist_ok=True)
    path=root/datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path.mkdir(exist_ok=False)
    return path

def main(a):
    settings=plan(a.profiles,a.runs,a.tokens,a.mode)
    if a.plan_only: print(json.dumps(settings,indent=2));return
    if not a.audit_only:require_free_port()
    root=Path(a.install_root)
    exe=root/"Runtime"/"llama-server.exe"
    model=root/"Models"/"Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
    vision=root/"Models"/"Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf" if a.mode=="vision" else None
    for path in [exe,model]+([vision] if vision else []):
        if not path.is_file():raise FileNotFoundError(path)
    out=session(ROOT/"LocalData"/("Diagnostics" if a.audit_only else "Tuning"))
    private=ROOT/"LocalData"/"PerformancePrivate"/out.name;private.mkdir(parents=True,exist_ok=False)
    inventory,helptext=audit(exe,model,vision,private)
    write_json(out/"RuntimeAudit.json",inventory)
    settings["environment_policy"]="LLAMA_ARG_* and LLAMA_MTP_CHAIN stripped for isolated runs"
    settings["cuda_environment_keys"]=sorted(k for k in os.environ if k.startswith("GGML_CUDA_") or k=="CUDA_VISIBLE_DEVICES")
    write_json(out/"RunManifest.json",settings)
    print(f"Session: {out}",flush=True)
    if a.audit_only:print(json.dumps(inventory,indent=2));return
    for cfg in settings["profiles"]:
        for flag in cfg["flags"]:
            if flag not in helptext:raise RuntimeError(f"Installed runtime does not advertise {flag}")
    rows=[]
    env={k:v for k,v in os.environ.items() if not k.upper().startswith("LLAMA_ARG_") and k.upper()!="LLAMA_MTP_CHAIN"}
    # Ensure a clean dedicated server per profile, no writes to production config.
    for cfg in settings["profiles"]:
        gpu_guard()
        require_free_port()
        name=cfg["name"];print(f"\n{name}",flush=True)
        args=[str(exe),"--host","127.0.0.1","--port",str(PORT),"--model",str(model),"--jinja"]
        if vision:args+=["--mmproj",str(vision)]
        args += [x for kv in cfg["flags"].items() for x in kv]
        with (private/f"{name}-server.log").open("wb") as logs:
            proc=subprocess.Popen(args,env=env,stdout=logs,stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            try:
                deadline=time.monotonic()+180
                while time.monotonic()<deadline:
                    if proc.poll() is not None:raise RuntimeError(f"{name}: server exited; see private log")
                    try:
                        if request("health",timeout=2).get("status")=="ok":break
                    except (OSError,ValueError):pass
                    time.sleep(1)
                else:raise RuntimeError("Health timeout")
                request("completion",dict(prompt="Warm-up: explain a cache.",n_predict=32,temperature=0,ignore_eos=True,cache_prompt=False,stream=False))
                for workload in settings["workloads"]:
                    for run in range(1,a.runs+1):
                        row=measure(name,workload,run,a.tokens,out)
                        rows.append(row);save_rows(out,rows)
                        print(f"{workload} #{run}: {row['Generation']:.2f} t/s | {row['TokensPerJ']} tokens/J | {row['Status']}",flush=True)
                        gpu_guard()
                        time.sleep(2)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=10)
    groups=summarize(rows,settings)
    write_json(out/"PerformanceSummary.json",groups)
    (out/"PerformanceSummary.md").write_text(summary_markdown(groups),encoding="utf-8")
    write_json(out/"Completed.json",{"complete":True,"rows":len(rows)})
    print(f"Completed: {out}",flush=True)
    if not a.no_publish:
        subprocess.run(["pwsh","-NoProfile","-ExecutionPolicy","Bypass","-File",
                        str(ROOT/"scripts"/"Publish-Experiment.ps1"),"-SessionPath",str(out)],check=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--install-root",default=str(DEFAULT_ROOT));p.add_argument("--profiles")
    p.add_argument("--runs",type=int,default=2);p.add_argument("--tokens",type=int,default=512)
    p.add_argument("--mode",choices=("text","vision"),default="text")
    p.add_argument("--plan-only",action="store_true");p.add_argument("--audit-only",action="store_true");p.add_argument("--no-publish",action="store_true")
    a=p.parse_args()
    if not (1<=a.runs<=5 and 256<=a.tokens<=2048):p.error("Out of range")
    main(a)
