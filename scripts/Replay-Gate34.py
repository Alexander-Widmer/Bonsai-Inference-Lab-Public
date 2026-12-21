"""Standalone Windows replay of the V42/V43 timed requests. Python 3.10+."""
import argparse
import itertools
import shutil
import tempfile
import zipfile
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


HERE = Path(__file__).resolve().parents[1]/"research"
V42 = json.loads((HERE/"V42"/"configuration.json").read_text())
V43 = json.loads((HERE/"V43"/"configuration.json").read_text())
PORT = 8081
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

def gpu_guard(cap=100):
    if cap not in (100,150,200): raise ValueError("Unsupported cap")
    rows=gpu_query(("index","name","driver_version","power.limit","memory.total"))
    if len(rows)!=1 or "RTX 3060 Ti" not in rows[0][1]:
        raise RuntimeError("Expected exactly one RTX 3060 Ti (reference workstation)")
    if not math.isfinite(float(rows[0][3])) or abs(float(rows[0][3])-cap)>0.5:
        raise RuntimeError(f"Set the existing {cap} W GPU cap manually before running; no settings changed")
    return dict(index=rows[0][0],name=rows[0][1],driver=rows[0][2],power_limit_w=float(rows[0][3]),vram_mib=float(rows[0][4]))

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
    def __init__(self, fields=GPU_FIELDS):
        self.fields=fields
        self.rows=[];self.ready=threading.Event()
        self.proc=None;self.thread=None
    def __enter__(self):
        self.proc=subprocess.Popen(["nvidia-smi","--query-gpu="+",".join(self.fields),
                    "--format=csv,noheader,nounits","-lms","500"],stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,text=True,encoding="utf-8",errors="replace",
                    creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        def read():
            for line in self.proc.stdout:
                if not line.endswith("\n"): continue
                cells=next(csv.reader([line],skipinitialspace=True))
                if len(cells)==len(self.fields):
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

def energy(samples,start,end,cap=100):
    """Trapezoid integration only when samples bracket the measured request."""
    data=[]
    for t,c in samples:
        try: power=float(c[1]);limit=float(c[2])
        except (ValueError,IndexError): continue
        if not math.isfinite(power) or not math.isfinite(limit): continue
        data.append((t,power,limit))
    if any(abs(l-cap)>0.5 for _,_,l in data):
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

def wait_ready(proc):
    deadline = time.monotonic()+180
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("Server exited; inspect private log")
        try:
            if request("health", timeout=2).get("status") == "ok":
                return
        except (OSError, ValueError):
            pass
        time.sleep(1)

    raise RuntimeError("Server health timeout")

def terminate_owned(proc):
    if proc.poll() is None:
        if __import__("os").name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)

def temperature(expected_w=100):
    rows = gpu_query(("temperature.gpu", "power.limit"))
    if len(rows) != 1:
        raise RuntimeError("Expected one GPU temperature sample")
    temp, cap = map(float, rows[0])
    if not math.isfinite(temp) or not math.isfinite(cap) or abs(cap-expected_w) > .5:
        raise RuntimeError("GPU cap or temperature sample invalid")
    if temp >= 80:
        raise RuntimeError("Temperature reached 80 C; stopping experiment without changing hardware settings")
    return temp


def check_stock_length(response, expected):
    timings = response.get("timings") or {}
    actual = timings.get("predicted_n")
    prompt = timings.get("prompt_n")
    truncated = response.get("truncated", False)
    if actual != expected or truncated:
        raise ValueError(f"V43 incomplete: prompt={prompt}, generated={actual}/{expected}, "
                         f"truncated={truncated}, stop={response.get('stop_type')}. "
                         "Inspect private response and server log. No partial result counted.")
    if not isinstance(response.get("content"), str) or not response["content"].strip():
        raise ValueError("V43 empty completion. Inspect private response.")

def command(directory, model, name, flags):
    args = [str(directory/"llama-server.exe"), "--host","127.0.0.1","--port",str(gpu.PORT),"--model",str(model)]
    if name != "A":
        args += ["--alias","Bonsai-V11","--jinja"] + [x for pair in flags.items() for x in pair]
    return args

def verified(path, meta):
    if path.stat().st_size != meta["bytes"] or sha(path) != meta["sha256"]:
        raise ValueError(f"Unexpected build or model: {path.name}")


def verify_runtime(folder, inventory):
    for name, meta in inventory.items():
        verified(folder/name, meta)
    allowed = {name.lower() for name in inventory}
    for f in folder.iterdir():
        if f.suffix.lower() in (".dll", ".exe") and f.name.lower() not in allowed:
            raise ValueError(f"Unexpected binary: {f.name}")


def orders(version):
    return ["AB", "BA"]*5 if version==42 else list(map("".join,itertools.permutations("ABC")))


def validate(response, count, tuned):
    check_stock_length(response,count)
    t=response["timings"]
    if tuned and not (t.get("draft_n",0)>0 and 0<=t.get("draft_n_accepted",-1)<=t["draft_n"]):
        raise ValueError("Missing MTP counters")
    for key in ("predicted_per_second","prompt_per_second","prompt_ms","predicted_ms"):
        if not math.isfinite(t[key]) or t[key]<=0:
            raise ValueError("Invalid timing "+key)
    return t


def trial(folder,model,profile,version,cap,target,tag):
    tuned = version==42 or profile!="A"
    args=command(folder,model,"B" if tuned else "A",V43["flags"])
    env={k:v for k,v in os.environ.items() if not k.upper().startswith(("LLAMA_","GGML_","CUDA_","PTQ1_0_","CUBLAS_"))}
    system=Path(os.environ["SystemRoot"])
    paths=[folder]
    if version==42 or profile=="C":
        cuda=Path(os.environ["CUDA_PATH"])
        paths.extend([cuda/"bin",cuda/"bin"/"x64"])
    env["PATH"]=os.pathsep.join(map(str,paths+[system/"System32",system]))
    require_free_port()
    gpu_guard(cap)
    temperature(cap)
    with (target/(tag+".log")).open("wb") as log:
        proc=subprocess.Popen(args,cwd=folder,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        try:
            wait_ready(proc)
            def complete(key,n):
                return request("completion",dict(prompt=PROMPTS[key],n_predict=n,ignore_eos=True,
                                                  stream=False,**V43["sampling"]),timeout=600)
            validate(complete("short",128),128,tuned)
            temperature(cap)
            count=2048 if version==42 else 1024
            with Sampler() as sampler:
                time.sleep(.65)
                start=time.monotonic()
                response=complete("long",count)
                end=time.monotonic()
                time.sleep(.65)
            temperature(cap)
            gpu_guard(cap)
            if any(float(c[7])>=80 for _,c in sampler.rows):
                raise RuntimeError("GPU temperature threshold reached")
            t=validate(response,count,tuned)
            if t["prompt_n"]!=2797:
                raise ValueError("Unexpected prompt token count")
            joules,coverage=energy(sampler.rows,start,end,cap)
            with (target/(tag+"-gpu.csv")).open("w",newline="") as f:
                writer=csv.writer(f)
                writer.writerow(["relative_seconds",*GPU_FIELDS[1:]])
                writer.writerows([[ts-start,*c[1:]] for ts,c in sampler.rows])
            return dict(Tokens=count,PromptTokens=t["prompt_n"],Generation=t["predicted_per_second"],
                        Seconds=end-start,PromptTPS=t["prompt_per_second"],EnergyJ=joules,
                        TokensPerJ=count/joules if joules else None,Coverage=coverage,
                        OutputSHA256=hashlib.sha256(response["content"].encode()).hexdigest())
        finally:
            terminate_owned(proc)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("version",type=int,choices=[42,43])
    parser.add_argument("--watts",type=int,choices=[100,150,200],default=100)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--gate34",type=Path)
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--official",type=Path,help="Directory with both original official ZIP files")
    parser.add_argument("--plan",action="store_true")
    args=parser.parse_args()
    schedule=orders(args.version)
    if hashlib.sha256(PROMPTS["long"].encode()).hexdigest()!=V43["prompt_sha256"]:
        raise ValueError("Changed prompt")
    print(args.version,args.watts,"W",schedule)
    if args.plan:
        return
    if os.name!="nt" or not args.model or not args.gate34:
        parser.error("Windows, --model and --gate34 required")
    model=args.model.resolve()
    gate=args.gate34.resolve()
    verified(model,V43["model"])
    verify_runtime(gate,V43["gate34"])
    target=session(Path.home()/"Gate34-Replays")
    print("Private local results:",target,flush=True)
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        if args.version==42:
            if not args.reference:
                parser.error("--reference required")
            ref=args.reference.resolve()
            verify_runtime(ref,V42["runtime_artifacts"]["reference"])
            folders={"A":ref,"B":gate}
        else:
            if not args.official:
                parser.error("--official required")
            official=Path(tmp)
            for name,meta in V43["official"]["archives"].items():
                archive=args.official/name
                verified(archive,meta)
                with zipfile.ZipFile(archive) as bundle:
                    for member in bundle.infolist():
                        leaf=Path(member.filename).name
                        if leaf.lower()=="llama-server.exe" or leaf.lower().endswith(".dll"):
                            with bundle.open(member) as src,(official/leaf).open("xb") as dst:
                                shutil.copyfileobj(src,dst)
            folders={"A":official,"B":official,"C":gate}
        for i,order in enumerate(schedule,1):
            for n in order:
                tag=f"{len(rows)+1:02d}-{n}"
                print(tag,flush=True)
                metrics=trial(folders[n],model,n,args.version,args.watts,target,tag)
                rows.append(dict(CapW=args.watts,Profile=n,Run=i,Sequence=len(rows)+1,**metrics))
                with (target/"results.csv").open("w",newline="") as f:
                    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                print(f"{metrics['Generation']:.2f} tok/s",flush=True)
                time.sleep(2)
    for pair in (["AB"] if args.version==42 else ["AB","AC","BC"]):
        a,b=([r for r in rows if r["Profile"]==key] for key in pair)
        delta=[100*(y["Generation"]/x["Generation"]-1) for x,y in zip(a,b)]
        equal=sum(x["OutputSHA256"]==y["OutputSHA256"] for x,y in zip(a,b))
        print(pair, "mean change",sum(delta)/len(delta),"%","matching outputs",equal,"/",len(delta))
        if args.version==42 and equal!=len(delta):
            raise ValueError("V42 output mismatch")


if __name__=="__main__":
    main()
