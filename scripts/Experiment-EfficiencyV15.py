"""V15: sustained efficiency diagnosis and isolated browser access to Gate34."""
import argparse
import contextlib
import csv
import http.server
import json
import math
import os
from pathlib import Path
import shutil
import socket
import ssl
import statistics
import subprocess
import threading
import time

# Reuse the validated runtime, model fingerprints, measurement and sync paths.
import importlib.util
spec = importlib.util.spec_from_file_location("v14", Path(__file__).with_name("Experiment-CudaV14.py"))
v14 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v14)
v12, b, v4, build = v14.v12, v14.b, v14.v4, v14.build
v5, v6, ROOT = b.v5, b.v6, v14.ROOT
SESSION = "2026-12-18_12-21-36"
EVIDENCE = "2026-12-18_12-42-26"
DLL = {"bytes": 44006912, "sha256": "a7d3b945f1fcd35ca5be905bba9c9838d2fed833a08535247fa7b4e60350516b"}
URL = "https://127.0.0.1:8082"
PROFILES = {"draft1": (1, "0.00"), "draft2": (2, "0.25")}
REASONS = ("sw_power_cap", "sw_thermal_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown")
BASE_FIELDS = tuple(v4.GPU_FIELDS)
SAMPLING = dict(temperature=0, seed=42, top_k=20, top_p=.95, min_p=0, cache_prompt=False)


def flags(profile):
    n, p = PROFILES[profile]
    return {**v4.COMMON, **v4.BASE, "--spec-draft-n-max": str(n), "--spec-draft-p-min": p}


def plan(preview=False, mode="vision", profile="draft2"):
    if mode not in ("vision", "text") or profile not in PROFILES:
        raise ValueError("Invalid mode/profile")
    schedule = [{"block": i+1, "profile": p, "warmup": ["long"]*3,
                 "measure": ["long", "short", "long", "short", "long", "long"]}
                for i,p in enumerate(("draft2","draft1","draft1","draft2"))]
    return dict(schema=15,kind="gate34-browser-preview" if preview else "cuda-sustained-efficiency-v15",
                build_session=SESSION,evidence_session=EVIDENCE,expected_dll=DLL,
                power_limit_w=100,driver=v14.DRIVER,production_changes=False,deploy=False,
                mode=mode if preview else "text",preview=preview,profile=profile if preview else None,
                flags=flags(profile) if preview else {p:flags(p) for p in PROFILES},
                browser_url=URL if preview else None,sampling=SAMPLING,text_tokens=512,
                schedule=[] if preview else schedule,requests=0 if preview else 24,
                warmup_requests=0 if preview else 12)


def guard():
    gpu=v4.gpu_guard()
    if gpu["driver"]!=v14.DRIVER:
        raise RuntimeError("Expected the validated V14 driver")
    b.temperature()
    return gpu


def preflight(a):
    if os.name!="nt": raise RuntimeError("Windows workstation required")
    for port in (8080,8081,8082):
        with socket.socket() as s:
            s.settimeout(.5)
            if s.connect_ex(("127.0.0.1",port))==0:
                raise RuntimeError(f"Port {port} is occupied")
    gpu=guard()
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
def server(ctx,profile,mode,private,tag,*,p_min=None,cache_variant=None):
    path=ctx["candidate"]
    f=flags(profile)
    if p_min is not None:
        if profile != "draft2" or p_min not in ("0.10","0.25","0.50"):
            raise ValueError("Unsupported threshold experiment")
        f["--spec-draft-p-min"] = p_min
    if cache_variant is not None:
        if profile != "draft2" or mode != "text" or p_min not in (None,"0.25") or cache_variant not in ("q8","q4k","q4v"):
            raise ValueError("Unsupported target KV experiment")
        # Exactly one target cache flag changes. Draft cache formats remain untouched.
        if cache_variant == "q4k":
            f["--cache-type-k"] = "q4_0"
        elif cache_variant == "q4v":
            f["--cache-type-v"] = "q4_0"
    args=[str(path/"llama-server.exe"),"--host","127.0.0.1","--port",str(v4.PORT),
          "--model",str(ctx["model"]),"--alias","Bonsai-V11","--jinja"]
    if mode=="vision": args+=["--mmproj",str(ctx["projector"])]
    args += [x for kv in f.items() for x in kv]
    guard()
    with (private/(tag+"-server.log")).open("wb") as log:
        proc=subprocess.Popen(args,cwd=path,env=ctx["env"],stdin=subprocess.DEVNULL,stdout=log,
                              stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            v5.wait_ready(proc)
            modules=b.loaded_modules(proc,ctx["pwsh"],path.resolve(),ctx["toolkit"],
                                     private/(tag+"-modules.json"),{})
            v12.validate_dependencies(modules)
            yield proc,modules
        finally:
            v6.terminate_owned(proc)


def probe_reasons():
    # Driver versions expose either clocks_event_reasons or clocks_throttle_reasons.
    for prefix in ("clocks_event_reasons.","clocks_throttle_reasons."):
        supported=[]
        for reason in REASONS:
            field=prefix+reason
            try:
                rows=v4.gpu_query((field,))
                if len(rows)==1 and rows[0][0].strip().lower() in ("active","not active","0","1"):
                    supported.append(field)
            except (OSError,RuntimeError,IndexError):
                pass
        if supported: return tuple(supported)
    return ()


def sample_stats(path, seconds):
    with path.open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    active=[r for r in rows if 0<=float(r["relative_seconds"])<=seconds and float(r["utilization.gpu"])>=90]
    def mean(key):
        vals=[]
        for r in active:
            try:
                n=float(r[key])
                if math.isfinite(n): vals.append(n)
            except (ValueError,KeyError,TypeError): pass
        return statistics.mean(vals) if vals else None
    reasons={}
    for key in (rows[0] if rows else {}):
        if key.startswith(("clocks_event_reasons.","clocks_throttle_reasons.")):
            vals=[r[key].strip().lower() for r in active]
            known=[v for v in vals if v in ("active","not active","0","1")]
            reasons[key]=sum(v in ("active","1") for v in known)/len(known) if known else None
    return dict(active_samples=len(active),mean_clock_mhz=mean("clocks.gr"),mean_memory_clock_mhz=mean("clocks.mem"),
                mean_power_w=mean("power.draw"),mean_temp_c=mean("temperature.gpu"),
                mean_gpu_utilization=mean("utilization.gpu"),mean_memory_utilization=mean("utilization.memory"),
                active_reason_sample_fraction=reasons)


def summarize(rows, telemetry):
    groups=[]
    for profile in PROFILES:
        for workload in ("long","short"):
            r=[x for x in rows if x["Profile"]==profile and x["Workload"]==workload]
            if not r: raise ValueError("Incomplete measured workload")
            speeds=[x["Generation"] for x in r]
            energy=[x["EnergyJ"] for x in r]
            groups.append(dict(profile=profile,workload=workload,runs=len(r),
                mean_tps=statistics.mean(speeds),min_tps=min(speeds),max_tps=max(speeds),
                all_at_least_70=all(x>=70 for x in speeds),
                wall_tokens_per_second=sum(x["Tokens"] for x in r)/sum(x["Seconds"] for x in r),
                tokens_per_j=sum(x["Tokens"] for x in r)/sum(energy) if all(e is not None and e>0 for e in energy) else None,
                draft_acceptance=sum(x["AcceptedDraftTokens"] for x in r)/sum(x["DraftTokens"] for x in r),
                exact_within_profile=len({x["OutputSHA256"] for x in r})==1,
                peak_vram_mib=max(x["PeakVRAMMiB"] for x in r),peak_temp_c=max(x["PeakTemperatureC"] for x in r)))
    equivalence={}
    for workload in ("long","short"):
        r=[x for x in rows if x["Workload"]==workload]
        equivalence[workload]=len({(x["PromptTokens"],x["Tokens"],x["OutputSHA256"]) for x in r})==1
    return dict(groups=groups,exact_across_profiles=equivalence,telemetry=telemetry,
                quality_scope="fixed-length text output equivalence; not general coding or vision quality",
                decision="DIAGNOSTIC_ONLY",deploy=False)


def benchmark(ctx,a,p):
    reasons=probe_reasons()
    v4.GPU_FIELDS=BASE_FIELDS+reasons
    out=v4.session(ROOT/"LocalData"/"Tuning")
    private=ROOT/"LocalData"/"RuntimePrivate"/out.name
    private.mkdir(parents=True,exist_ok=False)
    p.update(gpu=ctx["gpu"],runtime_artifacts=ctx["inventory"],model_artifacts=ctx["models"],
             nvcc_version=ctx["nvcc"],removed_environment_keys=ctx["removed"],optional_clock_reasons=list(reasons))
    v4.write_json(out/"RunManifest.json",p)
    print(f"V15 session: {out}\nClock reasons: {reasons or 'not supported'}",flush=True)
    rows=[]; telemetry=[]; warm=[]; modules=[]; sequence=0
    fixture=b.vision.load_fixture()
    for block in p["schedule"]:
        profile=block["profile"]
        settings=dict(text_tokens=512,vision_max_tokens=4096,sampling=SAMPLING)
        with server(ctx,profile,"text",private,"block-"+str(block["block"])) as (proc,checked):
            modules.append(checked)
            for phase in ("warmup","measure"):
                for workload in block[phase]:
                    sequence+=1
                    entry=dict(sequence=sequence,runtime=profile,round=block["block"])
                    row=b.measured(entry,workload,settings,fixture,out,private)
                    stat=sample_stats(out/f"{sequence:02d}-{profile}-{workload}-gpu.csv",row["Seconds"])
                    telemetry.append(dict(sequence=sequence,phase=phase,profile=profile,workload=workload,**stat))
                    if phase=="measure":
                        rows.append(row); b.save_rows(out,rows)
                    else: warm.append(row)
                    print(f"Block {block['block']} {profile} {phase} {workload}: {row['Generation']:.2f} t/s",flush=True)
                    guard()
    if len(rows)!=p["requests"] or len(warm)!=p["warmup_requests"]:
        raise RuntimeError("Incomplete run")
    if b.inventory(ctx["candidate"])!=ctx["inventory"] or {x.name:build.fingerprint(x) for x in (ctx["model"],ctx["projector"])}!=ctx["models"]:
        raise RuntimeError("Artifacts changed")
    v14.v9.check_dll(ctx["install"]/"Runtime"/"ggml-cuda.dll")
    summary=dict(p,**summarize(rows,telemetry),warmup_rows=warm,module_checks=modules)
    v4.write_json(out/"PerformanceSummary.json",summary)
    lines=["# V15 — sustained Gate34 efficiency","", "| Profile | Workload | Mean t/s | Minimum t/s | All ≥70 | GPU tokens/J |",
           "|---|---|---:|---:|---|---:|"]
    for g in summary["groups"]:
        eff="—" if g["tokens_per_j"] is None else f"{g['tokens_per_j']:.4f}"
        lines.append(f"| {g['profile']} | {g['workload']} | {g['mean_tps']:.2f} | {g['min_tps']:.2f} | {g['all_at_least_70']} | {eff} |")
    lines+=["",f"Exact across profiles: {summary['exact_across_profiles']}.",
            "Warmup excluded from measured results. GPU energy includes prompt and wall time. Clock reason fractions are sampled active-request observations, not causal proof.",
            "Draft count and p-min change together; compare the two complete profiles, not individual effects.",
            "No deployment or hardware changes."]
    (out/"PerformanceSummary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    v4.write_json(out/"Completed.json",dict(schema=15,complete=True,kind=p["kind"],rows=len(rows),deploy=False))
    print("\n".join(lines),flush=True)
    v5.publish(out,a.no_publish)


def validate_chat(body,mode):
    if not isinstance(body,dict) or set(body)!={"messages","max_tokens"}:
        raise ValueError("Invalid request fields")
    messages=body["messages"]
    if type(body["max_tokens"]) is not int or not 1<=body["max_tokens"]<=2048:
        raise ValueError("Token budget must be 1..2048")
    if not isinstance(messages,list) or not 1<=len(messages)<=20: raise ValueError("Invalid message count")
    for msg in messages:
        if not isinstance(msg,dict) or set(msg)!={"role","content"} or msg["role"] not in ("user","assistant"):
            raise ValueError("Invalid role or message")
        content=msg["content"]
        if isinstance(content,str): continue
        if mode!="vision" or msg["role"]!="user" or not isinstance(content,list) or len(content)!=2:
            raise ValueError("Unexpected multimodal content")
        txt,img=content
        if not isinstance(txt,dict) or set(txt)!={"type","text"} or txt["type"]!="text" or not isinstance(txt["text"],str):
            raise ValueError("Invalid text block")
        if not isinstance(img,dict) or set(img)!={"type","image_url"} or img["type"]!="image_url":
            raise ValueError("Invalid image block")
        source=img["image_url"]
        if not isinstance(source,dict) or set(source)!={"url"} or not isinstance(source["url"],str) or not source["url"].startswith(("data:image/png;base64,","data:image/jpeg;base64,","data:image/webp;base64,")):
            raise ValueError("Only local PNG/JPEG/WebP uploads supported")
    if messages[-1]["role"]!="user": raise ValueError("Last message must be user")
    return dict(body,model="Bonsai-V11",stream=False,**SAMPLING)


def preview(ctx,a,p):
    cert=ctx["install"]/"Certificates"/"llama-cert.pem"
    key=ctx["install"]/"Certificates"/"llama-key.pem"
    tls=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert,key)
    private=ROOT/"LocalData"/"RuntimePrivate"/("preview-"+time.strftime("%Y-%m-%d_%H-%M-%S"))
    private.mkdir(parents=True,exist_ok=False)
    page=Path(__file__).with_name("Gate34-Preview.html").read_bytes()
    # No access log or prompts uploaded. The backend log is local/private.
    lock=threading.Lock()
    class Handler(http.server.BaseHTTPRequestHandler):
        timeout=20
        def log_message(self,*args): pass
        def send(self,code,data,mime):
            self.send_response(code); self.send_header("Content-Type",mime)
            self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Content-Security-Policy","default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src data:")
            self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            if self.headers.get("Host")!="127.0.0.1:8082": return self.send_error(403)
            if self.path=="/": return self.send(200,page,"text/html; charset=utf-8")
            if self.path=="/config": return self.send(200,json.dumps(dict(mode=a.mode,profile=a.profile)).encode(),"application/json")
            self.send_error(404)
        def do_POST(self):
            if self.path!="/chat" or self.headers.get("Host")!="127.0.0.1:8082" or self.headers.get("Origin")!=URL:
                return self.send_error(403)
            if not lock.acquire(False): return self.send_error(409,"Request in progress")
            try:
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<=12*1024*1024: raise ValueError("Request too large")
                body=validate_chat(json.loads(self.rfile.read(n)),a.mode)
                guard()
                start=time.monotonic()
                result=v4.request("v1/chat/completions",body,timeout=600)
                result["preview_wall_seconds"]=round(time.monotonic()-start,3)
                self.send(200,json.dumps(result,allow_nan=False).encode(),"application/json")
            except (ValueError,RuntimeError,OSError) as ex:
                self.send(400,json.dumps({"error":str(ex)[:300]}).encode(),"application/json")
            finally: lock.release()
    with server(ctx,a.profile,a.mode,private,"preview") as (proc,_):
        with http.server.ThreadingHTTPServer(("127.0.0.1",8082),Handler) as httpd:
            httpd.socket=tls.wrap_socket(httpd.socket,server_side=True)
            httpd.timeout=1
            print(f"Gate34 {a.mode}/{a.profile}: {URL}\nCtrl+C stops private server; production unchanged.",flush=True)
            try:
                os.startfile(URL)
            except OSError:
                print(f"Open {URL} manually",flush=True)
            last_check=0
            while proc.poll() is None:
                httpd.handle_request()
                if time.monotonic()-last_check>=5:
                    guard()
                    last_check=time.monotonic()
            raise RuntimeError("Preview backend exited")


def main(a):
    p=plan(a.preview,a.mode,a.profile)
    if a.plan_only: print(json.dumps(p,indent=2)); return
    ctx=preflight(a)
    if a.preview:
        try:
            preview(ctx,a,p)
        except KeyboardInterrupt:
            print("Preview stopped; private server cleaned up.",flush=True)
    else: benchmark(ctx,a,p)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--install-root",default=str(v4.DEFAULT_ROOT))
    p.add_argument("--preview",action="store_true")
    p.add_argument("--mode",choices=("vision","text"),default="vision")
    p.add_argument("--profile",choices=tuple(PROFILES),default="draft2")
    p.add_argument("--plan-only",action="store_true")
    p.add_argument("--no-publish",action="store_true")
    main(p.parse_args())
