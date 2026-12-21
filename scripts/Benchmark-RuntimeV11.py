"""V11.1/11.2: isolated correctness gate and paired vendor / SM86 runtime comparison."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


build = load("build_v11", "Build-CudaV11.py")
vision = load("vision", "Benchmark-Vision.py")
v4, v5, v6 = build.v4, build.v5, build.v6
ROOT = build.ROOT
BUILD_SESSION = "2026-12-17_22-31-12"
BUILD_COMMIT = "b0cb2babb3b6a34b669198df832234cdf02db27a"
# The successful published V11 build; identity is fixed independently of local metadata.
PINNED = {
    "ggml-cuda.dll": (44040704, "cb9d1c44eb2cf526ececaeba135dfc5fce4105896ba94bbe1680c051a716c851"),
    "ggml-cpu.dll": (1211392, "8eee8f54e90e89da38d33d68458a924a0acb824a1d57e902b5b49775c662c03e"),
    "llama-server.exe": (10240, "3a4ce45c30aeedf51f8f022c8e72044c9095c9e2ed30621f992eeb22927cce45"),
    "test-backend-ops.exe": (1546240, "133c9e49c80537cc1225f1414580b227132fd2dce0d8ca354005486b7948a847"),
}
# Source: pinned tests/test-backend-ops.cpp; SWIGLU enum is 2 in ggml.h.
PLAIN = {(67, n, k) for n in (3, 4) for k in (1024, 5120, 17408)}
GATES = {(m, 100, k) for m in (3, 4) for k in (512, 5120)} | {
    (3, 17408, 5120), (3, 5120, 17408)}
FILTER = (r"^type_a=ptq1_0,type_b=f32,m=67,n=[34],k=(1024|5120|17408),bs=\[1,1\],nr=\[1,1\],"
          r"|^type=ptq1_0,glu_op=2,m=[34],n=(100|17408|5120),k=(512|5120|17408),"
          r"use_id=0,n_mats=1,n_used=1,b=0,with_bias=0,with_gate=1,with_lane_scale=0,batch_dims=\[1,1\],skip=0$")
BACKEND_ARGS = ["test", "-b", "CUDA0", "-o", "MUL_MAT,MUL_MAT_VEC_FUSION", "-p", FILTER, "-j", "1"]
FIELDS = v4.FIELDS + ["Sequence", "QualityStatus", "CorrectFields", "FinishReason",
                       "BeforeTempC", "AfterTempC", "PeakVRAMMiB", "PeakTemperatureC", "GPUCapVerified", "ProcessedPromptTokens"]
RUNTIMES = ("vendor", "sm86")


def plan(runs=2, tokens=512, vision_tokens=4096, draft=1, p_min="0.00", backend_only=False):
    if runs not in (2, 4) or not 256 <= tokens <= 2048 or not 1024 <= vision_tokens <= 8192:
        raise ValueError("Runs must be 2 or 4 (balanced), text tokens 256..2048, vision tokens 1024..8192")
    if draft not in (1, 2) or p_min not in ("0.00", "0.25"):
        raise ValueError("Use the measured draft1/draft2 and p-min 0.00/0.25 only")
    flags = {**v4.COMMON, **v4.BASE, "--spec-draft-n-max": str(draft), "--spec-draft-p-min": p_min}
    reference, image, prompt = vision.load_fixture()
    schedule = []
    if not backend_only:
        for rnd in range(1, runs + 1):
            for mode in (("text", "vision") if rnd % 2 else ("vision", "text")):
                order = RUNTIMES if rnd % 2 else RUNTIMES[::-1]
                for name in order:
                    schedule.append({"sequence": len(schedule)+1, "round": rnd, "runtime": name,
                                     "mode": mode, "workloads": list(v4.PROMPTS) if mode=="text" else ["vision"]})
    return {"schema": "11.2", "kind": "cuda-runtime-comparison-v11", "build_session": BUILD_SESSION,
            "build_commit": BUILD_COMMIT, "revision": build.REVISION, "power_limit_w": 100,
            "flags": flags, "runs": runs, "text_tokens": tokens, "vision_max_tokens": vision_tokens,
            "backend_only": backend_only, "backend_args": BACKEND_ARGS, "required_backend_shapes": len(PLAIN)+len(GATES),
            "fixture_sha256": reference["sha256"], "vision_prompt_sha256": vision.digest(prompt.encode("utf-8")),
            "text_prompt_sha256": v4.plan()["prompt_sha256"], "vision_fields": 17,
            "schedule": schedule, "requests": sum(len(e["workloads"]) for e in schedule),
            "sampling": {"temperature": 0, "seed": 42, "top_k": 20, "top_p": .95, "min_p": 0,
                         "cache_prompt": False}, "production_changes": False, "deploy": False}


def verify_build(root):
    session = root/"LocalData"/"Tuning"/BUILD_SESSION
    summary = json.loads((session/"PerformanceSummary.json").read_text(encoding="utf-8-sig"))
    complete = json.loads((session/"Completed.json").read_text(encoding="utf-8-sig"))
    if (summary.get("schema") != 11 or summary.get("revision") != build.REVISION
            or summary.get("options") != build.OPTIONS or summary.get("build_status") != "PASS"
            or summary.get("patch") is not None or complete.get("complete") is not True
            or complete.get("executed_binaries") is not False):
        raise ValueError("Expected completed unchanged V11 source reference")
    binary = root/"LocalData"/"BuildPrivate"/BUILD_SESSION/"build"/"bin"
    if binary.resolve() != binary:
        raise ValueError("Redirected reference directory")
    for name, (size, digest) in PINNED.items():
        expected = {"bytes": size, "sha256": digest}
        if summary["artifacts"].get(name) != expected or build.fingerprint(binary/name) != expected:
            raise ValueError("V11 pinned artifact mismatch: " + name)
    return binary


def inventory(directory):
    files = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in (".exe", ".dll"))
    return {p.name.lower(): build.fingerprint(p) for p in files}


def runtime_env(directory, toolkit, environ):
    # Windows DLL search: own executable directory first, local working directory,
    # then only the explicitly selected CUDA and Windows directories. No other runtime PATH.
    env, removed = build.clean_environment(environ)
    system = Path(env.get("SystemRoot") or env.get("SYSTEMROOT") or r"C:\Windows")
    paths = [directory, toolkit/"bin", toolkit/"bin"/"x64", system/"System32", system]
    for k in list(env):
        if k.upper() == "PATH" or k.upper().startswith(("CUDA_", "CUBLAS_")):
            if k.upper() != "PATH":
                removed.append(k)
            del env[k]
    env["PATH"] = os.pathsep.join(map(str, paths))
    env["CUDA_PATH"] = str(toolkit)
    return env, sorted(removed)


def cuda_toolkit():
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("CUDA 13.5 nvcc must be in PATH")
    version = v4.call([nvcc, "--version"])
    if "V13.5.37" not in version:
        raise RuntimeError("Expected V11 CUDA compiler 13.5.37; no mixed toolkit")
    return Path(nvcc).resolve().parent.parent, version.strip()


def parse_backend(text):
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    if not re.search(r"(?m)^Backend \d+/\d+: CUDA0\s*$", text) or not re.search(r"(?m)^\s*Backend CUDA0: OK\s*$", text):
        raise ValueError("CUDA0 backend did not explicitly pass")
    found = {"MUL_MAT": set(), "MUL_MAT_VEC_FUSION": set()}
    matched = []
    for line in text.splitlines():
        match = re.match(r"^\s*(MUL_MAT|MUL_MAT_VEC_FUSION)\((.*)\):\s*(.*)$", line)
        if not match:
            continue
        op, params, status = match.groups()
        if not re.search(FILTER, params):
            continue
        if status.strip() != "OK":
            raise ValueError("Selected backend shape not executed successfully: " + line[:200])
        shape = tuple(int(re.search(r"(?:^|,)"+key+r"=(\d+)(?:,|$)", params).group(1)) for key in ("m", "n", "k"))
        found[op].add(shape)
        matched.append({"op": op, "shape": list(shape), "parameters": params})
    if not PLAIN <= found["MUL_MAT"] or not GATES <= found["MUL_MAT_VEC_FUSION"]:
        raise ValueError("Required PTQ1_0 backend shapes missing or skipped")
    summaries = re.findall(r"(?m)^\s*(\d+)/(\d+) tests passed\s*$", text)
    if len(summaries) != 1 or int(summaries[0][0]) != len(matched) or summaries[0][0] != summaries[0][1]:
        raise ValueError("Backend pass count does not match parsed executed PTQ tests")
    return {"status": "PASS", "executed": len(matched), "required_shapes": len(PLAIN)+len(GATES), "cases": matched,
            "scope": "CPU-reference graph comparison; specific kernel dispatch is not independently proven"}


def backend_test(binary, env, private):
    exe = binary/"test-backend-ops.exe"
    log = private/"backend.log"
    print("CPU-reference correctness gate: CUDA0 PTQ1_0 matmul and fused gate, one worker", flush=True)
    with log.open("wb") as stream:
        proc = subprocess.Popen([str(exe), *BACKEND_ARGS], cwd=binary, env=env, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT)
        try:
            code = proc.wait(timeout=1200)
            if code:
                raise RuntimeError(f"Backend tests failed ({code}); see {log}")
        finally:
            v6.terminate_owned(proc)
    v4.gpu_guard()
    return parse_backend(log.read_text(encoding="utf-8", errors="replace"))


def loaded_modules(proc, pwsh, directory, toolkit, private, fingerprint_cache):
    # Inspect the owned server after health, outside the timed request. Never kill other processes.
    command = f'@((Get-Process -Id {proc.pid} -ErrorAction Stop).Modules | Select-Object -ExpandProperty FileName) | ConvertTo-Json -Compress'
    result = subprocess.run([pwsh, "-NoProfile", "-NonInteractive", "-Command", command],
                            capture_output=True, text=True, encoding="utf-8", errors="strict", timeout=20, check=True)
    paths = json.loads(result.stdout)
    if isinstance(paths, str):
        paths = [paths]
    selected = {}
    for p in map(Path, paths):
        name = p.name.lower()
        if name.startswith(("llama", "ggml", "mtmd", "cublas", "cudart")):
            if name.startswith(("llama", "ggml", "mtmd")) and p.resolve().parent != directory:
                raise RuntimeError("Unexpected foreign runtime module: " + name)
            if name.startswith(("cublas", "cudart")) and p.resolve().parent not in (directory, (toolkit/"bin").resolve(), (toolkit/"bin"/"x64").resolve()):
                raise RuntimeError("Unexpected CUDA dependency location: " + name)
            if name in selected:
                raise RuntimeError("Duplicate runtime module basename: " + name)
            selected[name] = str(p)
    for name in ("ggml-cuda.dll", "llama-server-impl.dll"):
        if name not in selected:
            raise RuntimeError("Expected loaded module missing: " + name)
    v4.write_json(private, selected)
    dependencies = {}
    for name, location in selected.items():
        if name.startswith(("cublas", "cudart")):
            if location not in fingerprint_cache:
                fingerprint_cache[location] = build.fingerprint(Path(location))
            dependencies[name] = fingerprint_cache[location]
    return {"verified_modules": sorted(selected), "cuda_dependencies": dependencies}


def metrics(response, workload, tokens, expected):
    timing = response.get("timings") or {}
    n, p = timing.get("predicted_n"), timing.get("prompt_n")
    rate, prompt_rate = timing.get("predicted_per_second"), timing.get("prompt_per_second")
    if any(type(x) is not int or x <= 0 for x in (n, p)):
        raise ValueError("Missing timing token counts")
    if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in (rate, prompt_rate)):
        raise ValueError("Missing positive timing rates")
    drafts, accepted = timing.get("draft_n"), timing.get("draft_n_accepted")
    if type(drafts) is not int or drafts <= 0 or type(accepted) is not int or not 0 <= accepted <= drafts:
        raise ValueError("MTP acceptance counters missing or invalid; no valid performance comparison")
    if workload == "vision":
        score = vision.score_response(response, expected)
        usage = response.get("usage") or {}
        if usage.get("completion_tokens") != n or type(usage.get("prompt_tokens")) is not int or usage["prompt_tokens"] <= 0:
            raise ValueError("Chat completion usage disagrees with timings or missing prompt usage")
        prompt_tokens = usage["prompt_tokens"]
        content = ((response.get("choices") or [{}])[0].get("message") or {}).get("content")
        if not isinstance(content, str):
            content = ""
        quality, correct, finish = score["status"], score["correct"], score["finish_reason"]
        status = "OK" if quality == "PASS" else "QUALITY_FAIL"
    else:
        content = response.get("content")
        if not isinstance(content, str) or not content.strip() or n != tokens:
            raise ValueError("Incomplete fixed-length text request")
        quality, correct, finish, status = "NOT_SCORED", None, None, "OK"
        prompt_tokens = p
    return dict(Status=status, Tokens=n, PromptTokens=prompt_tokens, ProcessedPromptTokens=p, Generation=rate, PromptTPS=prompt_rate,
                DraftTokens=drafts, AcceptedDraftTokens=accepted,
                OutputSHA256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
                QualityStatus=quality, CorrectFields=correct, FinishReason=finish)


def temperature():
    rows = v4.gpu_query(("temperature.gpu", "power.limit"))
    if len(rows) != 1:
        raise RuntimeError("Expected one GPU temperature sample")
    temp, cap = map(float, rows[0])
    if not math.isfinite(temp) or not math.isfinite(cap) or abs(cap-100) > .5:
        raise RuntimeError("GPU cap or temperature sample invalid")
    if temp >= 80:
        raise RuntimeError("Temperature reached 80 C; stopping experiment without changing hardware settings")
    return temp


def measured(entry, workload, settings, fixture, out, private):
    ref, image, prompt = fixture
    tag = f"{entry['sequence']:02d}-{entry['runtime']}-{workload}"
    if workload == "vision":
        body = vision.request_body("Bonsai-V11", image, prompt, settings["vision_max_tokens"])
        endpoint = "v1/chat/completions"
    else:
        body = dict(prompt=v4.PROMPTS[workload], n_predict=settings["text_tokens"],
                    ignore_eos=True, stream=False, **settings["sampling"])
        endpoint = "completion"
    before_temp = temperature()
    with v4.Sampler() as sampler:
        time.sleep(.65)
        start = time.monotonic()
        response = v4.request(endpoint, body, timeout=600)
        end = time.monotonic()
        time.sleep(.65)
    row = metrics(response, workload, settings["text_tokens"], ref["expected"])
    v4.write_json(private/(tag+"-response.json"), response)
    with (out/(tag+"-gpu.csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["relative_seconds", *v4.GPU_FIELDS])
        writer.writerows([[round(t-start, 6), *cells] for t, cells in sampler.rows])
    energy, coverage = v4.energy(sampler.rows, start, end)
    # Validate every collected power-cap sample, even if energy coverage is incomplete.
    if not sampler.rows or any(not all(math.isfinite(float(c[i])) for i in (2,3,7)) or abs(float(c[2])-100)>.5 for _,c in sampler.rows):
        raise RuntimeError("GPU cap sample missing or outside 100 W")
    after_temp = temperature()
    row.update(Profile=entry["runtime"], Run=entry["round"], Workload=workload, Sequence=entry["sequence"],
               Seconds=round(end-start, 3), EnergyJ=round(energy,3) if energy and energy>0 else None,
               TokensPerJ=round(row["Tokens"]/energy,5) if energy and energy>0 else None,
               Coverage=round(coverage,3), GpuSamples=len(sampler.rows), Error="",
               BeforeTempC=before_temp, AfterTempC=after_temp, GPUCapVerified=True,
               PeakVRAMMiB=max(float(c[3]) for _,c in sampler.rows),
               PeakTemperatureC=max(float(c[7]) for _,c in sampler.rows))
    if max(before_temp, after_temp, row["PeakTemperatureC"]) >= 80:
        raise RuntimeError("Temperature reached 80 C; stopping experiment without changing hardware settings")
    return row


def save_rows(out, rows):
    with (out/"Results.tmp").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    (out/"Results.tmp").replace(out/"Results.csv")


def summarize(rows, settings, runtimes=RUNTIMES):
    groups = []
    for workload in (*v4.PROMPTS, "vision"):
        items = [r for r in rows if r["Workload"] == workload]
        pairs = []
        for rnd in range(1, settings["runs"]+1):
            pair = [r for r in items if r["Run"]==rnd]
            if len(pair)!=2 or set(r["Profile"] for r in pair)!=set(runtimes):
                continue
            vendor, local = [next(r for r in pair if r["Profile"]==name) for name in runtimes]
            if (vendor["Status"] == local["Status"] == "OK"
                    and vendor["PromptTokens"] == local["PromptTokens"]
                    and vendor["ProcessedPromptTokens"] == local["ProcessedPromptTokens"]):
                pairs.append((vendor, local))
        def stats(side):
            chosen = [p[side] for p in pairs]
            if not chosen:
                return None
            joules = [r["EnergyJ"] for r in chosen]
            return {"mean_tps": statistics.mean(r["Generation"] for r in chosen),
                    "min_tps": min(r["Generation"] for r in chosen),
                    "max_tps": max(r["Generation"] for r in chosen),
                    "mean_wall_seconds": statistics.mean(r["Seconds"] for r in chosen),
                    "mean_prompt_tps": statistics.mean(r["PromptTPS"] for r in chosen),
                    "completion_tokens": [r["Tokens"] for r in chosen],
                    "draft_acceptance_pct": 100*sum(r["AcceptedDraftTokens"] for r in chosen)/sum(r["DraftTokens"] for r in chosen),
                    "tokens_per_j": sum(r["Tokens"] for r in chosen)/sum(joules) if all(j is not None and j>0 for j in joules) else None,
                    "peak_vram_mib": max(r["PeakVRAMMiB"] for r in chosen)}
        a, b = stats(0), stats(1)
        groups.append({"workload": workload, "paired_runs": len(pairs), "expected": settings["runs"],
                       runtimes[0]: a, runtimes[1]: b,
                       "paired_mean_delta_pct": statistics.mean(100*(y["Generation"]/x["Generation"]-1) for x,y in pairs) if pairs else None,
                       "exact_output_matches": sum(x["OutputSHA256"]==y["OutputSHA256"] for x,y in pairs),
                       "quality": {name:[{"round": r["Run"],"status":r["QualityStatus"],"fields":r["CorrectFields"]}
                                         for r in items if r["Profile"]==name] for name in runtimes}})
    return groups


def render(summary):
    lines = ["# V11.1/11.2 — vendor vs unchanged SM86 reference", "",
             f"Backend correctness: {summary['backend']['status']} ({summary['backend']['executed']} executed cases).",
             "", "| Workload | Valid pairs | Vendor t/s | SM86 t/s | Paired mean delta | Exact output matches |",
             "|---|---:|---:|---:|---:|---:|"]
    for g in summary["comparisons"]:
        if g["vendor"] is None:
            a=b=d="—"
        else:
            a=f"{g['vendor']['mean_tps']:.2f}"; b=f"{g['sm86']['mean_tps']:.2f}"; d=f"{g['paired_mean_delta_pct']:+.2f}%"
        lines.append(f"| {g['workload']} | {g['paired_runs']}/{g['expected']} | {a} | {b} | {d} | {g['exact_output_matches']} |")
    lines += ["", "Vision pairs require both responses to pass all 17 reference fields and have equal prompt token counts.",
              "Text fixed-length hashes are equivalence diagnostics, not general quality tests.",
              "Distinct vendor and local toolchains/DLL dependencies: full-runtime comparison, not an isolated kernel improvement.",
              "GPU joules include prompt and request wall time; missing energy coverage is not imputed.",
              "No automatic deployment. No hardware settings changed."]
    return "\n".join(lines)+"\n"


def main(a):
    settings = plan(a.runs, a.tokens, a.vision_tokens, a.draft, a.p_min, a.backend_only)
    if a.plan_only:
        print(json.dumps(settings, indent=2))
        return
    if os.name != "nt":
        raise RuntimeError("Actual comparison requires Windows RTX 3060 Ti workstation")
    v4.require_free_port()
    gpu = v4.gpu_guard()
    local = verify_build(ROOT)
    vendor = Path(a.install_root).resolve()/"Runtime"
    build.v9.check_dll(vendor/"ggml-cuda.dll")
    model = vendor.parent/"Models"/"Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
    projector = vendor.parent/"Models"/"Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf"
    toolkit, nvcc_version = cuda_toolkit()
    pwsh = shutil.which("pwsh")
    if not pwsh:
        raise RuntimeError("PowerShell 7 required to validate loaded modules")
    for directory in (ROOT/"LocalData", ROOT/"LocalData"/"Tuning", ROOT/"LocalData"/"RuntimePrivate"):
        if directory.resolve()!=directory:
            raise RuntimeError("Redirected experiment directory")
    out = v4.session(ROOT/"LocalData"/"Tuning")
    private = ROOT/"LocalData"/"RuntimePrivate"/out.name
    private.mkdir(parents=True, exist_ok=False)
    print(f"Session: {out}\nPrivate logs: {private}", flush=True)
    dirs = {"vendor":vendor, "sm86":local}
    before = {name: inventory(path) for name,path in dirs.items()}
    models = {p.name:build.fingerprint(p) for p in (model, projector)}
    envs = {name: runtime_env(path,toolkit,os.environ)[0] for name,path in dirs.items()}
    settings.update(gpu=gpu, runtime_artifacts=before, model_artifacts=models, nvcc_version=nvcc_version,
                    removed_environment_keys=runtime_env(local,toolkit,os.environ)[1])
    v4.write_json(out/"RunManifest.json", settings)
    temperature()
    backend = backend_test(local, envs["sm86"], private)
    temperature()
    v4.write_json(out/"BackendSummary.json", backend)
    print(f"Backend gate: PASS ({backend['executed']} checks)", flush=True)
    rows, module_lists, dependency_cache = [], [], {}
    fixture = vision.load_fixture()
    if not a.backend_only:
        for name,path in dirs.items():
            exe=path/"llama-server.exe"
            helptext=subprocess.check_output([str(exe),"--help"],cwd=path,env=envs[name],
                stdin=subprocess.DEVNULL,stderr=subprocess.STDOUT,timeout=60).decode("utf-8",errors="replace")
            (private/(name+"-help.txt")).write_text(helptext,encoding="utf-8")
            for flag in (*settings["flags"],"--mmproj","--jinja","--alias"):
                if not v6.has_option(helptext,flag):
                    raise RuntimeError(f"{name} does not advertise {flag}")
        for e in settings["schedule"]:
            v4.require_free_port()
            v4.gpu_guard()
            temperature()
            name=e["runtime"]; directory=dirs[name]; exe=directory/"llama-server.exe"
            tag=f"{e['sequence']:02d}-{name}-{e['mode']}"
            args=[str(exe),"--host","127.0.0.1","--port",str(v4.PORT),"--model",str(model),
                  "--alias","Bonsai-V11","--jinja"]
            if e["mode"]=="vision":
                args += ["--mmproj",str(projector)]
            args += [x for kv in settings["flags"].items() for x in kv]
            print(f"[{e['sequence']}/{len(settings['schedule'])}] {name}, {e['mode']}, round {e['round']}",flush=True)
            with (private/(tag+"-server.log")).open("wb") as stream:
                proc = subprocess.Popen(args,cwd=directory,env=envs[name],stdin=subprocess.DEVNULL,
                                        stdout=stream,stderr=subprocess.STDOUT,
                                        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                try:
                    v5.wait_ready(proc)
                    modules=loaded_modules(proc,pwsh,directory.resolve(),toolkit,private/(tag+"-modules.json"),dependency_cache)
                    module_lists.append({"sequence":e["sequence"],"runtime":name,**modules})
                    temperature()
                    warm = v4.request("completion",dict(prompt=v4.PROMPTS["short"],n_predict=128,
                                        ignore_eos=True,stream=False,**settings["sampling"]))
                    metrics(warm,"short",128,fixture[0]["expected"])
                    for workload in e["workloads"]:
                        row=measured(e,workload,settings,fixture,out,private)
                        rows.append(row)
                        save_rows(out,rows)
                        print(f"  {workload}: {row['Generation']:.2f} t/s | {row['QualityStatus']} | {row['TokensPerJ']} tokens/J",flush=True)
                        v4.gpu_guard()
                        time.sleep(2)
                finally:
                    v6.terminate_owned(proc)
            time.sleep(2)
    # Hash all runtime artifacts and observed external CUDA dependencies again: no modifications allowed.
    if any(build.fingerprint(Path(path)) != fingerprint for path,fingerprint in dependency_cache.items()):
        raise RuntimeError("Loaded CUDA dependency changed during experiment")
    if before != {name:inventory(path) for name,path in dirs.items()}:
        raise RuntimeError("Runtime artifact inventory changed during experiment")
    if models != {p.name:build.fingerprint(p) for p in (model,projector)}:
        raise RuntimeError("Model artifact changed during experiment")
    groups = [] if a.backend_only else summarize(rows,settings)
    summary={**settings,"backend":backend,"comparisons":groups,"module_checks":module_lists,
             "runtime_artifacts_unchanged":True,"models_unchanged":True,
             "all_pairs_valid": None if a.backend_only else all(g["paired_runs"]==settings["runs"] for g in groups),
             "vision_all_pass":None if a.backend_only else all(r["QualityStatus"]=="PASS" for r in rows if r["Workload"]=="vision")}
    v4.write_json(out/"PerformanceSummary.json",summary)
    (out/"PerformanceSummary.md").write_text(render(summary),encoding="utf-8")
    v4.write_json(out/"Completed.json",{"complete":True,"backend":backend["status"],"rows":len(rows),
                                       "all_pairs_valid":summary["all_pairs_valid"]})
    print(render(summary),flush=True)
    print(f"Completed: {out}",flush=True)
    v5.publish(out,a.no_publish)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--install-root",default=str(v4.DEFAULT_ROOT))
    p.add_argument("--runs",type=int,default=2)
    p.add_argument("--tokens",type=int,default=512)
    p.add_argument("--vision-tokens",type=int,default=4096)
    p.add_argument("--draft",type=int,default=1)
    p.add_argument("--p-min",choices=("0.00","0.25"),default="0.00")
    p.add_argument("--backend-only",action="store_true")
    p.add_argument("--plan-only",action="store_true")
    p.add_argument("--no-publish",action="store_true")
    main(p.parse_args())
