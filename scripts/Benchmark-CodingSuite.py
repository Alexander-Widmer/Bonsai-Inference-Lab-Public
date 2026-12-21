"""Sequential, resumable comparison of coding models and repair modes."""
import argparse
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import ssl
import statistics
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
RUNNER = SCRIPTS / "Benchmark-Coding.py"
BENCHMARKS = ROOT / "LocalData" / "Benchmarks"
MODELS = ("Bonsai-2.5-27B", "Bonsai-2.5-27B-MTP",
          "Bonsai-2.5-27B-Vision", "Bonsai-2.5-27B-MTP-Vision")
MODES = ("native", "legacy", "compiler", "agentic")
spec = importlib.util.spec_from_file_location("coding_runner", RUNNER)
coding = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coding)

def selected(value, allowed):
    items = value.split(",") if value else list(allowed)
    items = [item.strip() for item in items]
    if len(items) != len(set(items)) or not set(items) <= set(allowed):
        raise ValueError("Unknown or duplicate selection: " + str(value))
    return items

def fingerprint():
    names = ["scripts/Benchmark-Coding.py", "scripts/coding_research.py",
             "scripts/Benchmark-CodingSuite.py", "scripts/Benchmark-CodingSuite.ps1",
             "config/Models.ini"]
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for name in names}
    hashes["fixtures"] = coding.fixture_hash()
    return hashes

def plan(args):
    models = selected(args.models, MODELS)
    modes = selected(args.modes.lower() if args.modes else None, MODES)
    catalog = {task["id"]: task for task in coding.read_tasks()}
    tasks = selected(args.tasks, tuple(catalog))
    cells = [{"model": model, "mode": mode, "repairs": 0 if mode == "native" else args.repairs}
             for model in models for mode in modes]
    first = len(cells) * len(tasks) * args.runs
    maximum = sum(1 + cell["repairs"] for cell in cells) * len(tasks) * args.runs
    return dict(schema=1, models=models, modes=modes, tasks=tasks, cells=cells,
                checks_per_cell=sum(len(catalog[t]["checks"]) for t in tasks)*args.runs,
                runs=args.runs, repairs=args.repairs, max_tokens=args.max_tokens, seed=args.seed,
                image=args.image, gpu_sampler=not args.no_gpu_sampler, thinking=args.thinking,
                initial_attempts=first, maximum_attempts=maximum,
                maximum_completion_tokens=maximum*args.max_tokens,
                no_publish=args.no_publish, fingerprints=fingerprint())

def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)

def new_session():
    BENCHMARKS.mkdir(parents=True, exist_ok=True)
    while True:
        path = BENCHMARKS / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        if not path.exists() and not (BENCHMARKS.parent / "CodingPrivate" / path.name).exists() and not (ROOT/"research"/"Experiments"/"Benchmarks"/path.name).exists():
            return path
        time.sleep(1.05)

def key(cell):
    return cell["model"] + "|" + cell["mode"]

def router_models():
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), coding.NoRedirect(),
                                         urllib.request.HTTPSHandler(context=ssl.create_default_context()))
    with opener.open("https://127.0.0.1:8080/v1/models", timeout=10) as response:
        value = json.loads(response.read(1024*1024))
    return {item["id"] for item in value["data"]}

def command(cell, settings, output):
    return [sys.executable, "-u", str(RUNNER), "--model",cell["model"],"--mode",cell["mode"],
            "--runs",str(settings["runs"]),"--repairs",str(cell["repairs"]),
            "--max-tokens",str(settings["max_tokens"]),"--seed",str(settings["seed"]),
            "--thinking",settings["thinking"],"--image",settings["image_id"],
            "--tasks",",".join(settings["tasks"]),"--output",str(output)] + (
                [] if settings["gpu_sampler"] else ["--no-gpu-sampler"])

def invoke(args):
    return subprocess.run(args, cwd=ROOT, check=False).returncode

def publish(path):
    print(f"[SYNC] {path.name}",flush=True)
    code = invoke(["pwsh","-NoProfile","-ExecutionPolicy","Bypass","-File",
                   str(SCRIPTS/"Publish-Experiment.ps1"),"-SessionPath",str(path)])
    return "PUBLISHED" if code == 0 else "SYNC_FAILED"

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def load_cell(path, cell, settings):
    completed = read_json(path/"Completed.json")
    manifest = read_json(path/"RunManifest.json")
    if not completed.get("complete"):
        raise ValueError("Incomplete child session")
    for name, expected in (("model",cell["model"]),("repair_mode",cell["mode"]),
                           ("runs",settings["runs"]),("repairs",cell["repairs"]),
                           ("max_tokens",settings["max_tokens"]),("seed",settings["seed"]),
                           ("thinking",settings["thinking"]),("gpu_sampler",settings["gpu_sampler"]),
                           ("image_id",settings["image_id"]),("fixture_sha256",settings["fingerprints"]["fixtures"])):
        if manifest.get(name) != expected:
            raise ValueError("Child session setting mismatch: " + name)
    if set(manifest["tasks"]) != set(settings["tasks"]):
        raise ValueError("Child session task mismatch")
    with (path/"Results.csv").open(encoding="utf-8-sig",newline="") as stream:
        rows = list(csv.DictReader(stream))
    if completed.get("rows") != len(rows):
        raise ValueError("Child row count mismatch")
    groups = {}
    for row in rows:
        if row["Model"] != cell["model"] or row["RepairMode"] != cell["mode"]:
            raise ValueError("Inconsistent result profile")
        groups.setdefault((row["Task"],int(row["Run"])),[]).append(row)
    expected = {(task,run) for task in settings["tasks"] for run in range(1,settings["runs"]+1)}
    if set(groups) != expected or any([int(r["Attempt"]) for r in g]!=list(range(len(g))) or len(g)>cell["repairs"]+1 for g in groups.values()):
        raise ValueError("Child task/run/attempt coverage mismatch")
    final = [g[-1] for g in groups.values()]
    if sum(int(r["TotalChecks"]) for r in final) != settings["checks_per_cell"]:
        raise ValueError("Child reference-check count mismatch")
    if any(r["Status"] in ("ERROR","INFRA_ERROR") for r in rows):
        raise ValueError("Infrastructure failure")
    totals = lambda name: sum(float(r[name]) for r in rows if r.get(name))
    tokens = int(totals("CompletionTokens"))
    speeds = [float(r["GenerationTokensPerSecond"]) for r in rows if r.get("GenerationTokensPerSecond")]
    if any(not math.isfinite(s) for s in speeds):
        raise ValueError("Non-finite speed")
    return dict(model=cell["model"],mode=cell["mode"],session=path.name,
                task_runs=len(groups),attempts=len(rows),
                first_pass=sum(g[0]["Status"]=="PASS" for g in groups.values()),
                final_pass=sum(r["Status"]=="PASS" for r in final),
                first_compile=sum(g[0]["Compiled"]=="True" for g in groups.values()),
                final_compile=sum(r["Compiled"]=="True" for r in final),
                checks_passed=sum(int(r["PassedChecks"]) for r in final),
                checks_total=sum(int(r["TotalChecks"]) for r in final),
                completion_tokens=tokens,prompt_tokens=int(totals("PromptTokens")),
                reasoning_chars=int(totals("ReasoningChars")),
                token_limit_attempts=sum(r["FinishReason"]=="length" for r in rows),
                generation_mean_tps=round(statistics.mean(speeds),3) if speeds else None,
                inference_seconds=round(totals("DurationSeconds"),3),
                evaluation_seconds=round(totals("ExecutionSeconds"),3),
                research_calls=int(totals("ResearchCalls")),
                research_successes=sum(r["ResearchStatus"]=="OK" for r in rows),
                research_seconds=round(totals("ResearchSeconds"),3))

def report(folder, settings, state):
    cells = []
    for cell in settings["cells"]:
        record = state.get(key(cell), {})
        if record.get("status") == "COMPLETE":
            item = load_cell(BENCHMARKS/record["session"],cell,settings)
            item["publication"] = record.get("publication","PENDING")
            cells.append(item)
    # Quality first; latency and token cost remain separate. No invented composite score.
    cells.sort(key=lambda c:(-c["final_pass"],-c["checks_passed"],-c["first_pass"],
                             c["completion_tokens"],c["inference_seconds"]+c["evaluation_seconds"]+c["research_seconds"]))
    summary = dict(kind="coding_suite",complete=len(cells)==len(settings["cells"]),
                   completed_cells=len(cells),planned_cells=len(settings["cells"]),cells=cells)
    write_json(folder/"CodingSummary.json",summary)
    lines=["# Coding suite comparison","",
           f"Completed profiles: {len(cells)}/{len(settings['cells'])}. Tasks per profile: {len(settings['tasks'])}; repetitions: {settings['runs']}.",
           "", "| Model | Mode | First pass | Final pass | Checks | Output tokens | Mean t/s | Inference s | Evaluation s | Research s | Search OK/calls | Sync | Session |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for c in cells:
        speed= "n/a" if c["generation_mean_tps"] is None else f'{c["generation_mean_tps"]:.2f}'
        lines.append(f'| {c["model"]} | {c["mode"]} | {c["first_pass"]}/{c["task_runs"]} | {c["final_pass"]}/{c["task_runs"]} | {c["checks_passed"]}/{c["checks_total"]} | {c["completion_tokens"]} | {speed} | {c["inference_seconds"]:.2f} | {c["evaluation_seconds"]:.2f} | {c["research_seconds"]:.2f} | {c["research_successes"]}/{c["research_calls"]} | {c["publication"]} | {c["session"]} |')
    lines += ["","Sorted by final task passes, final checks, first-pass tasks, output tokens, then measured phase durations.",
              "Native gets one attempt only. Agentic may finish without any successful web lookup; see search counts.",
              "All prompts are text, including Vision presets. Speed is the arithmetic mean of reported per-attempt generation rates, not end-to-end throughput.",
              "Presets may differ in context size/VRAM behavior. This is a deployed-profile comparison, not isolated weight or MTP causality."]
    (folder/"CodingSummary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return summary

def ensure_same(settings):
    if fingerprint() != settings["fingerprints"]:
        raise RuntimeError("Benchmark code, fixtures or presets changed. Start a new suite instead.")

def main(args):
    if args.resume:
        folder=Path(args.resume).resolve()
        if folder.parent != BENCHMARKS.resolve() or not re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}",folder.name):
            raise ValueError("Resume requires the exact suite directory in LocalData/Benchmarks")
        saved=read_json(folder/"RunManifest.json")
        if saved.get("kind")!="coding_suite":
            raise ValueError("Not a coding suite")
        settings=saved["settings"]
        state=saved["state"]
        if args.no_publish: settings["no_publish"]=True
        ensure_same(settings)
        if (folder/"Completed.json").exists():
            print(f"Suite already completed: {folder}")
            return
    else:
        settings=plan(args)
        if args.plan_only:
            print(json.dumps(settings,indent=2)); return
        state={}
        folder=None
    if args.plan_only:
        print(json.dumps(settings,indent=2)); return
    if not set(settings["models"]) <= router_models():
        raise RuntimeError("Router does not list every selected model")
    digest=coding.image_id(settings.get("image_id",settings["image"]))
    if "image_id" in settings and digest!=settings["image_id"]:
        raise RuntimeError("SDK image changed")
    settings["image_id"]=digest
    if "agentic" in settings["modes"] and settings["repairs"]>0:
        sdk=coding.coding_research.require_sdk()
        if "mcp_sdk" in settings and settings["mcp_sdk"]!=sdk:
            raise RuntimeError("MCP SDK changed")
        settings["mcp_sdk"]=sdk
        # Explicit live preflight; later network errors remain recorded per attempt.
        if invoke([sys.executable,str(RUNNER),"--docs-probe"]):
            raise RuntimeError("Microsoft Learn MCP probe failed")
    if folder is None:
        folder=new_session();folder.mkdir()
    def checkpoint():
        write_json(folder/"RunManifest.json",dict(kind="coding_suite",settings=settings,state=state))
    checkpoint()
    print(f"Suite: {folder}\n{len(settings['cells'])} profiles; {settings['initial_attempts']} first attempts; at most {settings['maximum_attempts']} attempts",flush=True)
    for index,cell in enumerate(settings["cells"],1):
        ensure_same(settings)
        k=key(cell)
        existing=state.get(k,{})
        if existing.get("status")=="COMPLETE":
            # A completed cell is never rerun. Revalidate it before using its data.
            load_cell(BENCHMARKS/existing["session"],cell,settings)
            if not settings["no_publish"] and existing.get("publication")!="PUBLISHED":
                existing["publication"]=publish(BENCHMARKS/existing["session"]);checkpoint()
            continue
        if existing.get("session"):
            # Recover a completed child if suite was interrupted before checkpoint.
            prior=BENCHMARKS/existing["session"]
            if (prior/"Completed.json").is_file():
                load_cell(prior,cell,settings)
                state[k]=dict(status="COMPLETE",session=prior.name,publication="SKIPPED" if settings["no_publish"] else "PENDING")
                checkpoint()
                if not settings["no_publish"]:
                    state[k]["publication"]=publish(prior);checkpoint()
                report(folder,settings,state)
                continue
        output=new_session()
        state[k]=dict(status="RUNNING",session=output.name,
                      previous_sessions=existing.get("previous_sessions",[])+([existing["session"]] if existing.get("session") else []))
        checkpoint()
        print(f"\n[{index}/{len(settings['cells'])}] {k} -> {output.name}",flush=True)
        if invoke(command(cell,settings,output)):
            state[k]["status"]="FAILED";checkpoint()
            report(folder,settings,state)
            raise RuntimeError(f"Cell failed. Resume suite: {folder}")
        load_cell(output,cell,settings)
        state[k].update(status="COMPLETE",publication="SKIPPED" if settings["no_publish"] else "PENDING")
        checkpoint()
        if not settings["no_publish"]:
            state[k]["publication"]=publish(output);checkpoint()
        report(folder,settings,state)
    ensure_same(settings)
    result=report(folder,settings,state)
    if not result["complete"]:
        raise RuntimeError("Suite incomplete")
    write_json(folder/"Completed.json",{"complete":True,"cells":len(settings["cells"])})
    if not settings["no_publish"]:
        publication=publish(folder)
        if publication!="PUBLISHED":
            print("Suite summary sync failed; retry Publish-Experiment.ps1 for suite directory",flush=True)
    print(f"\nSuite complete: {folder}\nComparison: {folder/'CodingSummary.md'}",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--models");parser.add_argument("--modes");parser.add_argument("--tasks")
    parser.add_argument("--runs",type=int,default=1);parser.add_argument("--repairs",type=int,default=1)
    parser.add_argument("--max-tokens",type=int,default=8192);parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--thinking",choices=("default","off"),default="default")
    parser.add_argument("--image",default="mcr.microsoft.com/dotnet/sdk:10.0")
    parser.add_argument("--no-gpu-sampler",action="store_true");parser.add_argument("--no-publish",action="store_true")
    parser.add_argument("--plan-only",action="store_true");parser.add_argument("--resume")
    args=parser.parse_args()
    if not (1<=args.runs<=5 and 0<=args.repairs<=3 and 256<=args.max_tokens<=8192):
        parser.error("parameter outside permitted range")
    try:
        main(args)
    except (ValueError,RuntimeError,OSError,KeyError) as exc:
        raise SystemExit(str(exc))
