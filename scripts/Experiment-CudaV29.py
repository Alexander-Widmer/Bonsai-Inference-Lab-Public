"""V29: isolate the Control3 launch bound on the validated Gate34 SM86 baseline."""
import argparse
import os
import json
from pathlib import Path
import importlib.util

spec = importlib.util.spec_from_file_location("v15", Path(__file__).with_name("Experiment-EfficiencyV15.py"))
v15 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v15)
v14, v12, build, v4, b, ROOT = v15.v14, v15.v12, v15.build, v15.v4, v15.b, v15.ROOT
HEADER, DISPATCH = v14.HEADER, v14.DISPATCH
VARIANT = "gate34control3minb2"
EVIDENCE = "2026-12-18_19-09-25"
EVIDENCE_COMMIT = "07f7b5a309fd593183dac63a7a96e2d7d950fded"
EVIDENCE_FILES = {
    "PerformanceSummary.json": "9e252ce655c11dbc7cc563bf8794e4fe866fa538d26e1816ca95d435b50dd2eb",
    "Completed.json": "9f8f59e43c3d12709a051c7acfe25e6eb0c41085ff427d7cb8ea510e76d0fba8",
    "RunManifest.json": "b0bf379015f62ff6720520ad8de213660c77e6386a739bbb345ec6d05276c354",
}
PATCHED = dict(v14.PATCHED["gate34"])
OLD = b"__launch_bounds__(PTQ1_0_PT_THREADS, (ncols <= 2 ? 4 : (ncols <= 4 ? PTQ1_0_PT_MINB_34 : 2)))"
NEW = b"__launch_bounds__(PTQ1_0_PT_THREADS, ((ncols == 3 && ROWS == 4 && has_fusion && !has_gate) ? 2 : (ncols <= 2 ? 4 : (ncols <= 4 ? PTQ1_0_PT_MINB_34 : 2))))"

def select_rows(n, rows, fusion, gate):
    return v14.select_rows("gate34",n,rows,gate)

def patch_file(filename,data):
    data=v14.patch_file("gate34",filename,data)
    if filename==HEADER:
        if data.count(OLD)!=1 or NEW in data:
            raise ValueError("Unexpected launch bounds anchor")
        data=data.replace(OLD,NEW,1)
    return data

def verify_patch(src,git,env):
    args=[git,"-C",src]
    if build.capture(args+["rev-parse","HEAD"],env)!=build.REVISION:
        raise ValueError("Unexpected source revision")
    status=build.capture(args+["status","--porcelain","--untracked-files=all"],env)
    if sorted(x.strip() for x in status.splitlines())!=sorted(["M "+HEADER,"M "+DISPATCH]):
        raise ValueError("Unexpected source changes")
    for filename,digest in build.SOURCE_BLOBS.items():
        data=(src/filename).read_bytes()
        if filename==HEADER:
            if data.count(NEW)!=1 or OLD in data:
                raise ValueError("Unexpected patched launch bounds")
            data=data.replace(NEW,OLD,1)
        if build.git_blob(data)!=PATCHED.get(filename,digest):
            raise ValueError("Unexpected source blob: "+filename)
    if build.capture(args+["diff","--cached","--name-only"],env) or build.capture(args+["diff","--summary","HEAD"],env):
        raise ValueError("Unexpected staged or file-mode changes")


def expected_keys():
    return {(n,select_rows(n,4,f,g),f,g) for n in (3,4) for f,g in ((0,0),(1,0),(1,1))}


def static_resources(raw):
    keys = expected_keys()
    for line in raw.splitlines():
        heading = v14.v9.RESOURCE_HEADER.match(line) or v14.v9.SASS_HEADER.match(line)
        if heading:
            k = v14.v9.key_from_symbol(heading.group(1))
            if k and k[0] in (3,4) and k not in keys:
                raise ValueError("Unexpected template: "+repr(k))
    found = v14.v9.parse_resources(raw.splitlines(),keys=keys)
    if any(len(candidates)!=1 for candidates in found.values()):
        raise ValueError("Ambiguous resource records")
    return [{"template":list(k),"variant":v14.v9.label(k),"candidates":found[k]} for k in sorted(found)]


def metadata():
    return dict(schema=29,kind="cuda-control3minb2-build-v29",variant=VARIANT,
                evidence_session=EVIDENCE,evidence_commit=EVIDENCE_COMMIT,
                patch=dict(variant=VARIANT, original_blobs={p:build.SOURCE_BLOBS[p] for p in PATCHED},
                           gate34_blobs=v14.PATCHED["gate34"],gate34_base_blobs=PATCHED, launch_bounds_old=OLD.decode(), launch_bounds_new=NEW.decode(),
                           expected_templates=[list(k) for k in sorted(expected_keys())]))


def plan(jobs=2,runs=4,build_only=False,candidate_session=None):
    p=v12.plan(jobs,runs,2,build_only,candidate_session)
    p.update(metadata(),kind="cuda-control3minb2-experiment-v29",comparison_reference_session=v15.SESSION)
    if p["comparison"]:
        c=p["comparison"]
        c.update(metadata(),kind="cuda-control3minb2-comparison-v29",reference_session=v15.SESSION,
                 expected_driver=v14.DRIVER,candidate_runtime=VARIANT)
        for e in c["schedule"]:
            if e["runtime"]=="rows2": e["runtime"]=VARIANT
    return p


def verify_evidence(root):
    directory=root/"LocalData"/"Tuning"/EVIDENCE
    v12.require_local(directory)
    for filename,digest in EVIDENCE_FILES.items():
        v12.pinned_file(directory/filename,digest)
    s=v12.read_json(directory/"PerformanceSummary.json")
    c=v12.read_json(directory/"Completed.json")
    if (s.get("kind")!="gate34-rows2-differential-trace-v21" or
        c!={"schema":21,"complete":True,"kind":s["kind"],"deploy":False} or
        s["reference_session"]!=v15.SESSION or s["reference_dll"]!=v15.DLL or
        s["gpu"]["power_limit_w"]!=100 or s["gpu"]["driver"]!=v14.DRIVER or
        not s["comparison"]["comparable"] or s["comparison"]["request_evidence_matches"]!=[True]*6):
        raise ValueError("V21 matched evidence required")


def render_build(summary):
    return v14.render_build(summary).replace("# V14", "# V29").replace(
        "Gate-specific row tile, same compiler commands and V11 runtime.",
        "Gate34 plus Control3-only minimum CTA bound 2. V11 build provenance; native comparison uses Gate34.")


def build_variant(a,settings,reference):
    config=dict(manifest=metadata(),patch_files=[HEADER,DISPATCH],patch_file=patch_file,
                verify_patch=verify_patch,static_resources=static_resources,render_build=render_build,
                resource_delta=v14.delta)
    return v12.build_candidate(a,settings,reference,variant=config)


def validate_candidate(root,session):
    if not v14.v9.V7.SESSION.fullmatch(session):
        raise ValueError("Invalid candidate session")
    out=root/"LocalData"/"Tuning"/session
    directory=root/"LocalData"/"BuildPrivate"/session/"runtime"
    v12.require_local(out); v12.require_local(directory)
    s=v12.read_json(out/"PerformanceSummary.json")
    c=v12.read_json(out/"Completed.json")
    expected=dict(metadata(),revision=build.REVISION,reference_session=v12.REFERENCE_SESSION,
                  options=build.OPTIONS,build_status="PASS",compiler_versions=v12.REFERENCE_COMPILERS,
                  cuda_compile_commands=v12.REFERENCE_CUDA_COMMAND_COUNT,compile_commands_match=True,
                  production_changes=False,deploy=False)
    if any(s.get(k)!=v for k,v in expected.items()) or c!={"schema":29,"complete":True,
            "kind":"cuda-control3minb2-build-v29","executed_binaries":False}:
        raise ValueError("Expected completed V29 build")
    inventory=b.inventory(directory)
    v12.verify_dll_only(inventory)
    if s["runtime_artifacts"]!=inventory or s["reference_runtime"]!=v12.REFERENCE_RUNTIME:
        raise ValueError("Candidate artifact mismatch")
    resources=static_resources((directory.parent/"resources.txt").read_text(encoding="utf-8"))
    if s["variants"]!=resources:
        raise ValueError("Candidate static evidence changed")
    ref=v12.verify_reference(root)
    old=v12.static_resources((ref.parent.parent/"resources.txt").read_text(encoding="utf-8"),4)
    import hashlib
    if hashlib.sha256(json.dumps(old,sort_keys=True,separators=(",",":")).encode()).hexdigest()!=v12.REFERENCE_RESOURCES_SHA or s["resource_delta"]!=v14.delta(old,resources):
        raise ValueError("Build reference resource evidence changed")
    return directory,s


def main(a):
    settings=plan(a.jobs,a.runs,a.build_only,a.candidate_session)
    if a.plan_only:
        print(json.dumps(settings,indent=2)); return
    if os.name!="nt":
        raise RuntimeError("Windows reference workstation required")
    for p in (ROOT/"LocalData",ROOT/"LocalData"/"Tuning",ROOT/"LocalData"/"BuildPrivate",ROOT/"LocalData"/"RuntimePrivate"):
        v12.require_local(p)
    v4.require_free_port()
    verify_evidence(ROOT)
    gate, gate_summary=v14.validate_candidate(ROOT,v15.SESSION,"gate34")
    gate_inventory=gate_summary["runtime_artifacts"]
    if gate_inventory[v12.DLL]!=v15.DLL:
        raise ValueError("Gate34 reference mismatch")
    if not a.build_only:
        v15.guard()
    reference=v12.verify_reference(ROOT)
    session=a.candidate_session or build_variant(a,settings,reference)
    candidate,summary=validate_candidate(ROOT,session)
    v12.verify_dll_only(summary["runtime_artifacts"],gate_inventory)
    if a.build_only:
        print(f"Build-only finished; resume with -CandidateSession '{session}'",flush=True); return
    settings["comparison"]["candidate_session"]=session
    # Report static deltas relative to Gate34 as well as exercising that exact runtime.
    summary=dict(summary,resource_delta=v14.delta(gate_summary["variants"],summary["variants"]))
    v12.run_comparison(a,settings["comparison"],gate,candidate,summary,reference_inventory=gate_inventory)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--install-root",default=str(v4.DEFAULT_ROOT))
    p.add_argument("--jobs",type=int,default=2); p.add_argument("--runs",type=int,default=4)
    p.add_argument("--build-only",action="store_true"); p.add_argument("--candidate-session")
    p.add_argument("--plan-only",action="store_true"); p.add_argument("--no-publish",action="store_true")
    main(p.parse_args())
