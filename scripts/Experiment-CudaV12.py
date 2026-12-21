"""V12: one bounded PTQ1_0 row-tile experiment with a DLL-only paired comparison."""
import argparse
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


b = load("v11runtime", "Benchmark-RuntimeV11.py")
build, v4, v5, v6, v9, vision = b.build, b.v4, b.v5, b.v6, b.build.v9, b.vision
ROOT = b.ROOT
REFERENCE_SESSION = b.BUILD_SESSION
EVIDENCE = "2026-12-17_23-36-00"
EVIDENCE_COMMIT = "662f7b87e415c8393b550120f77e36b622f680ae"
HEADER = v9.SOURCE["path"]
OLD = b"#define PTQ1_0_PT_ROWS_34 4"
NEW = b"#define PTQ1_0_PT_ROWS_34 2"
PATCHED_BLOB = "bc84e89e20daea20403415f6aff2a3bb32ddf729"
PATCH = {"file": HEADER, "macro": "PTQ1_0_PT_ROWS_34", "from": 4, "to": 2,
         "original_blob": v9.SOURCE["blob_sha"], "patched_blob": PATCHED_BLOB}
DLL = "ggml-cuda.dll"
RUNTIMES = ("reference", "rows2")
# Immutable published provenance from V11 build and runtime sessions.
REFERENCE_RUNTIME = {
    "ggml-base.dll": {
        "bytes": 749056,
        "sha256": "d93b244d1f6e5e518b9ea48ea8c9d724a290bf6e84ce5939c01f6541e8b6ea1a"
    },
    "ggml-cpu.dll": {
        "bytes": 1211392,
        "sha256": "8eee8f54e90e89da38d33d68458a924a0acb824a1d57e902b5b49775c662c03e"
    },
    "ggml-cuda.dll": {
        "bytes": 44040704,
        "sha256": "cb9d1c44eb2cf526ececaeba135dfc5fce4105896ba94bbe1680c051a716c851"
    },
    "ggml.dll": {
        "bytes": 62464,
        "sha256": "ab5d8aa8f3813a24b2ad2681b310998c26c86c48e503ada3f4224227baac47d4"
    },
    "llama-common.dll": {
        "bytes": 9150464,
        "sha256": "c9803d686ad39d97693241ab9e2df883446a410e34c1666f2379c029c77f195b"
    },
    "llama-server-impl.dll": {
        "bytes": 3768320,
        "sha256": "d62ba79d4056f94947af035508b9470aa489eec7798aa0e5e788c1d56142b603"
    },
    "llama-server.exe": {
        "bytes": 10240,
        "sha256": "3a4ce45c30aeedf51f8f022c8e72044c9095c9e2ed30621f992eeb22927cce45"
    },
    "llama.dll": {
        "bytes": 3183616,
        "sha256": "f80ff1c63e60f149fc4b58c258c049c71c6dc64a6c1d87cb11259100eebb3b03"
    },
    "mtmd.dll": {
        "bytes": 2733056,
        "sha256": "f69b58726d48944553cfe19146b9d6a40a9c5b9257ec5c8b33515e5883df90ee"
    },
    "test-backend-ops.exe": {
        "bytes": 1546240,
        "sha256": "133c9e49c80537cc1225f1414580b227132fd2dce0d8ca354005486b7948a847"
    }
}
REFERENCE_MODELS = {
    "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf": {
        "bytes": 6232818944,
        "sha256": "e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431"
    },
    "Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf": {
        "bytes": 931145856,
        "sha256": "e287342d92332fa3577ed1d42e921dac9370c08da58ba9337fa450f6cc76cfd7"
    }
}
REFERENCE_CUDA = {
    "cublas64_13.dll": {
        "bytes": 55212656,
        "sha256": "db5a1d5a0ed0ef126e005fc7449d3584353aaeb8739a18d716fe74be1254a3da"
    },
    "cublaslt64_13.dll": {
        "bytes": 499102832,
        "sha256": "ca478e1ea932f883ef4fc284f8f33d910079df4e77f9a2ec38d9b4387795f96f"
    }
}
REFERENCE_TOOLS = {
    "git": "git version 2.55.0.windows.3",
    "cmake": "cmake version 4.4.4\n\nCMake suite maintained and supported by Kitware (kitware.com/cmake).",
    "ninja": "1.13.0.git.kitware.jobserver-pipe-1",
    "nvcc": "nvcc: NVIDIA (R) Cuda compiler driver\r\nCopyright (c) 2005-2026 NVIDIA Corporation\r\nBuilt on Sun_Oct_12_19:25:36_Pacific_Standard_Time_2026\r\nCuda compilation tools, release 13.5, V13.5.37\r\nBuild cuda_13.5.r13.5/compiler.39125733_0",
    "cuobjdump": "cuobjdump: NVIDIA (R) fat binary listing tool\r\nCopyright (c) 2005-2026 NVIDIA Corporation\r\nBuilt on Sun_Oct_12_19:25:36_Pacific_Standard_Time_2026\r\nCuda compilation tools, release 13.5, V13.5.37\r\nBuild cuda_13.5.r13.5/compiler.39125733_0"
}
REFERENCE_COMPILERS = {
    "CXX": "19.52.37029.0",
    "CUDA": "13.5.37"
}
REFERENCE_CACHE = "f92aaa5187068d470abac13b5521c2f7ba9573892672b23ce89c46398accb68f"
REFERENCE_COMMANDS = "900e9e269d3878ad1bcbda912ff6288560a80e87b2187e20886730b22e6cce28"
REFERENCE_CUDA_COMMAND_COUNT = 186
REFERENCE_ELF_COUNT = 185
REFERENCE_RESOURCES_SHA = '604a9416a3181fa0acb2f4f0a8b0e12c369100850772fc1f8dc1db3737ccaf22'


def plan(jobs=2, runs=4, draft=2, build_only=False, candidate_session=None):
    build.plan(jobs)
    if draft not in (1,2):
        raise ValueError("Draft must be 1 or 2")
    if candidate_session is not None and not v9.V7.SESSION.fullmatch(candidate_session):
        raise ValueError("Invalid candidate session")
    if candidate_session and build_only:
        raise ValueError("Choose either BuildOnly or CandidateSession")
    comparison = b.plan(runs,512,4096,draft,"0.25" if draft == 2 else "0.00")
    for entry in comparison["schedule"]:
        entry["runtime"] = RUNTIMES[b.RUNTIMES.index(entry["runtime"])]
    comparison.update(schema=12, kind="cuda-rows2-comparison-v12",
                      reference_session=REFERENCE_SESSION, evidence_session=EVIDENCE,
                      evidence_commit=EVIDENCE_COMMIT, patch=PATCH,
                      candidate_session=candidate_session, runtime_change=DLL)
    return dict(schema=12, kind="cuda-rows2-experiment-v12", revision=build.REVISION,
                reference_session=REFERENCE_SESSION, evidence_session=EVIDENCE,
                evidence_commit=EVIDENCE_COMMIT, patch=PATCH, jobs=jobs,
                build_required=candidate_session is None, build_only=build_only,
                candidate_session=candidate_session, build_target="ggml-cuda",
                options=build.OPTIONS, power_limit_w=100, production_changes=False,
                deploy=False, gpu_workload=not build_only,
                comparison=None if build_only else comparison)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def pinned_file(path, expected):
    if build.fingerprint(path)["sha256"] != expected:
        raise ValueError("Reference build metadata fingerprint mismatch: " + path.name)


def verify_reference(root):
    directory=b.verify_build(root)
    if b.inventory(directory)!=REFERENCE_RUNTIME:
        raise ValueError("V11 full runtime inventory differs from published evidence")
    return directory


def require_local(path):
    if path.resolve()!=path:
        raise RuntimeError("Redirected experiment path: " + path.name)


def patch_header(data):
    if build.git_blob(data)!=PATCH["original_blob"] or data.count(OLD)!=1:
        raise ValueError("Unexpected original PTQ source; no patch applied")
    result=data.replace(OLD,NEW,1)
    if build.git_blob(result)!=PATCHED_BLOB:
        raise ValueError("Patched source does not match precomputed Git blob")
    return result


def verify_patch(src,git,env):
    args=[git,"-C",src]
    if build.capture(args+["rev-parse","HEAD"],env)!=build.REVISION:
        raise ValueError("Unexpected patched source revision")
    if build.capture(args+["status","--porcelain","--untracked-files=all"],env).strip()!="M "+HEADER:
        raise ValueError("Only the single PTQ header may differ")
    if build.capture(args+["diff","--numstat","HEAD","--"],env)!="1\t1\t"+HEADER:
        raise ValueError("Expected exactly one deleted and one inserted line")
    for path, expected in build.SOURCE_BLOBS.items():
        digest=PATCHED_BLOB if path==HEADER else expected
        if build.git_blob((src/path).read_bytes())!=digest:
            raise ValueError("Unexpected source blob: "+path)


def normalize_command(text,src,compiled):
    # Match absolute paths in either Windows spelling. Do not normalize flags.
    for path,label in ((compiled,"<BUILD>"),(src,"<SOURCE>")):
        variants={str(path),path.as_posix(),str(path).replace("/","\\")}
        for value in sorted(variants,key=len,reverse=True):
            text=re.sub(re.escape(value),lambda _:label,text,flags=re.IGNORECASE)
    return text


def canonical_cuda_commands(rows,src,compiled):
    build.check_compile_commands(rows)
    result=[]
    for row in rows:
        if not str(row.get("file","")).replace("\\","/").endswith(".cu"):
            continue
        if not all(k in row for k in ("file","directory")) or not (row.get("command") or row.get("arguments")):
            raise ValueError("Incomplete CUDA compile entry")
        normalized={k:normalize_command(str(row[k]),src,compiled)
                    for k in ("file","directory","output","command") if k in row}
        if "arguments" in row:
            normalized["arguments"]=[normalize_command(x,src,compiled) for x in row["arguments"]]
        result.append(json.dumps(normalized,sort_keys=True))
    return sorted(result)


def audit_commands(reference, ref_src, ref_build, candidate, src, compiled):
    old=canonical_cuda_commands(reference,ref_src,ref_build)
    new=canonical_cuda_commands(candidate,src,compiled)
    if len(old)!=REFERENCE_CUDA_COMMAND_COUNT or old!=new:
        raise ValueError("CUDA compilation commands differ after path normalization; no controlled build")
    return len(new)


def compiler_versions(compiled):
    versions={}
    for kind in ("CXX","CUDA"):
        matches=list((compiled/"CMakeFiles").rglob("CMake"+kind+"Compiler.cmake"))
        if len(matches)!=1:
            raise ValueError("Unable to identify configured "+kind+" compiler")
        match=re.search(r'set\(CMAKE_'+kind+r'_COMPILER_VERSION "([^"]+)"\)',matches[0].read_text(encoding="utf-8"))
        if not match:
            raise ValueError("Compiler version missing: "+kind)
        versions[kind]=match.group(1)
    return versions


def verify_tools(env,ref_build):
    tools={name:shutil.which(name,path=env.get("PATH")) for name in build.TOOLS}
    if any(x is None for x in tools.values()):
        raise RuntimeError("Missing build tools: "+", ".join(k for k,v in tools.items() if not v))
    versions={name:build.capture([tools[name],"--version"],env)[:2000]
              for name in REFERENCE_TOOLS}
    normalize=lambda t:t.replace("\r\n","\n").strip()
    if {k:normalize(v) for k,v in versions.items()}!={k:normalize(v) for k,v in REFERENCE_TOOLS.items()}:
        raise RuntimeError("Tool versions differ from V11; use the original toolchain")
    cache=build.check_cache((ref_build/"CMakeCache.txt").read_text(encoding="utf-8"))
    for key,tool in (("CMAKE_C_COMPILER","cl"),("CMAKE_CXX_COMPILER","cl"),("CMAKE_CUDA_COMPILER","nvcc"),
                     ("CMAKE_CUDA_HOST_COMPILER","cl"),("CMAKE_MAKE_PROGRAM","ninja")):
        if key not in cache or Path(cache[key]).resolve()!=Path(tools[tool]).resolve():
            raise RuntimeError("Compiler or Ninja path differs from V11: "+key)
    if compiler_versions(ref_build)!=REFERENCE_COMPILERS:
        raise RuntimeError("Reference compiler metadata differs")
    return tools,versions


def static_resources(raw,rows):
    keys={(n,rows,f,g) for n in (3,4) for f,g in ((0,0),(1,0),(1,1))}
    other=set()
    for line in raw.splitlines():
        heading=v9.RESOURCE_HEADER.match(line) or v9.SASS_HEADER.match(line)
        if heading:
            key=v9.key_from_symbol(heading.group(1))
            if key and key[0] in (3,4) and key[1]!=rows:
                other.add(key)
    if other:
        raise ValueError("Unexpected 3/4-column tile specialization: "+repr(sorted(other)))
    found=v9.parse_resources(raw.splitlines(),keys=keys)
    # Repeated identical records are allowed, distinct resource bodies are ambiguous.
    if any(len(candidates)!=1 for candidates in found.values()):
        raise ValueError("Ambiguous resource records")
    return [{"template":list(key),"variant":v9.label(key),"candidates":found[key]}
            for key in sorted(found)]


def resource_delta(reference,candidate):
    key=lambda row:(row["template"][0],*row["template"][2:])
    old={key(row):row for row in reference}
    new={key(row):row for row in candidate}
    if set(old)!=set(new) or len(old)!=6:
        raise ValueError("Expected six paired kernel variants")
    result=[]
    for k in sorted(old):
        a=old[k]["candidates"][0]["resources"]
        c=new[k]["candidates"][0]["resources"]
        result.append({"columns":k[0],"fusion":bool(k[1]),"gate":bool(k[2]),
                       "reference":{x:a[x] for x in ("REG","STACK","SHARED","LOCAL")},
                       "rows2":{x:c[x] for x in ("REG","STACK","SHARED","LOCAL")}})
    return result


def verify_dll_only(inventory,reference=None):
    if reference is None:
        reference=REFERENCE_RUNTIME
    if set(inventory)!=set(reference):
        raise ValueError("Candidate runtime inventory must have exactly the V11 files")
    changed={name for name in inventory if inventory[name]!=reference[name]}
    if changed!={DLL}:
        raise ValueError("Exactly the candidate CUDA DLL must differ; found "+repr(sorted(changed)))


def stage_runtime(reference,compiled_dll,target):
    require_local(target)
    target.mkdir(exist_ok=False)
    for file in sorted(REFERENCE_RUNTIME):
        source=compiled_dll if file==DLL else reference/file
        shutil.copy2(source,target/file)
    inventory=b.inventory(target)
    verify_dll_only(inventory)
    if inventory[DLL]!=build.fingerprint(compiled_dll):
        raise ValueError("Staged DLL differs from compiled candidate")
    return inventory


def validate_candidate(root,session):
    if not v9.V7.SESSION.fullmatch(session):
        raise ValueError("Invalid candidate session")
    out=root/"LocalData"/"Tuning"/session
    directory=root/"LocalData"/"BuildPrivate"/session/"runtime"
    require_local(out)
    require_local(directory)
    summary=read_json(out/"PerformanceSummary.json")
    completed=read_json(out/"Completed.json")
    expected={"schema":12,"kind":"cuda-rows2-build-v12","revision":build.REVISION,
              "reference_session":REFERENCE_SESSION,"evidence_commit":EVIDENCE_COMMIT,
              "patch":PATCH,"options":build.OPTIONS,"build_status":"PASS",
              "compiler_versions":REFERENCE_COMPILERS,"cuda_compile_commands":REFERENCE_CUDA_COMMAND_COUNT,
              "compile_commands_match":True,"production_changes":False,"deploy":False}
    if any(summary.get(k)!=v for k,v in expected.items()) or completed!={"schema":12,"complete":True,
                "kind":"cuda-rows2-build-v12","executed_binaries":False}:
        raise ValueError("Expected a completed V12 rows2 static build")
    inventory=b.inventory(directory)
    verify_dll_only(inventory)
    if summary["runtime_artifacts"]!=inventory or summary.get("reference_runtime")!=REFERENCE_RUNTIME:
        raise ValueError("Staged candidate binary hashes differ from completed report")
    return directory,summary


def render_build(summary):
    lines=["# V12 — PTQ1_0_PT_ROWS_34: 4 → 2", "",
           "Build/static audit only. No GPU execution. Candidate runtime differs from V11 only in ggml-cuda.dll.",
           "",f"Elapsed: {summary['seconds']:.1f} s; CUDA command count: {summary['cuda_compile_commands']}.",
           "", "| Columns | Fusion | Gate | REG: V11 → rows2 | STACK: V11 → rows2 |",
           "|---:|---|---|---:|---:|"]
    for row in summary["resource_delta"]:
        a,c=row["reference"],row["rows2"]
        lines.append(f"| {row['columns']} | {row['fusion']} | {row['gate']} | {a['REG']} → {c['REG']} | {a['STACK']} → {c['STACK']} |")
    lines+=["","Static resources do not prove spill traffic or a runtime speedup.",
            "No deployment; numeric and performance validation is a separate gate."]
    return "\n".join(lines)+"\n"


def build_candidate(a,settings,reference,variant=None):
    # Optional explicit, scoped variant configuration; V12 defaults stay unchanged.
    variant = variant or {}
    patch_source = variant.get("patch_header", patch_header)
    verify_source_patch = variant.get("verify_patch", verify_patch)
    audit_candidate = variant.get("static_resources", lambda raw: static_resources(raw, 2))
    render_candidate = variant.get("render_build", render_build)
    v9.check_dll(Path(a.install_root).resolve()/"Runtime"/DLL)
    if shutil.disk_usage(ROOT).free<15*1024**3:
        raise RuntimeError("At least 15 GiB free space required for isolated candidate build")
    env,removed=build.clean_environment(os.environ)
    if not env.get("INCLUDE") or not env.get("LIB") or env.get("VSCMD_ARG_TGT_ARCH")!="x64":
        raise RuntimeError("Open original Visual Studio x64 Developer PowerShell")
    ref_build=reference.parent
    ref_src=ref_build.parent/"src"
    for p in (ref_build,ref_src):
        require_local(p)
    pinned_file(ref_build/"CMakeCache.txt",REFERENCE_CACHE)
    pinned_file(ref_build/"compile_commands.json",REFERENCE_COMMANDS)
    tools,versions=verify_tools(env,ref_build)
    git=tools["git"]
    build.verify_source(ref_src,git,env)
    reference_commands=read_json(ref_build/"compile_commands.json")
    out=v4.session(ROOT/"LocalData"/"Tuning")
    private=ROOT/"LocalData"/"BuildPrivate"/out.name
    private.mkdir(parents=True,exist_ok=False)
    src,compiled=private/"src",private/"build"
    print(f"Build session: {out}\nPrivate build: {private}",flush=True)
    started=time.monotonic()
    manifest=dict(schema=12,kind="cuda-rows2-build-v12",revision=build.REVISION,
                  reference_session=REFERENCE_SESSION,evidence_session=EVIDENCE,evidence_commit=EVIDENCE_COMMIT,
                  patch=PATCH,options=build.OPTIONS,jobs=settings["jobs"],tool_versions=versions,
                  removed_environment_keys=removed,production_changes=False,deploy=False)
    manifest.update(variant.get("manifest", {}))
    build.save(out/"RunManifest.json",manifest)
    # Fetch no new remote data: use the already validated detached V11 source tree.
    # --no-local disables hardlink/object sharing with the reference repository.
    build.run([git,"-c","core.autocrlf=false","clone","--no-local","--no-checkout",ref_src,src],
              private/"git-clone.log",env,900)
    build.run([git,"-C",src,"config","core.autocrlf","false"],private/"git-config.log",env,60)
    build.run([git,"-C",src,"checkout","--detach",build.REVISION],private/"git-checkout.log",env,180)
    build.verify_source(src,git,env)
    fixed={**build.OPTIONS,"CMAKE_MAKE_PROGRAM":tools["ninja"],"CMAKE_C_COMPILER":tools["cl"],
           "CMAKE_CXX_COMPILER":tools["cl"],"CMAKE_CUDA_COMPILER":tools["nvcc"],
           "CMAKE_CUDA_HOST_COMPILER":tools["cl"],"CUDAToolkit_ROOT":str(Path(tools["nvcc"]).parent.parent)}
    print("Configuring identical clean SM86 Release; checking all CUDA commands...",flush=True)
    build.run([tools["cmake"],"-S",src,"-B",compiled,"-G","Ninja"]+
              [f"-D{k}={v}" for k,v in fixed.items()],private/"configure.log",env,900)
    build.check_cache((compiled/"CMakeCache.txt").read_text(encoding="utf-8"))
    if compiler_versions(compiled)!=REFERENCE_COMPILERS:
        raise ValueError("Candidate compiler versions differ from V11")
    count=audit_commands(reference_commands,ref_src,ref_build,read_json(compiled/"compile_commands.json"),src,compiled)
    # Configure from clean source to retain build metadata. Apply the pinned header change afterwards.
    patch_files=variant.get("patch_files", [HEADER])
    for filename in patch_files:
        path=src/filename
        path.write_bytes(variant["patch_file"](filename,path.read_bytes()) if "patch_file" in variant else patch_source(path.read_bytes()))
    verify_source_patch(src,git,env)
    (private/"source.diff").write_text(build.capture([git,"-C",src,"diff","HEAD","--",*patch_files],env)+"\n",encoding="utf-8")
    print(f"Building only ggml-cuda ({manifest['kind']}) with {a.jobs} jobs; see build.log...",flush=True)
    build.run([tools["cmake"],"--build",compiled,"--parallel",a.jobs,"--target","ggml-cuda"],
              private/"build.log",env,4*3600)
    verify_source_patch(src,git,env)
    build.check_cache((compiled/"CMakeCache.txt").read_text(encoding="utf-8"))
    audit_commands(reference_commands,ref_src,ref_build,read_json(compiled/"compile_commands.json"),src,compiled)
    if compiler_versions(compiled)!=REFERENCE_COMPILERS:
        raise ValueError("Compiler changed during build")
    dll=build.locate(compiled,DLL)
    print("Auditing native SM86 candidate symbols and resource usage...",flush=True)
    build.run([tools["cuobjdump"],"--list-elf",dll],private/"elf.txt",env,180)
    elf=build.check_elf((private/"elf.txt").read_text(encoding="utf-8"))
    if elf!=REFERENCE_ELF_COUNT:
        raise ValueError("Unexpected ELF image count")
    build.run([tools["cuobjdump"],"--gpu-architecture","sm_86","--dump-resource-usage",dll],
              private/"resources.txt",env,180)
    candidate_resources=audit_candidate((private/"resources.txt").read_text(encoding="utf-8"))
    ref_resources=static_resources((ref_build.parent/"resources.txt").read_text(encoding="utf-8"),4)
    # Compare against the published reference resource records, not just the local raw log.
    digest=hashlib.sha256(json.dumps(ref_resources,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    if digest!=REFERENCE_RESOURCES_SHA:
        raise ValueError("Reference resource records differ from V11 summary")
    inventory=stage_runtime(reference,dll,private/"runtime")
    verify_reference(ROOT)
    build.verify_source(ref_src,git,env)
    pinned_file(ref_build/"CMakeCache.txt",REFERENCE_CACHE)
    pinned_file(ref_build/"compile_commands.json",REFERENCE_COMMANDS)
    v9.check_dll(Path(a.install_root).resolve()/"Runtime"/DLL)
    summary=dict(manifest,seconds=time.monotonic()-started,compiler_versions=REFERENCE_COMPILERS,
                 cuda_compile_commands=count,compile_commands_match=True,elf_records=elf,
                 resource_delta=variant.get("resource_delta",resource_delta)(ref_resources,candidate_resources),variants=candidate_resources,
                 reference_runtime=REFERENCE_RUNTIME,runtime_artifacts=inventory,
                 cmake_cache_sha256=build.fingerprint(compiled/"CMakeCache.txt")["sha256"],
                 compile_commands_sha256=build.fingerprint(compiled/"compile_commands.json")["sha256"],
                 build_status="PASS",correctness_status="NOT_RUN",performance_status="NOT_RUN")
    build.save(out/"PerformanceSummary.json",summary)
    (out/"PerformanceSummary.md").write_text(render_candidate(summary),encoding="utf-8")
    build.save(out/"Completed.json",dict(schema=manifest["schema"],complete=True,kind=manifest["kind"],executed_binaries=False))
    print(render_candidate(summary),flush=True)
    print(f"Build complete: {out}\nCandidate runtime: {private/'runtime'}",flush=True)
    v5.publish(out,a.no_publish)
    return out.name


def validate_dependencies(modules):
    if modules["cuda_dependencies"]!=REFERENCE_CUDA:
        raise RuntimeError("Loaded CUDA libraries differ from the validated V11 toolkit")


def compare_backend(first,second):
    def signature(x):
        return collections.Counter((r["op"],tuple(r["shape"]),r["parameters"]) for r in x["cases"])
    if (first["status"]!=second["status"] or first["status"]!="PASS"
            or first["executed"]!=18 or second["executed"]!=18
            or signature(first)!=signature(second)):
        raise ValueError("Both runtimes must pass the same 18 V11 reference cases")


def evaluated(rows,settings):
    candidate_name=settings.get("candidate_runtime", "rows2")
    runtimes=("reference", candidate_name)
    groups=b.summarize(rows,settings,runtimes=runtimes)
    valid=all(g["paired_runs"]==settings["runs"] for g in groups)
    exact=valid and all(g["exact_output_matches"]==settings["runs"] for g in groups)
    vision_pass=all(r["QualityStatus"]=="PASS" for r in rows if r["Workload"]=="vision")
    pair_details=[]
    for g in groups:
        workload=g["workload"]
        for rnd in range(1,settings["runs"]+1):
            subset=[r for r in rows if r["Workload"]==workload and r["Run"]==rnd]
            if len(subset)!=2 or {r["Profile"] for r in subset}!=set(runtimes):
                continue
            a,c=[next(r for r in subset if r["Profile"]==name) for name in runtimes]
            comparable=(a["Status"]==c["Status"]=="OK" and
                        all(a[k]==c[k] for k in ("PromptTokens","ProcessedPromptTokens")))
            counts_match=all(a[k]==c[k] for k in ("Tokens","DraftTokens","AcceptedDraftTokens"))
            pair_details.append(dict(workload=workload,round=rnd,comparable=comparable,
                       exact_output=a["OutputSHA256"]==c["OutputSHA256"],
                       token_and_draft_counts_match=counts_match,
                       delta_pct=100*(c["Generation"]/a["Generation"]-1) if comparable else None,
                       wall_delta_pct=100*(c["Seconds"]/a["Seconds"]-1) if comparable else None,
                       reference_drafts=[a["AcceptedDraftTokens"],a["DraftTokens"]],
                       candidate_drafts=[c["AcceptedDraftTokens"],c["DraftTokens"]],
                       reference_output_sha256=a["OutputSHA256"],candidate_output_sha256=c["OutputSHA256"]))
    counts=valid and len(pair_details)==settings["runs"]*3 and all(p["token_and_draft_counts_match"] for p in pair_details)
    equivalent=valid and exact and counts and vision_pass
    for g in groups:
        a,c=g["reference"],g[candidate_name]
        g["energy_delta_pct"]=(100*(c["tokens_per_j"]/a["tokens_per_j"]-1)
                               if a and c and a["tokens_per_j"] and c["tokens_per_j"] else None)
    long=next(g for g in groups if g["workload"]=="long")
    # Screening thresholds only, not a statistical claim or permission to deploy.
    if not equivalent:
        decision="EQUIVALENCE_OR_QUALITY_FAILED"
    elif settings["runs"]<4:
        decision="SMOKE_ONLY"
    elif any(g["energy_delta_pct"] is None for g in groups):
        decision="INCOMPLETE_ENERGY_EVIDENCE"
    elif (long["paired_mean_delta_pct"]>=3 and
          all(p["delta_pct"]>0 for p in pair_details if p["workload"]=="long") and
          all(g["paired_mean_delta_pct"]>=-3 and g["energy_delta_pct"]>=-3 for g in groups)):
        decision="PROMISING_REPLICATE"
    else:
        decision="NO_CLEAR_IMPROVEMENT"
    return dict(comparisons=groups,pair_details=pair_details,all_pairs_valid=valid,all_exact_outputs=exact,
                token_and_draft_counts_match=counts,vision_all_pass=vision_pass,
                equivalence_pass=equivalent,decision=decision,deploy=False)


def render_comparison(summary):
    candidate_name=summary.get("candidate_runtime", "rows2")
    lines=[f"# V{summary['schema']} — reference vs {candidate_name}", "",
           f"Candidate: {summary['candidate_session']}; reference: {summary.get('reference_session', REFERENCE_SESSION)}.",
           f"Backend gates: reference {summary['backend']['reference']['executed']}/18, {candidate_name} {summary['backend'][candidate_name]['executed']}/18.",
           f"Draft={summary['flags']['--spec-draft-n-max']}, p-min={summary['flags']['--spec-draft-p-min']}, 100 W.",
           "", f"| Workload | Valid pairs | Reference t/s | {candidate_name} t/s | Paired mean delta | Energy delta | Exact outputs |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for g in summary["comparisons"]:
        a,c=g["reference"],g[candidate_name]
        fmt=lambda x:"—" if x is None else f"{x:+.2f}%"
        speed=(f"{a['mean_tps']:.2f} | {c['mean_tps']:.2f}" if a and c else "— | —")
        lines.append(f"| {g['workload']} | {g['paired_runs']}/{g['expected']} | {speed} | "
                     f"{fmt(g['paired_mean_delta_pct'])} | {fmt(g['energy_delta_pct'])} | {g['exact_output_matches']} |")
    lines+=["",f"Equivalence: {summary['equivalence_pass']}; screening decision: **{summary['decision']}**.",
            "All non-CUDA runtime binaries are byte-identical; loaded CUDA dependencies matched V11.",
            "Energy covers request wall time (including prompt evaluation); no imputation.",
            "Graph checks and end-to-end hashes are not a full model quality or kernel-dispatch proof.",
            "Four pairs, ≥3% long mean improvement, all long pairs positive, no >3% mean decode/energy regression, and exact equivalence are screening criteria only.",
            "No automatic deployment, firmware or hardware changes."]
    return "\n".join(lines)+"\n"


def run_comparison(a,settings,reference,candidate,build_summary,*,reference_inventory=None):
    # V22 can compare to a separately validated Gate34 runtime; all prior callers unchanged.
    if reference_inventory is None:
        reference_inventory=REFERENCE_RUNTIME
    gpu=v4.gpu_guard()
    if settings.get("expected_driver",gpu["driver"])!=gpu["driver"]:
        raise RuntimeError("GPU driver differs from experiment baseline")
    toolkit,nvcc_version=b.cuda_toolkit()
    pwsh=shutil.which("pwsh")
    if not pwsh:
        raise RuntimeError("PowerShell 7 required for owned-process module audit")
    models_dir=Path(a.install_root).resolve()/"Models"
    model=models_dir/"Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
    projector=models_dir/"Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf"
    models={p.name:build.fingerprint(p) for p in (model,projector)}
    if models!=REFERENCE_MODELS:
        raise RuntimeError("Model or projector differs from the V11 benchmark")
    v9.check_dll(Path(a.install_root).resolve()/"Runtime"/DLL)
    candidate_name=settings.get("candidate_runtime", "rows2")
    runtimes=("reference", candidate_name)
    dirs={"reference":reference,candidate_name:candidate}
    before={name:b.inventory(path) for name,path in dirs.items()}
    if before["reference"]!=reference_inventory:
        raise RuntimeError("Reference mismatch")
    verify_dll_only(before[candidate_name],reference_inventory)
    if before[candidate_name]!=build_summary["runtime_artifacts"]:
        raise RuntimeError("Candidate mismatch")
    # The build-only summary is a different session, including when -NoPublish is used.
    out=v4.session(ROOT/"LocalData"/"Tuning")
    private=ROOT/"LocalData"/"RuntimePrivate"/out.name
    private.mkdir(parents=True,exist_ok=False)
    print(f"Comparison session: {out}\nPrivate logs: {private}",flush=True)
    envs={name:b.runtime_env(path,toolkit,os.environ)[0] for name,path in dirs.items()}
    settings.update(gpu=gpu,model_artifacts=models,runtime_artifacts=before,nvcc_version=nvcc_version,
                    candidate_build_sha256=build_summary["runtime_artifacts"][DLL]["sha256"],
                    expected_cuda_dependencies=REFERENCE_CUDA,
                    removed_environment_keys=b.runtime_env(reference,toolkit,os.environ)[1])
    build.save(out/"RunManifest.json",settings)
    gates={}
    for name in runtimes:
        v4.require_free_port()
        b.temperature()
        where=private/name
        where.mkdir()
        print(f"Numerical reference gate: {name}",flush=True)
        gates[name]=b.backend_test(dirs[name],envs[name],where)
        b.temperature()
        build.save(out/"BackendSummary.json",gates)
    compare_backend(gates["reference"],gates[candidate_name])
    print("Both 18-case CUDA gates passed. Starting balanced A/B inference.",flush=True)
    rows,module_lists,dependency_cache=[],[],{}
    fixture=vision.load_fixture()
    for name,path in dirs.items():
        helptext=subprocess.check_output([str(path/"llama-server.exe"),"--help"],cwd=path,env=envs[name],
            stdin=subprocess.DEVNULL,stderr=subprocess.STDOUT,timeout=60).decode("utf-8",errors="replace")
        (private/(name+"-help.txt")).write_text(helptext,encoding="utf-8")
        for flag in (*settings["flags"],"--mmproj","--jinja","--alias"):
            if not v6.has_option(helptext,flag):
                raise RuntimeError(f"{name} does not advertise {flag}")
    for e in settings["schedule"]:
        v4.require_free_port()
        v4.gpu_guard()
        b.temperature()
        name=e["runtime"]
        directory=dirs[name]
        tag=f"{e['sequence']:02d}-{name}-{e['mode']}"
        args=[str(directory/"llama-server.exe"),"--host","127.0.0.1","--port",str(v4.PORT),
              "--model",str(model),"--alias","Bonsai-V11","--jinja"]
        if e["mode"]=="vision":
            args+=["--mmproj",str(projector)]
        args += [x for kv in settings["flags"].items() for x in kv]
        print(f"[{e['sequence']}/{len(settings['schedule'])}] {name}, {e['mode']}, round {e['round']}",flush=True)
        with (private/(tag+"-server.log")).open("wb") as stream:
            proc=subprocess.Popen(args,cwd=directory,env=envs[name],stdin=subprocess.DEVNULL,
                                  stdout=stream,stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            try:
                v5.wait_ready(proc)
                modules=b.loaded_modules(proc,pwsh,directory.resolve(),toolkit,private/(tag+"-modules.json"),dependency_cache)
                validate_dependencies(modules)
                module_lists.append({"sequence":e["sequence"],"runtime":name,**modules})
                b.temperature()
                warm=v4.request("completion",dict(prompt=v4.PROMPTS["short"],n_predict=128,
                                ignore_eos=True,stream=False,**settings["sampling"]))
                b.metrics(warm,"short",128,fixture[0]["expected"])
                for workload in e["workloads"]:
                    row=b.measured(e,workload,settings,fixture,out,private)
                    rows.append(row)
                    b.save_rows(out,rows)
                    print(f"  {workload}: {row['Generation']:.2f} t/s | {row['QualityStatus']} | {row['TokensPerJ']} tokens/J",flush=True)
                    v4.gpu_guard()
                    time.sleep(2)
            finally:
                v6.terminate_owned(proc)
        time.sleep(2)
    if any(build.fingerprint(Path(path))!=fingerprint for path,fingerprint in dependency_cache.items()):
        raise RuntimeError("Loaded CUDA dependency changed during experiment")
    if before!={name:b.inventory(path) for name,path in dirs.items()}:
        raise RuntimeError("Runtime binaries changed during experiment")
    if models!={p.name:build.fingerprint(p) for p in (model,projector)}:
        raise RuntimeError("Model artifacts changed during experiment")
    if len(rows)!=settings["requests"] or len(module_lists)!=len(settings["schedule"]):
        raise RuntimeError("Incomplete comparison")
    v9.check_dll(Path(a.install_root).resolve()/"Runtime"/DLL)
    summary=dict(settings,**evaluated(rows,settings),backend=gates,module_checks=module_lists,
                 runtime_artifacts_unchanged=True,models_unchanged=True,
                 static_resource_delta=build_summary["resource_delta"])
    build.save(out/"PerformanceSummary.json",summary)
    (out/"PerformanceSummary.md").write_text(render_comparison(summary),encoding="utf-8")
    build.save(out/"Completed.json",dict(schema=settings["schema"],complete=True,kind=settings["kind"],
                rows=len(rows),equivalence_pass=summary["equivalence_pass"],decision=summary["decision"],deploy=False))
    print(render_comparison(summary),flush=True)
    print(f"Completed: {out}",flush=True)
    v5.publish(out,a.no_publish)


def main(a):
    settings=plan(a.jobs,a.runs,a.draft,a.build_only,a.candidate_session)
    if a.plan_only:
        print(json.dumps(settings,indent=2))
        return
    if os.name!="nt":
        raise RuntimeError("V12 execution requires the Windows reference workstation")
    for d in (ROOT/"LocalData",ROOT/"LocalData"/"Tuning",ROOT/"LocalData"/"BuildPrivate",ROOT/"LocalData"/"RuntimePrivate"):
        require_local(d)
    v4.require_free_port()
    if not a.build_only:
        v4.gpu_guard()
        b.temperature()
    reference=verify_reference(ROOT)
    session=a.candidate_session or build_candidate(a,settings,reference)
    candidate,summary=validate_candidate(ROOT,session)
    if a.build_only:
        print(f"Build-only finished; resume with -CandidateSession '{session}'",flush=True)
        return
    settings["comparison"]["candidate_session"]=session
    run_comparison(a,settings["comparison"],reference,candidate,summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-root",default=str(v4.DEFAULT_ROOT))
    parser.add_argument("--jobs",type=int,default=2)
    parser.add_argument("--runs",type=int,default=4)
    parser.add_argument("--draft",type=int,default=2)
    parser.add_argument("--build-only",action="store_true")
    parser.add_argument("--candidate-session")
    parser.add_argument("--plan-only",action="store_true")
    parser.add_argument("--no-publish",action="store_true")
    main(parser.parse_args())
