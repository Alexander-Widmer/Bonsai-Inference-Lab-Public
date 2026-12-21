"""V28 isolated bias-only PTQ graph microbenchmark; dispatch verification pending."""
import argparse, importlib.util, json, os, re, shutil, subprocess, statistics
from pathlib import Path
spec=importlib.util.spec_from_file_location("build",Path(__file__).with_name("Build-CudaV11.py"))
b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
ROOT=b.ROOT
SESSIONS={"gate34":"2026-12-18_12-21-36","rows2":"2026-12-17_23-58-52"}
DLL={"gate34":"a7d3b945f1fcd35ca5be905bba9c9838d2fed833a08535247fa7b4e60350516b","rows2":"ddd1856fbee9beac709535dac635c7fef4d556f5afb36bc30f43d5d77c3aa751"}
CASES=(6144,17408)
def patch_source(raw):
    case=b"\n    for (int64_t k : {6144, 17408}) {\n        test_cases.emplace_back(new test_mul_mat_vec_fusion(GGML_TYPE_PTQ1_0, GGML_GLU_OP_SWIGLU, 3, 5120, k, false, 1, 1, false, true, false, false, {1, 1}));\n    }\n"
    for name in (b"make_test_cases_eval",b"make_test_cases_perf"):
        # Insert immediately after the local vector declaration.
        pattern=rb"("+name+rb"\(\)\s*\{\s*std::vector<std::unique_ptr<test_case>> test_cases;)"
        raw,n=re.subn(pattern,lambda m:m[0]+case,raw)
        if n!=1: raise ValueError("Unexpected upstream test factory: "+str(name))
    return raw
def main(a):
    plan=dict(schema=28,kind="control3-microbenchmark",sessions=SESSIONS,dimensions=[[3,5120,k] for k in CASES],production_changes=False,dispatch_verified=False)
    if a.plan_only:
        print(json.dumps(plan,indent=2));return
    env,_=b.clean_environment(os.environ)
    tools={n:shutil.which(n,path=env.get("PATH")) for n in b.TOOLS}
    if not all(tools.values()) or env.get("VSCMD_ARG_TGT_ARCH")!="x64": raise RuntimeError("Missing x64 build tools")
    if shutil.disk_usage(ROOT).free<15*1024**3: raise RuntimeError("Need 15 GiB free")
    production=Path(a.install_root)/"Runtime"/"ggml-cuda.dll"
    b.v9.check_dll(production)
    for p in (ROOT/"LocalData",ROOT/"LocalData"/"BuildPrivate",ROOT/"LocalData"/"Tuning"):
        if p.resolve()!=p: raise RuntimeError("Redirected LocalData")
    out=b.v4.session(ROOT/"LocalData"/"Tuning")
    private=ROOT/"LocalData"/"BuildPrivate"/out.name
    private.mkdir(parents=True)
    if a.reuse_session:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}",a.reuse_session): raise ValueError("Invalid session")
        previous=ROOT/"LocalData"/"BuildPrivate"/a.reuse_session
        if previous.resolve()!=previous: raise RuntimeError("Redirected previous session")
        original=ROOT/"LocalData"/"BuildPrivate"/"2026-12-17_22-31-12"/"src"
        git=tools["git"]
        raw=subprocess.check_output([git,"-C",str(original),"show",b.REVISION+":tests/test-backend-ops.cpp"],env=env)
        if (previous/"src"/"tests"/"test-backend-ops.cpp").read_bytes()!=patch_source(raw): raise RuntimeError("Previous test source mismatch")
        exe=b.locate(previous/"build","test-backend-ops.exe")
        dirs={}
        for name,session in SESSIONS.items():
            source=ROOT/"LocalData"/"BuildPrivate"/session/"runtime"
            if b.fingerprint(source/"ggml-cuda.dll")["sha256"]!=DLL[name]: raise RuntimeError("Unexpected CUDA DLL")
            target=private/name
            shutil.copytree(source,target)
            shutil.copy2(exe,target/exe.name)
            dirs[name]=target
        b.save(out/"RunManifest.json",dict(plan,reused_session=a.reuse_session,test_exe=b.fingerprint(exe)))
    else:
        src=private/"src"; build=private/"build"
        b.save(out/"RunManifest.json",plan)
        git=tools["git"]
        original=ROOT/"LocalData"/"BuildPrivate"/"2026-12-17_22-31-12"/"src"
        b.run([git,"clone","--no-local","--no-checkout",original,src],private/"clone.log",env,900)
        b.run([git,"-C",src,"config","core.autocrlf","false"],private/"config.log",env,60)
        b.run([git,"-C",src,"checkout","--detach",b.REVISION],private/"checkout.log",env,180)
        b.verify_source(src,git,env)
        p=src/"tests"/"test-backend-ops.cpp"
        p.write_bytes(patch_source(p.read_bytes()))
        fixed={**b.OPTIONS,"CMAKE_MAKE_PROGRAM":tools["ninja"],"CMAKE_C_COMPILER":tools["cl"],"CMAKE_CXX_COMPILER":tools["cl"],"CMAKE_CUDA_COMPILER":tools["nvcc"],"CMAKE_CUDA_HOST_COMPILER":tools["cl"],"CUDAToolkit_ROOT":str(Path(tools["nvcc"]).parent.parent)}
        b.run([tools["cmake"],"-S",src,"-B",build,"-G","Ninja"]+[f"-D{k}={v}" for k,v in fixed.items()],private/"configure.log",env,900)
        b.check_cache((build/"CMakeCache.txt").read_text(encoding="utf-8"))
        b.run([tools["cmake"],"--build",build,"--parallel",a.jobs,"--target","test-backend-ops"],private/"build.log",env,14400)
        exe=b.locate(build,"test-backend-ops.exe")
        dirs={}
        for name,session in SESSIONS.items():
            source=ROOT/"LocalData"/"BuildPrivate"/session/"runtime"
            if b.fingerprint(source/"ggml-cuda.dll")["sha256"]!=DLL[name]: raise RuntimeError("Unexpected CUDA DLL")
            target=private/name
            shutil.copytree(source,target)
            shutil.copy2(exe,target/exe.name)
            dirs[name]=target
    def gpu():
        line=subprocess.check_output(["nvidia-smi","--query-gpu=name,power.limit,temperature.gpu","--format=csv,noheader,nounits"],text=True).strip()
        name,cap,temp=map(str.strip,line.split(","))
        if "3060 Ti" not in name or abs(float(cap)-100)>0.1 or float(temp)>=80: raise RuntimeError("GPU guard failed")
    rows=[]
    for mode in ("test","perf"):
        for index,name in enumerate(("gate34","rows2") if mode=="test" else ("gate34","rows2","rows2","gate34")):
            for k in CASES:
                gpu()
                target=dirs[name]
                params=rf"type=ptq1_0,glu_op=2,m=3,n=5120,k={k},.*with_bias=1,with_gate=0,"
                log=private/f"{mode}-{index}-{name}-{k}.log"
                with log.open("w",encoding="utf-8") as f:
                    subprocess.run([str(target/exe.name),mode,"-b","CUDA0","-o","MUL_MAT_VEC_FUSION","-p",params],cwd=target,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=600,check=True)
                raw=re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", log.read_text(encoding="utf-8",errors="replace"))
                lines=[x for x in raw.splitlines() if "MUL_MAT_VEC_FUSION(" in x and f"k={k}," in x and "with_bias=1,with_gate=0," in x]
                if len(lines)!=1: raise RuntimeError("Expected exactly one selected case: "+str(log))
                if mode=="test":
                    if not re.search(r"\bOK\s*$",lines[0]): raise RuntimeError("CPU comparison not confirmed: "+lines[0])
                else:
                    m=re.search(r"(\d+)\s+runs\s+-\s+([\d.]+)\s+us/run",lines[0])
                    if not m or int(m[1])<1 or float(m[2])<=0: raise RuntimeError("Invalid perf output")
                    rows.append(dict(runtime=name,k=k,runs=int(m[1]),us=float(m[2])))
                gpu()
    b.v9.check_dll(production)
    summary=dict(plan,rows=rows,backend_status="PASS",decision="GRAPH_TIMING_ONLY_DISPATCH_UNVERIFIED")
    b.save(out/"PerformanceSummary.json",summary)
    (out/"PerformanceSummary.md").write_text("# V28 synthetic graph timings\n\nDispatch not verified; no native throughput claim.\n\n"+ "\n".join(f"- {r['runtime']} K={r['k']}: {r['us']} us/run" for r in rows)+"\n",encoding="utf-8")
    b.save(out/"Completed.json",dict(complete=True,schema=28,decision=summary["decision"]))
    b.v5.publish(out,a.no_publish)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--install-root",default=r"C:\LocalAI\Bonsai27B")
    p.add_argument("--jobs",type=int,choices=range(1,5),default=2)
    p.add_argument("--reuse-session")
    p.add_argument("--plan-only",action="store_true")
    p.add_argument("--no-publish",action="store_true")
    main(p.parse_args())
