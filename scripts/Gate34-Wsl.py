"""Build, validate and serve the pinned Gate34 kernel on WSL2. No Windows deployment."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys

spec = importlib.util.spec_from_file_location("v15", Path(__file__).with_name("Experiment-EfficiencyV15.py"))
v15 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v15)
v14, build, backend = v15.v14, v15.build, v15.b
HOME = Path.home()/".local"/"share"/"bonsai-gate34"
SRC = HOME/"source"
OUT = HOME/"build"
BIN = OUT/"bin"
KEY = HOME/"api.key"
PASS = HOME/"validation.json"
MODELS = v15.v12.REFERENCE_MODELS
OPTIONS = dict(build.OPTIONS, CMAKE_BUILD_RPATH_USE_ORIGIN="ON")
FLAGS = {**v15.flags("draft2"), "--ubatch-size":"512"}


def plan():
    return dict(repo=build.SOURCE_URL, revision=build.REVISION, patch=v14.PATCHED["gate34"],
                options=OPTIONS, targets=build.TARGETS, flags=FLAGS, endpoint="http://127.0.0.1:18080",
                models=list(MODELS), windows_deployment=False)


def patch(src):
    # Verify both inputs before writing either file.
    changed = {name:v14.patch_file("gate34", name, (src/name).read_bytes())
               for name in (v14.HEADER, v14.DISPATCH)}
    for name,content in changed.items():
        (src/name).write_bytes(content)


def prepare():
    if not SRC.exists():
        SRC.mkdir()
        def git(*args):
            subprocess.run(["git","-C",SRC,*args],check=True)
        git("init")
        git("config","core.autocrlf","false")
        git("fetch","--depth=1",build.SOURCE_URL,build.REVISION)
        git("checkout","--detach",build.REVISION)
    if build.capture(["git","-C",SRC,"rev-parse","HEAD"],os.environ)!=build.REVISION:
        raise ValueError("Unexpected source revision")
    if not build.capture(["git","-C",SRC,"status","--porcelain"],os.environ):
        patch(SRC)
    v14.verify_patch("gate34",SRC,"git",os.environ)


def artifacts():
    files = [BIN/"llama-server",BIN/"test-backend-ops",*sorted(BIN.glob("*.so*"))]
    if not any("ggml-cuda" in f.name for f in files):
        raise RuntimeError("Missing CUDA backend")
    return {f.name:build.fingerprint(f) for f in files if not f.is_symlink()}


def validate():
    PASS.unlink(missing_ok=True)
    v14.verify_patch("gate34",SRC,"git",os.environ)
    inventory = artifacts()
    log = HOME/"backend.log"
    with log.open("wb") as stream:
        subprocess.run([BIN/"test-backend-ops",*backend.BACKEND_ARGS],cwd=BIN,stdout=stream,
                       stderr=subprocess.STDOUT,check=True,timeout=1200)
    result = backend.parse_backend(log.read_text(errors="replace"))
    if result["executed"]!=18:
        raise ValueError("Expected 18 executed CUDA tests")
    PASS.write_text(json.dumps(dict(plan=plan(),artifacts=inventory,backend=result),indent=2))
    print("18 CUDA checks passed. Model performance remains unmeasured.")


def server_args(models):
    model, projector = [models/name for name in MODELS]
    return [str(BIN/"llama-server"),"--model",str(model),"--mmproj",str(projector),
            "--host","127.0.0.1","--port","18080","--no-webui","--api-key-file",str(KEY),
            "--alias","Bonsai-2.5-27B-MTP-Vision","--jinja","--temp","0",
            *[item for pair in FLAGS.items() for item in pair]]


def serve(models):
    result = json.loads(PASS.read_text())
    if result["plan"]!=plan() or result["artifacts"]!=artifacts() or result["backend"]["executed"]!=18:
        raise ValueError("Run validate again before serving")
    for name,expected in MODELS.items():
        if build.fingerprint(models/name)!=expected:
            raise ValueError("Unexpected model: "+name)
    if not KEY.exists():
        with KEY.open("x") as f:
            f.write(secrets.token_urlsafe(36)+"\n")
    if KEY.is_symlink() or KEY.stat().st_mode & 0o077 or not KEY.read_text().strip():
        raise ValueError("Invalid local API key file or permissions")
    os.chdir(BIN)
    args = server_args(models)
    os.execv(args[0],args)


def main(a):
    if a.action=="plan":
        print(json.dumps(plan(),indent=2))
        return
    if sys.platform!="linux" or "microsoft" not in os.uname().release.lower() or not Path("/dev/dxg").exists():
        raise RuntimeError("Use WSL2 with GPU support")
    if os.geteuid()==0 or str(HOME).startswith("/mnt/"):
        raise RuntimeError("Use a non-root Linux account with a Linux home directory")
    os.umask(0o077)
    HOME.mkdir(parents=True,exist_ok=True)
    os.environ.pop("LLAMA_MTP_CHAIN",None)
    for k in list(os.environ):
        if k.startswith(("LLAMA_ARG_","GGML_")):
            del os.environ[k]
    os.environ["LD_LIBRARY_PATH"]=str(BIN)+":/usr/lib/wsl/lib:/usr/local/cuda/lib64"
    if a.action=="build":
        for tool in ("git","cmake","ninja","nvcc","g++"):
            if not shutil.which(tool):
                raise RuntimeError("Missing tool on PATH: "+tool)
        PASS.unlink(missing_ok=True)
        prepare()
        subprocess.run(["cmake","-S",SRC,"-B",OUT,"-G","Ninja",
                        *[f"-D{k}={v}" for k,v in OPTIONS.items()]],check=True)
        subprocess.run(["cmake","--build",OUT,"--parallel",str(a.jobs),"--target",*build.TARGETS],check=True)
        validate()
    elif a.action=="validate":
        validate()
    else:
        serve(a.models.resolve())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","build","validate","serve"))
    parser.add_argument("--models",type=Path,default=HOME/"models")
    parser.add_argument("--jobs",type=int,choices=range(1,5),default=2)
    main(parser.parse_args())
