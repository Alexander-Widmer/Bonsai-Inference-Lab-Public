"""V11: build-only, pinned SM86 source reference; never launches a GPU workload."""
import argparse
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
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v9 = load("v9", "Analyze-CudaBinaryV9.py")
v6 = load("v6", "Profile-CudaV6.py")
v4, v5 = v6.v4, v6.v5
ROOT = Path(__file__).resolve().parents[1]
SOURCE_URL = v9.SOURCE["repository"] + ".git"
REVISION = v9.REVISION
SOURCE_BLOBS = {
    "ggml/src/ggml-cuda/mmvq-ptq1_0.cuh": v9.SOURCE["blob_sha"],
    "ggml/src/ggml-cuda/mmvq.cu": "c38d961fcf8a0a426b5888e69aaa517a9ea8493f",
    "ggml/src/ggml-cuda/CMakeLists.txt": "bf3faed90a3d775299347a286e42ba3b2a1261f0",
    "CMakeLists.txt": "3206841051e6b5bfe9e8d2024ca5de7f8f80be4d",
    "ggml/CMakeLists.txt": "76ab89bb4a85348557bf8f0843af2359dd4d96d9",
}
OPTIONS = {
    "CMAKE_BUILD_TYPE": "Release", "CMAKE_CUDA_ARCHITECTURES": "86-real",
    "CMAKE_EXPORT_COMPILE_COMMANDS": "ON", "CMAKE_CUDA_FLAGS": "-Xptxas=-v",
    "BUILD_SHARED_LIBS": "ON", "GGML_BACKEND_DL": "ON",
    "GGML_CPU": "ON", "GGML_CPU_ALL_VARIANTS": "OFF", "GGML_NATIVE": "OFF",
    "GGML_CUDA": "ON", "GGML_CUDA_GRAPHS": "ON", "GGML_CUDA_FA": "ON",
    "GGML_CUDA_NCCL": "OFF", "GGML_CUDA_CCCL_VERSION": "",
    "LLAMA_USE_SYSTEM_GGML": "OFF",
    "LLAMA_BUILD_COMMON": "ON", "LLAMA_BUILD_TOOLS": "ON", "LLAMA_BUILD_SERVER": "ON",
    "LLAMA_BUILD_TESTS": "ON", "LLAMA_BUILD_EXAMPLES": "OFF", "LLAMA_BUILD_APP": "OFF",
    "LLAMA_BUILD_UI": "OFF", "LLAMA_USE_PREBUILT_UI": "OFF", "LLAMA_OPENSSL": "OFF",
    "LLAMA_CONNECT": "OFF", "LLAMA_LLGUIDANCE": "OFF",
    "FETCHCONTENT_FULLY_DISCONNECTED": "ON",
}
TARGETS = ["ggml-cuda", "ggml-cpu", "llama-server", "test-backend-ops"]
TOOLS = ["git", "cmake", "ninja", "cl", "nvcc", "cuobjdump"]
EVIDENCE = ["2026-12-17_20-56-56", "2026-12-17_21-47-55",
            "2026-12-17_21-52-49", "2026-12-17_21-54-21"]


def plan(jobs):
    if not 1 <= jobs <= 4:
        raise ValueError("Use 1–4 parallel jobs; default 2 to limit host load")
    return {"schema": 11, "kind": "cuda-source-reference-v11", "source_url": SOURCE_URL,
            "revision": REVISION, "source_blobs": SOURCE_BLOBS, "evidence_sessions": EVIDENCE,
            "generator": "Ninja", "options": OPTIONS, "targets": TARGETS, "jobs": jobs,
            "patch": None, "execute_binaries": False, "gpu_workload": False,
            "production_changes": False, "deploy": False}


def clean_environment(env):
    exact = {"CL", "_CL_", "LINK", "_LINK_", "CC", "CXX", "CFLAGS", "CXXFLAGS",
             "CPPFLAGS", "LDFLAGS", "CUDAFLAGS", "CUDACXX", "CUDAHOSTCXX", "CUDAARCHS",
             "CUDA_VISIBLE_DEVICES", "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE",
             "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES",
             "GIT_COMMON_DIR", "GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS"}
    prefixes = ("GGML_", "LLAMA_", "CMAKE_", "NVCC_", "PTQ1_0_", "GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
    removed = sorted(k for k in env if k.upper() in exact or k.upper().startswith(prefixes))
    return {k: v for k, v in env.items() if k not in removed}, removed


def git_blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def capture(args, env, timeout=60):
    return subprocess.check_output([str(x) for x in args], env=env,
                                   stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                                   timeout=timeout).decode("utf-8", errors="replace").strip()


def run(args, log, env, timeout):
    v6.run_logged([str(x) for x in args], log, env, timeout)


def verify_source(src, git, env):
    base = [git, "-C", src]
    if capture(base + ["rev-parse", "HEAD"], env) != REVISION:
        raise ValueError("Source revision mismatch")
    if capture(base + ["status", "--porcelain", "--untracked-files=all"], env):
        raise ValueError("Source checkout is not clean")
    for path, expected in SOURCE_BLOBS.items():
        if git_blob((src/path).read_bytes()) != expected:
            raise ValueError("Source blob differs: " + path)


def check_cache(text):
    values = {}
    for line in text.splitlines():
        if line and not line.startswith(("//", "#")) and ":" in line and "=" in line:
            entry, value = line.split("=", 1)
            values[entry.split(":", 1)[0]] = value
    for key, expected in {**OPTIONS, "CMAKE_GENERATOR": "Ninja"}.items():
        if values.get(key) != expected:
            raise ValueError(f"CMake cache mismatch: {key} (expected {expected!r}, got {values.get(key)!r})")
    return values


def check_compile_commands(rows):
    cuda = [r for r in rows if str(r.get("file", "")).replace("\\", "/").endswith(".cu")]
    if not cuda or not any(str(r.get("file", "")).replace("\\", "/").endswith("/mmvq.cu") for r in cuda):
        raise ValueError("No PTQ CUDA compilation commands")
    for row in cuda:
        command = row.get("command") or " ".join(row.get("arguments", []))
        architectures = set(re.findall(r"\b(?:sm|compute)_\d+[a-z]?\b", command))
        if architectures != {"sm_86", "compute_86"}:
            raise ValueError("Unexpected CUDA compilation architecture")
        if re.search(r"PTQ1_0_PT_(?:ROWS|MINB)_|--maxrregcount|-maxrregcount", command):
            raise ValueError("Reference build must not override PTQ tile or register settings")
    return len(cuda)


def check_elf(text):
    # cuobjdump --list-elf lists cubin filenames; require an observed SM86 and no other architecture.
    arch = set(re.findall(r"\bsm_\d+[a-z]?\b", text))
    if arch != {"sm_86"}:
        raise ValueError("Expected exclusively SM86 ELF images, got " + repr(sorted(arch)))
    count = len(re.findall(r"(?m)^\s*ELF file\s+\d+:", text))
    if not count:
        raise ValueError("No enumerated ELF records")
    return count


def resource_rows(text):
    selected = v9.parse_resources(text.splitlines())
    return [{"variant": v9.label(k), "template": list(k),
             "candidates": selected[k]} for k in sorted(selected)]


def fingerprint(path):
    return {"bytes": path.stat().st_size, "sha256": v9.V7.sha(path)}


def locate(build, name):
    matches = list(build.rglob(name))
    if len(matches) != 1 or not matches[0].is_file():
        raise ValueError(f"Expected one build artifact named {name}, got {len(matches)}")
    return matches[0]


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def render(summary):
    lines = ["# V11 — isolated SM86 source reference", "",
             "Build and static audit only. No model loading, profiling or performance measurement.", "",
             f"Source: `{summary['revision']}`; elapsed build pipeline: {summary['seconds']:.1f} s.",
             "", "| Variant | REG | Stack bytes | Observations |",
             "|---|---:|---:|---:|"]
    for row in summary["variants"]:
        for candidate in row["candidates"]:
            r = candidate["resources"]
            lines.append(f"| {row['variant']} | {r['REG']} | {r['STACK']} | {candidate['occurrences']} |")
    lines += ["", "Different toolchain and build configuration: not a bit-identical reconstruction.",
              "Static stack allocation is not proof of actual register spill traffic.",
              "No deployment; runtime correctness and speed are untested."]
    return "\n".join(lines) + "\n"


def main(a):
    settings = plan(a.jobs)
    if a.plan_only:
        print(json.dumps(settings, indent=2))
        return
    if os.name != "nt":
        raise RuntimeError("Actual V11 build requires the Windows x64 Developer PowerShell")
    v4.require_free_port()
    env, removed = clean_environment(os.environ)
    tools = {name: shutil.which(name, path=env.get("PATH")) for name in TOOLS}
    if any(path is None for path in tools.values()):
        raise RuntimeError("Missing build tools: " + ", ".join(k for k, v in tools.items() if not v))
    if not env.get("INCLUDE") or not env.get("LIB") or env.get("VSCMD_ARG_TGT_ARCH") != "x64":
        raise RuntimeError("Open the x64 Visual Studio Developer PowerShell first")
    production = Path(a.install_root).resolve()/"Runtime"/"ggml-cuda.dll"
    v9.check_dll(production)
    if shutil.disk_usage(ROOT).free < 15 * 1024**3:
        raise RuntimeError("At least 15 GiB free space required for the isolated build")
    private_root = ROOT/"LocalData"/"BuildPrivate"
    public_root = ROOT/"LocalData"/"Tuning"
    # Reject redirected output directories; build artifacts must stay in LocalData.
    for directory in (ROOT/"LocalData", private_root, public_root):
        if directory.resolve() != directory:
            raise RuntimeError("Redirected LocalData directory; refusing build")
    out = v4.session(public_root)
    private = private_root/out.name
    private.mkdir(parents=True, exist_ok=False)
    src, build = private/"src", private/"build"
    src.mkdir()
    print(f"Session: {out}\nPrivate build: {private}", flush=True)
    started = time.monotonic()
    git = tools["git"]
    versions = {name: capture([tools[name], "--version"], env)[:2000]
                for name in ("git", "cmake", "ninja", "nvcc", "cuobjdump")}
    save(out/"RunManifest.json", {**settings, "tool_versions": versions,
                                 "removed_env_names": removed, "production_dll": v9.EXPECTED_DLL})
    print("Fetching the exact, unmodified PrismML source...", flush=True)
    run([git, "init", src], private/"git-init.log", env, 60)
    run([git, "-C", src, "config", "core.autocrlf", "false"], private/"git-config.log", env, 60)
    run([git, "-C", src, "-c", "protocol.version=2", "fetch", "--depth=1", "--no-tags",
         SOURCE_URL, REVISION], private/"git-fetch.log", env, 900)
    run([git, "-C", src, "checkout", "--detach", "FETCH_HEAD"], private/"git-checkout.log", env, 180)
    verify_source(src, git, env)
    print("Configuring Ninja Release, SM86 only...", flush=True)
    fixed = {**OPTIONS, "CMAKE_MAKE_PROGRAM": tools["ninja"], "CMAKE_C_COMPILER": tools["cl"],
             "CMAKE_CXX_COMPILER": tools["cl"], "CMAKE_CUDA_COMPILER": tools["nvcc"],
             "CMAKE_CUDA_HOST_COMPILER": tools["cl"],
             "CUDAToolkit_ROOT": str(Path(tools["nvcc"]).parent.parent)}
    run([tools["cmake"], "-S", src, "-B", build, "-G", "Ninja"] +
        [f"-D{k}={v}" for k, v in fixed.items()], private/"configure.log", env, 900)
    check_cache((build/"CMakeCache.txt").read_text(encoding="utf-8"))
    commands = json.loads((build/"compile_commands.json").read_text(encoding="utf-8"))
    cuda_count = check_compile_commands(commands)
    print(f"Building {len(TARGETS)} targets with {a.jobs} parallel jobs; see build.log...", flush=True)
    run([tools["cmake"], "--build", build, "--parallel", a.jobs, "--target", *TARGETS],
        private/"build.log", env, 4 * 3600)
    verify_source(src, git, env)
    artifacts = {name: locate(build, name) for name in
                 ("ggml-cuda.dll", "ggml-cpu.dll", "llama-server.exe", "test-backend-ops.exe")}
    cuda = artifacts["ggml-cuda.dll"]
    print("Auditing the new DLL without loading it...", flush=True)
    run([tools["cuobjdump"], "--list-elf", cuda], private/"elf.txt", env, 180)
    count = check_elf((private/"elf.txt").read_text(encoding="utf-8", errors="strict"))
    run([tools["cuobjdump"], "--gpu-architecture", "sm_86", "--dump-resource-usage", cuda],
        private/"resources.txt", env, 180)
    variants = resource_rows((private/"resources.txt").read_text(encoding="utf-8", errors="strict"))
    v9.check_dll(production)
    compiler_files = {}
    for name in ("CMakeCXXCompiler.cmake", "CMakeCUDACompiler.cmake"):
        matches = list((build/"CMakeFiles").rglob(name))
        if len(matches) != 1:
            raise ValueError("Unable to identify configured compiler: " + name)
        content = matches[0].read_text(encoding="utf-8")
        kind = "CXX" if "CXX" in name else "CUDA"
        match = re.search(r'set\(CMAKE_' + kind + r'_COMPILER_VERSION "([^"]+)"\)', content)
        if not match:
            raise ValueError("Compiler version missing: " + name)
        compiler_files[kind] = match.group(1)
    summary = {**settings, "seconds": time.monotonic()-started, "tool_versions": versions,
               "compiler_versions": compiler_files, "cuda_compile_commands": cuda_count,
               "elf_records": count, "variants": variants,
               "artifacts": {name: fingerprint(path) for name, path in artifacts.items()},
               "production_dll_unchanged": True, "correctness_status": "NOT_RUN",
               "performance_status": "NOT_RUN", "build_status": "PASS",
               "cmake_cache_sha256": fingerprint(build/"CMakeCache.txt")["sha256"],
               "compile_commands_sha256": fingerprint(build/"compile_commands.json")["sha256"]}
    save(out/"PerformanceSummary.json", summary)
    (out/"PerformanceSummary.md").write_text(render(summary), encoding="utf-8")
    save(out/"Completed.json", {"complete": True, "schema": 11, "tool": "offline-build",
                               "profiled": False, "executed_binaries": False})
    print(f"Completed: {out}\nIsolated binaries: {artifacts['llama-server.exe'].parent}", flush=True)
    v5.publish(out, a.no_publish)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-root", default=r"C:\LocalAI\Bonsai27B")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--no-publish", action="store_true")
    main(parser.parse_args())
