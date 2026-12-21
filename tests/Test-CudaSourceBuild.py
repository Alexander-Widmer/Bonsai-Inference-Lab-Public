"""Offline tests for the V11 source build and static audit. No build tools or GPU."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v11", ROOT/"scripts"/"Build-CudaV11.py")
v11 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v11)
spec = importlib.util.spec_from_file_location("fixture", ROOT/"tests"/"Test-CudaBinaryAudit.py")
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


def cache_text():
    return "\n".join(f"{k}:STRING={v}" for k,v in {**v11.OPTIONS, "CMAKE_GENERATOR": "Ninja"}.items())


def command(arch="86", suffix=""):
    return {"file": "C:/isolated/ggml/src/ggml-cuda/mmvq.cu",
            "command": f"nvcc --generate-code=arch=compute_{arch},code=[sm_{arch}] {suffix}"}


class SourceBuildTests(unittest.TestCase):
    def test_plan_is_pinned_and_build_only(self):
        p = v11.plan(2)
        self.assertEqual(p["revision"], "ba8becbe83fc7026ead9775f9f9696b576f64417")
        self.assertEqual(len(p["source_blobs"]), 5)
        self.assertEqual(p["options"]["CMAKE_CUDA_ARCHITECTURES"], "86-real")
        self.assertIsNone(p["patch"])
        self.assertFalse(p["execute_binaries"] or p["gpu_workload"] or p["production_changes"] or p["deploy"])
        self.assertIn("test-backend-ops", p["targets"])
        for n in (0, 5):
            with self.assertRaises(ValueError):
                v11.plan(n)

    def test_cli_plan_has_no_tool_requirements(self):
        r = subprocess.run([sys.executable, str(ROOT/"scripts"/"Build-CudaV11.py"), "--plan-only"],
                           check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(r.stdout), v11.plan(2))

    def test_environment_isolated(self):
        original = {"Path":"x", "INCLUDE":"y", "LIB":"z", "CL":"flags",
                    "Nvcc_PREPEND_FLAGS":"flags", "GGML_CUDA":"OFF", "CMAKE_GENERATOR":"other",
                    "GIT_DIR":"elsewhere", "LLAMA_ARG_CTX_SIZE":"999", "CUDAARCHS":"89"}
        clean, removed = v11.clean_environment(original)
        self.assertEqual(clean, {"Path":"x", "INCLUDE":"y", "LIB":"z"})
        self.assertEqual(set(removed), set(original)-set(clean))
        self.assertIn("CL", original)

    def test_blob_hash(self):
        self.assertEqual(v11.git_blob(b"hello\n"), "ce013625030ba8dba906f756967f9e9ca394464a")
        self.assertNotEqual(v11.git_blob(b"hello\r\n"), v11.git_blob(b"hello\n"))

    def test_source_verification(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d)
            (src/"sample").write_bytes(b"hello\n")
            with patch.object(v11, "SOURCE_BLOBS", {"sample":v11.git_blob(b"hello\n")}):
                with patch.object(v11,"capture",side_effect=[v11.REVISION, ""]):
                    v11.verify_source(src, "git", {})
                with patch.object(v11,"capture",side_effect=["bad", ""]):
                    with self.assertRaisesRegex(ValueError, "revision"):
                        v11.verify_source(src, "git", {})
                with patch.object(v11,"capture",side_effect=[v11.REVISION, "M sample"]):
                    with self.assertRaisesRegex(ValueError, "not clean"):
                        v11.verify_source(src, "git", {})
                (src/"sample").write_bytes(b"changed")
                with patch.object(v11,"capture",side_effect=[v11.REVISION, ""]):
                    with self.assertRaisesRegex(ValueError, "blob differs"):
                        v11.verify_source(src, "git", {})

    def test_cache_requires_all_options(self):
        self.assertEqual(v11.check_cache(cache_text())["GGML_CUDA"], "ON")
        for bad in [cache_text().replace("86-real","89-real"),
                    cache_text().replace("GGML_CUDA:STRING=ON","GGML_CUDA:STRING=OFF"),
                    cache_text().replace("CMAKE_CUDA_FLAGS:STRING=-Xptxas=-v","")]:
            with self.assertRaises(ValueError):
                v11.check_cache(bad)

    def test_compile_command_guards(self):
        self.assertEqual(v11.check_compile_commands([command()]), 1)
        for bad in [[], [command("89")], [command(suffix="-DPTQ1_0_PT_ROWS_34=2")],
                    [command(suffix="--maxrregcount=128")], [command(suffix="-arch=sm_80")]]:
            with self.assertRaises(ValueError):
                v11.check_compile_commands(bad)

    def test_binary_arch_guard(self):
        self.assertEqual(v11.check_elf("ELF file 1: ggml-cuda.1.sm_86.cubin\n"), 1)
        for bad in ("", "ELF file 1: ggml-cuda.1.sm_89.cubin",
                    "ELF file 1: x.sm_86.cubin\nELF file 2: x.sm_80.cubin"):
            with self.assertRaises(ValueError):
                v11.check_elf(bad)

    def test_resource_audit(self):
        rows = v11.resource_rows(fixture.resources()+fixture.resources())
        self.assertEqual(len(rows),6)
        self.assertEqual(rows[0]["candidates"][0]["occurrences"],2)
        with self.assertRaises(ValueError):
            v11.resource_rows(fixture.resources("sm_80"))

    def test_locate_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"bin").mkdir()
            with self.assertRaises(ValueError):
                v11.locate(root,"a.dll")
            p = root/"bin"/"a.dll"
            p.write_bytes(b"a")
            self.assertEqual(v11.locate(root,"a.dll"), p)
            self.assertEqual(v11.fingerprint(p), {"bytes":1, "sha256":hashlib.sha256(b"a").hexdigest()})
            (root/"a.dll").write_bytes(b"a")
            with self.assertRaises(ValueError):
                v11.locate(root,"a.dll")


if __name__ == "__main__":
    unittest.main()
