"""CPU-only checks. Pass a pristine pinned llama.cpp directory to check both blobs."""
from collections import Counter
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest

v = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/Experiment-CudaV33.py"))
source = Path(sys.argv.pop(1)) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else None


class Gate3(unittest.TestCase):
    def test_schedule(self):
        plan = v["plan"]()
        comparison = plan["comparison"]
        self.assertIn((3, 17408, 5120), v["b"].GATES)
        self.assertEqual(comparison["power_limit_w"], 100)
        self.assertEqual(comparison["reference_session"], "2026-12-18_12-21-36")
        counts = Counter((entry["runtime"], workload) for entry in comparison["schedule"]
                         for workload in entry["workloads"])
        self.assertEqual(counts, {(runtime, task): 4 for runtime in ("reference", v["VARIANT"])
                                  for task in ("short", "long", "vision")})
        self.assertFalse(v["plan"](build_only=True)["comparison"])
        self.assertEqual(v["plan"](runs=2)["comparison"]["schema"], 33)

    @unittest.skipUnless(source, "supply pristine upstream root")
    def test_sources(self):
        for name, digest in v["PATCHED"].items():
            data = (source / name).read_bytes()
            patched = v["patch_file"](name, data)
            self.assertEqual(v["build"].git_blob(patched), digest)
            with self.assertRaises(ValueError):
                v["patch_file"](name, patched)
            if name == v["HEADER"]:
                gate = v["v14"].patch_file("gate34", name, data)
                for old, new in reversed(v["EDITS"]):
                    self.assertEqual(patched.count(new), 1)
                    patched = patched.replace(new, old, 1)
                self.assertEqual(patched, gate)

    @unittest.skipUnless(source and shutil.which("g++"), "requires upstream source and g++")
    def test_geometry(self):
        h = v["HEADER"]
        data = (source / h).read_bytes()
        baseline = v["v14"].patch_file("gate34", h, data)
        candidate = v["patch_file"](h, data)

        def functions(blob):
            code = blob.decode()
            result = ""
            for name in ("int ptq1_0_pt_rows_per_cta", "size_t ptq1_0_pt_smem_bytes"):
                start = code.index("static __host__ " + name)
                result += code[start:code.index("\n}", start)+2] + "\n"
            return result

        code = """
#include <stddef.h>
#include <cassert>
#define __host__
#define GGML_UNUSED(x) (void)(x)
"""
        for line in data.decode().splitlines():
            if line.startswith(("#define PTQ1_0_PT_THREADS ", "#define PTQ1_0_PT_MAX_ROWS ",
                                "#define PTQ1_0_PT_SMEM_FLOATS ")):
                code += line + "\n"
        code += "namespace ref {\n" + functions(baseline) + "}\n" + functions(candidate)
        code += """
int main() {
    for (int k = 1; k <= 160; ++k)
    for (int c = 1; c <= 8; ++c)
    for (int n = 17407; n <= 17409; ++n)
    for (int r = 1; r <= 4; r *= 2) {
        int a = ref::ptq1_0_pt_rows_per_cta(k,c,n,r);
        int b = ptq1_0_pt_rows_per_cta(k,c,n,r);
        bool gate = c == 3 && r == 2;
        size_t x = ref::ptq1_0_pt_smem_bytes(k,c,n,r,gate);
        size_t y = ptq1_0_pt_smem_bytes(k,c,n,r,gate);
        if (k == 40 && c == 3 && n == 17408 && r == 2) {
            assert(a == 6 && b == 12 && x == 5904 && y == 11808);
            assert((n+a-1)/a == 2902 && (n+b-1)/b == 1451);
            assert(n % b == 8);
            int next = 0;
            for (int first = 0; first < n; first += b) {
                for (int i = 0; i < b; ++i) {
                    if (first+i < n) {
                        assert(first+i == next);
                        ++next;
                    }
                }
            }
            assert(next == n);
        } else {
            assert(a == b && x == y);
        }
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "check.exe"
            subprocess.run(["g++", "-std=c++17", "-x", "c++", "-", "-o", exe],
                           text=True, input=code, check=True)
            subprocess.run([exe], check=True)


if __name__ == "__main__":
    unittest.main()
