"""CPU-only checks. Pass a pristine pinned llama.cpp directory to check both blobs."""
from collections import Counter
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest

v = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/Experiment-CudaV31.py"))
source = Path(sys.argv.pop(1)) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else None


class Control3(unittest.TestCase):
    def test_schedule(self):
        plan = v["plan"]()
        comparison = plan["comparison"]
        self.assertEqual(comparison["reference_session"], "2026-12-18_12-21-36")
        counts = Counter((entry["runtime"], workload) for entry in comparison["schedule"]
                         for workload in entry["workloads"])
        self.assertEqual(counts, {(runtime, task): 4 for runtime in ("reference", v["VARIANT"])
                                  for task in ("short", "long", "vision")})
        self.assertFalse(v["plan"](build_only=True)["comparison"])
        self.assertEqual(v["plan"](runs=2)["comparison"]["schema"], 31)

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

    @unittest.skipUnless(shutil.which("g++"), "requires g++")
    def test_emulated_step(self):
        # Compile the actual injected function with host byte selection for selectors 0..7.
        program = """
#include <cstdint>
#define __device__
#define __forceinline__ inline
uint32_t __byte_perm(uint32_t a, uint32_t b, unsigned sel) {
    uint64_t x = a | (uint64_t(b) << 32);
    uint32_t out = 0;
    for (unsigned i = 0; i < 4; ++i, sel >>= 4) {
        if (sel & 8) throw 1;
        out |= uint32_t((x >> (8 * (sel & 7))) & 255) << (8 * i);
    }
    return out;
}
""" + v["STEP"].decode() + """
int main() {
    for (unsigned n = 0; n < 65536; ++n) {
        uint32_t state = n | ((n * 40503u + 17u) << 16);
        for (int t = 0; t < 5; ++t) {
            uint32_t prior = state;
            uint32_t digits = ptq1_0_packed_step(state);
            for (unsigned shift = 0; shift < 32; shift += 8) {
                unsigned x = ((prior >> shift) & 255) * 3;
                if (((digits >> shift) & 255) != x / 256 ||
                    ((state >> shift) & 255) != x % 256) return 1;
            }
        }
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "check.exe"
            subprocess.run(["g++", "-std=c++17", "-x", "c++", "-", "-o", exe],
                           text=True, input=program, check=True)
            subprocess.run([exe], check=True)


if __name__ == "__main__":
    unittest.main()
