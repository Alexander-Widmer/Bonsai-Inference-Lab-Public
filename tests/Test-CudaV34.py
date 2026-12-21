"""CPU-only checks. Pass a pristine pinned llama.cpp directory to check both blobs."""
from collections import Counter
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest

v = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/Experiment-CudaV34.py"))
source = Path(sys.argv.pop(1)) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else None


class NonGate3(unittest.TestCase):
    def test_schedule(self):
        plan = v["plan"]()
        comparison = plan["comparison"]
        self.assertIn((67, 3, 17408), v["b"].PLAIN)
        self.assertEqual(comparison["power_limit_w"], 100)
        self.assertEqual(comparison["reference_session"], "2026-12-18_12-21-36")
        counts = Counter((entry["runtime"], workload) for entry in comparison["schedule"]
                         for workload in entry["workloads"])
        self.assertEqual(counts, {(runtime, task): 4 for runtime in ("reference", v["VARIANT"])
                                  for task in ("short", "long", "vision")})
        self.assertFalse(v["plan"](build_only=True)["comparison"])
        self.assertEqual(v["plan"](runs=2)["comparison"]["schema"], 34)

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
        self.assertEqual(functions(baseline), functions(candidate))
        code += functions(candidate)
        src = candidate.decode()

        def declaration(name):
            start = src.index("const int " + name + " =")
            return src[start:src.index(";", start)+1]

        code += """
constexpr int WARP_SIZE = 32;
int main() {
    for (int ncols = 1; ncols <= 8; ++ncols)
    for (int bpr = 1; bpr <= 160; ++bpr)
    for (int gate = 0; gate <= 1; ++gate) {
        bool has_gate = gate != 0;
        int selected_rows = (ncols <= 4 && !(gate && ncols >= 3)) ? 4 : 2;
        int ROWS = selected_rows;
        int rows_per_cta = ptq1_0_pt_rows_per_cta(bpr,ncols,5120,ROWS);
        """ + declaration("launch_threads") + """
        bool target = ncols == 3 && !gate && bpr == 136;
        assert(launch_threads == (target ? 96 : 128));
        struct { int x; } blockDim{launch_threads};
        """ + declaration("cta_threads") + declaration("n_items") + """
        assert(cta_threads == launch_threads);
        if (target) {
            assert(n_items == 272 && rows_per_cta == 8);
            assert(ptq1_0_pt_smem_bytes(bpr,ncols,5120,ROWS,false) == 13152);
        }
        int pf_lines_per_cta = 391;
"""
        # Exercise the injected loop headers, counting one writer per index.
        for var, limit in (("idx", "n_items"), ("i", "pf_lines_per_cta"),
                           ("w", "rows_per_cta*ncols"), ("p", "rows_per_cta*ncols")):
            start = src.index("for (int " + var + " = " + ("warp" if var == "w" else "tid"))
            loop = src[start:src.index("{", start)]
            step = 32 if var == "w" else 1
            code += f"""
        {{
            int hits[4096] = {{}};
            assert({limit} <= 4096);
            for (int tid = 0; tid < launch_threads; tid += {step}) {{
                int warp = tid / WARP_SIZE;
                {loop} ++hits[{var}];
            }}
            for (int j = 0; j < {limit}; ++j) assert(hits[j] == 1);
        }}
"""
        code += "} }"
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "check.exe"
            subprocess.run(["g++", "-std=c++17", "-x", "c++", "-", "-o", exe],
                           text=True, input=code, check=True)
            subprocess.run([exe], check=True)


if __name__ == "__main__":
    unittest.main()
