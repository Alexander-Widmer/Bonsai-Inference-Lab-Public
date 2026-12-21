"""Offline V14 tests; no CUDA execution, downloads or publication."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
m=load("v14",ROOT/"scripts"/"Experiment-CudaV14.py")
old=load("v12tests",ROOT/"tests"/"Test-CudaRows2Experiment.py")

def resources(keys):
    lines=["Fatbin elf code:","arch = sm_86"]
    for n,r,f,g in sorted(keys):
        lines += [f" Function _ZL21mul_mat_vec_ptq1_0_ptILi{n}ELi{r}ELb{f}ELb{g}EEvPKvS1_:",
                  "  REG:168 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:512"]
    return "\n".join(lines)+"\n"

class HybridTests(unittest.TestCase):
    def test_scope(self):
        for variant in m.VARIANTS:
            for n in range(1,9):
                original=4 if n<=4 else 2
                for gate in (False,True):
                    expected=2 if gate and n in ([3,4] if variant=="gate34" else [4]) else original
                    self.assertEqual(m.select_rows(variant,n,original,gate),expected)
            self.assertEqual(len(m.expected_keys(variant)),6)
        self.assertNotEqual(m.expected_keys("gate34"),m.expected_keys("gate4"))

    def test_plan_and_cli(self):
        for variant in m.VARIANTS:
            p=m.plan(variant)
            self.assertEqual(p["comparison"]["requests"],24)
            self.assertEqual(p["comparison"]["required_backend_shapes"],12)
            self.assertFalse(p["deploy"] or p["production_changes"])
            for mode in ("text","vision"):
                self.assertEqual([x["runtime"] for x in p["comparison"]["schedule"] if x["mode"]==mode],
                                 ["reference",variant,variant,"reference"]*2)
            r=subprocess.run([sys.executable,str(ROOT/"scripts"/"Experiment-CudaV14.py"),"--variant",variant,"--plan-only"],
                             capture_output=True,text=True,check=True)
            self.assertEqual(json.loads(r.stdout),p)
            self.assertFalse(m.plan(variant,build_only=True)["gpu_workload"])
            self.assertIsNone(m.plan(variant,build_only=True)["comparison"])
            self.assertFalse(m.plan(variant,candidate_session="2026-12-18_12-00-00")["build_required"])

    def test_invalid_plan(self):
        for args in (dict(variant="bad"),dict(runs=1),dict(jobs=5),dict(candidate_session="../bad"),
                     dict(build_only=True,candidate_session="2026-12-18_12-00-00")):
            with self.assertRaises(ValueError): m.plan(**args)

    def test_anchors_and_hashes(self):
        for variant in m.VARIANTS:
            for path in (m.HEADER,m.DISPATCH):
                anchors=m.edits(variant,path)
                raw=b"\n".join(a for a,_ in anchors)
                expected=b"\n".join(b for _,b in anchors)
                self.assertEqual(m.replace_exact(variant,path,raw),expected)
                with patch.dict(m.build.SOURCE_BLOBS,{path:m.build.git_blob(raw)}), \
                     patch.dict(m.PATCHED[variant],{path:m.build.git_blob(expected)}):
                    self.assertEqual(m.patch_file(variant,path,raw),expected)
                    with self.assertRaises(ValueError): m.patch_file(variant,path,raw+b"changed")
                with self.assertRaises(ValueError): m.replace_exact(variant,path,raw+raw)
                with self.assertRaises(ValueError): m.replace_exact(variant,path,b"missing")
            for digest in m.PATCHED[variant].values(): self.assertRegex(digest,r"^[0-9a-f]{40}$")
        for digest in m.EVIDENCE_FILES.values(): self.assertRegex(digest,r"^[0-9a-f]{64}$")

    def test_static_resource_scope(self):
        for variant in m.VARIANTS:
            keys=m.expected_keys(variant)
            raw=resources(keys)
            self.assertEqual(len(m.static_resources(variant,raw)),6)
            self.assertEqual(m.static_resources(variant,raw+raw)[0]["candidates"][0]["occurrences"],2)
            for bad in ("",resources(keys-{next(iter(keys))}),raw+resources({(4,2,0,0)})):
                with self.assertRaises(ValueError): m.static_resources(variant,bad)
            result=m.delta(m.v12.static_resources(old.static(4),4),m.static_resources(variant,raw))
            self.assertEqual(len(result),6)
            self.assertTrue(all("candidate" in x and "rows2" not in x for x in result))

    def test_score_uses_variant_and_equivalence(self):
        for variant in m.VARIANTS:
            p=m.plan(variant)["comparison"]
            rows=old.rows()
            for r in rows:
                if r["Profile"]=="rows2": r["Profile"]=variant
            s=m.v12.evaluated(rows,p)
            self.assertEqual(s["decision"],"PROMISING_REPLICATE")
            self.assertTrue(s["equivalence_pass"])
            self.assertEqual(len(s["pair_details"]),12)
            self.assertIn(variant,s["comparisons"][0])
            rows[-1]["OutputSHA256"]="different"
            self.assertEqual(m.v12.evaluated(rows,p)["decision"],"EQUIVALENCE_OR_QUALITY_FAILED")

if __name__=="__main__":
    unittest.main()
