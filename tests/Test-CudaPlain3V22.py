"""Offline V22 regression tests; no GPU, network, or repo publication."""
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
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

m=load("v22",ROOT/"scripts"/"Experiment-CudaV22.py")
old=load("v14tests",ROOT/"tests"/"Test-CudaHybridExperiment.py")

class Plain3Tests(unittest.TestCase):
    def test_only_one_template_changes(self):
        gate=m.v14.expected_keys("gate34")
        self.assertEqual(gate-m.expected_keys(),{(3,4,0,0)})
        self.assertEqual(m.expected_keys()-gate,{(3,2,0,0)})
        for n in range(1,9):
            for f,g in ((False,False),(True,False),(True,True)):
                rows=4 if n<=4 else 2
                self.assertEqual(m.select_rows(n,rows,f,g),2 if (n,f,g)==(3,False,False)
                                 else m.v14.select_rows("gate34",n,rows,g))

    def test_patch_and_hash_fail_closed(self):
        for f in m.PATCHED:
            anchors=m.edits(f)
            raw=b"\n".join(o for o,n in anchors)
            expected=b"\n".join(n for o,n in anchors)
            with patch.object(m.v14,"patch_file",side_effect=lambda *_:raw):
                self.assertEqual(m.transform(f,b"source"),expected)
                with patch.dict(m.PATCHED,{f:m.build.git_blob(expected)}):
                    self.assertEqual(m.patch_file(f,b"source"),expected)
                with self.assertRaises(ValueError): m.patch_file(f,b"source")
            for bad in (raw+raw,b"missing"):
                with patch.object(m.v14,"patch_file",return_value=bad):
                    with self.assertRaises(ValueError): m.transform(f,b"source")
            self.assertRegex(m.PATCHED[f],r"^[0-9a-f]{40}$")

    def test_resource_gate(self):
        raw=old.resources(m.expected_keys())
        self.assertEqual(len(m.static_resources(raw)),6)
        for bad in ("", raw+old.resources({(3,4,0,0)}),old.resources(m.expected_keys()-{(3,2,0,0)})):
            with self.assertRaises(ValueError): m.static_resources(bad)

    def test_quality_and_efficiency_gate(self):
        p=m.plan()["comparison"]
        rows=old.old.rows()
        for r in rows:
            if r["Profile"]=="rows2": r["Profile"]=m.VARIANT
        s=m.v12.evaluated(rows,p)
        self.assertEqual(s["decision"],"PROMISING_REPLICATE")
        self.assertEqual(len(s["pair_details"]),12)
        rows[-1]["OutputSHA256"]="different"
        self.assertEqual(m.v12.evaluated(rows,p)["decision"],"EQUIVALENCE_OR_QUALITY_FAILED")
        rows[-1]["OutputSHA256"]="same"
        rows[-1]["EnergyJ"]=1600
        self.assertEqual(m.v12.evaluated(rows,p)["decision"],"NO_CLEAR_IMPROVEMENT")

    def test_plan(self):
        p=m.plan()
        c=p["comparison"]
        self.assertEqual(c["requests"],24)
        self.assertEqual(c["reference_session"],m.v15.SESSION)
        self.assertEqual(c["candidate_runtime"],m.VARIANT)
        self.assertFalse(p["deploy"] or p["production_changes"])
        for mode in ("text","vision"):
            self.assertEqual([e["runtime"] for e in c["schedule"] if e["mode"]==mode],
                             ["reference",m.VARIANT,m.VARIANT,"reference"]*2)
        self.assertIsNone(m.plan(build_only=True)["comparison"])
        self.assertFalse(m.plan(build_only=True)["gpu_workload"])
        result=subprocess.run([sys.executable,str(ROOT/"scripts"/"Experiment-CudaV22.py"),"--plan-only"],
                              capture_output=True,text=True,check=True)
        self.assertEqual(json.loads(result.stdout),p)
        for kw in (dict(runs=1),dict(jobs=5),dict(candidate_session="../bad"),
                   dict(build_only=True,candidate_session=m.EVIDENCE)):
            with self.assertRaises(ValueError): m.plan(**kw)

if __name__=="__main__": unittest.main()
