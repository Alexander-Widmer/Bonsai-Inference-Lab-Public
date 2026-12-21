"""Offline V23 plan, quality and telemetry checks."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("v23",ROOT/"scripts"/"Experiment-ResidencyV23.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def fixture():
    p=m.plan();p["gpu"]={"vram_mib":8192}
    rows=[];telemetry=[]
    for block in p["schedule"]:
        profile=block["profile"]
        for workload in block["measure"]:
            n,t,d,a,h=m.EXPECTED[workload]
            seq=len(rows)+1
            slow=(profile=="ctx16k" and block["round"]==1)
            rows.append(dict(Sequence=seq,Profile=profile,Run=block["round"],Workload=workload,
                PromptTokens=n,ProcessedPromptTokens=n,Tokens=t,DraftTokens=d,AcceptedDraftTokens=a,
                OutputSHA256=h,Status="OK",QualityStatus="PASS" if workload=="vision" else "NOT_SCORED",
                CorrectFields=17 if workload=="vision" else None,Generation=25 if slow else 68,
                EnergyJ=2000 if slow else 1000,PeakVRAMMiB=7700 if profile=="ctx16k" else 6900))
            telemetry.append(dict(sequence=seq,wddm=dict(available=False)))
    return rows,telemetry,p


class Tests(unittest.TestCase):
    def test_plan(self):
        p=m.plan()
        self.assertEqual(p["requests"],24)
        self.assertEqual(p["warmup_requests"],8)
        self.assertEqual(p["mode"],"vision")
        a,c=p["flags"].values()
        self.assertEqual({k for k in a if a[k]!=c[k]},{"--ctx-size"})
        self.assertEqual([x["profile"] for x in p["schedule"]],list(m.ORDER))
        self.assertFalse(p["deploy"] or p["production_changes"])
        self.assertLess(1379+p["vision_max_tokens"],8192)

    def test_slow_is_not_excluded(self):
        rows,t,p=fixture();s=m.summarize(rows,t,p)
        self.assertEqual(s["slow_baseline"],3)
        self.assertEqual(s["slow_candidate"],0)
        self.assertEqual(s["decision"],"HEADROOM_PROMISING_REPLICATE")
        self.assertEqual(len(s["pairs"]),12)
        self.assertEqual(s["groups"][0]["min_tps"],25)
        self.assertTrue(s["exact_v22"])
        rows[-1]["OutputSHA256"]="broken"
        self.assertEqual(m.summarize(rows,t,p)["decision"],"EQUIVALENCE_FAILED")

    def test_missing_telemetry_or_duplicate(self):
        rows,t,p=fixture()
        with self.assertRaises(ValueError): m.summarize(rows,t[:-1],p)
        rows[-1]["Sequence"]=rows[0]["Sequence"]
        with self.assertRaises(ValueError): m.summarize(rows,t,p)

    def test_missing_or_off_window_memory_is_not_zero(self):
        record=dict(time_ms=100,available=True,dedicated_bytes=1048576,
                    shared_bytes=2097152,committed_bytes=3145728)
        with tempfile.TemporaryDirectory() as d:
            file=Path(d)/"sample.jsonl"
            file.write_text(json.dumps(record)+"\ninvalid\n"+json.dumps(dict(record,time_ms=500)),encoding="utf-8")
            got=m.memory_samples(file)
            self.assertEqual(len(got),2)
            s=m.memory_stats(got,90,110)
            self.assertEqual(s["samples"],1)
            self.assertEqual(s["shared_median_mib"],2)
            self.assertIsNone(m.memory_stats(got,200,300)["shared_peak_mib"])

    def test_energy_missing_cannot_promote(self):
        rows,t,p=fixture()
        rows[-1]["EnergyJ"]=None
        self.assertEqual(m.summarize(rows,t,p)["decision"],"NO_CLEAR_HEADROOM_BENEFIT")

if __name__=="__main__": unittest.main()
