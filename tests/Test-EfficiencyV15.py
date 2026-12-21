"""Offline plan, telemetry boundaries, preview input and statistics tests."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("v15",ROOT/"scripts"/"Experiment-EfficiencyV15.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class Tests(unittest.TestCase):
    def test_plan(self):
        p=m.plan()
        self.assertEqual([x["profile"] for x in p["schedule"]],["draft2","draft1","draft1","draft2"])
        self.assertEqual(sum(len(b["measure"]) for b in p["schedule"]),24)
        self.assertEqual(sum(len(b["warmup"]) for b in p["schedule"]),12)
        self.assertFalse(p["deploy"] or p["production_changes"])
        self.assertEqual(m.plan(True)["browser_url"],"https://127.0.0.1:8082")
        self.assertEqual(m.flags("draft1")["--spec-draft-n-max"],"1")
        self.assertEqual(m.flags("draft2")["--spec-draft-p-min"],"0.25")

    def test_input(self):
        body={"messages":[{"role":"user","content":"hello"}],"max_tokens":1024}
        self.assertEqual(m.validate_chat(body,"text")["model"],"Bonsai-V11")
        for invalid in ({**body,"stream":True},{**body,"max_tokens":8192},
                        {**body,"messages":[{"role":"system","content":"x"}]}):
            with self.assertRaises(ValueError): m.validate_chat(invalid,"text")
        image={"messages":[{"role":"user","content":[{"type":"text","text":"x"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}],"max_tokens":512}
        m.validate_chat(image,"vision")
        with self.assertRaises(ValueError): m.validate_chat(image,"text")
        image["messages"][0]["content"][1]["image_url"]["url"]="http://example.org/x"
        with self.assertRaises(ValueError): m.validate_chat(image,"vision")

    def test_sample_window(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"x.csv"
            f.write_text("relative_seconds,utilization.gpu,clocks.gr,clocks_event_reasons.sw_power_cap\n-1,99,900,Active\n0.5,98,1000,Active\n1,95,1100,Not Active\n1.5,10,200,Active\n3,98,500,Active\n")
            s=m.sample_stats(f,2)
            self.assertEqual(s["active_samples"],2)
            self.assertEqual(s["mean_clock_mhz"],1050)
            self.assertEqual(s["active_reason_sample_fraction"]["clocks_event_reasons.sw_power_cap"],.5)

    def test_probe_fallback(self):
        def query(fields):
            if fields[0].startswith("clocks_event"): raise RuntimeError()
            return [["Active"]]
        with patch.object(m.v4,"gpu_query",side_effect=query):
            self.assertEqual(len(m.probe_reasons()),4)
        with patch.object(m.v4,"gpu_query",return_value=[["N/A"]]):
            self.assertEqual(m.probe_reasons(),())

    def test_summary(self):
        rows=[]
        for p in m.PROFILES:
            for w in ("short","long"):
                for rate in (69,71):
                    rows.append(dict(Profile=p,Workload=w,Generation=rate,EnergyJ=1000,Tokens=512,Seconds=10,
                        AcceptedDraftTokens=50,DraftTokens=60,OutputSHA256="same",PromptTokens=20,
                        PeakVRAMMiB=7000,PeakTemperatureC=55))
        s=m.summarize(rows,[])
        self.assertEqual(len(s["groups"]),4)
        self.assertTrue(all(g["mean_tps"]==70 and not g["all_at_least_70"] for g in s["groups"]))
        self.assertTrue(all(s["exact_across_profiles"].values()))
        rows[-1]["OutputSHA256"]="changed"
        rows[-1]["EnergyJ"]=None
        s=m.summarize(rows,[])
        self.assertFalse(s["exact_across_profiles"]["long"])
        self.assertIsNone(s["groups"][-2]["tokens_per_j"])

if __name__=="__main__": unittest.main()
