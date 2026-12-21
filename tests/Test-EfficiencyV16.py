"""Offline schedule, comparison and invariants for V16."""
import importlib.util
import contextlib
import tempfile
from types import SimpleNamespace
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("v16",ROOT/"scripts"/"Experiment-EfficiencyV16.py")
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


def fixture():
    p=m.plan(); rows=[]; warm=[]
    for block in p["schedule"]:
        profile=block["profile"]
        rates={"p010":68,"p025":66,"p050":65}
        for phase,target in (("warmup",warm),("measure",rows)):
            for w in block[phase]:
                target.append(dict(Profile=profile,Run=block["block"],Workload=w,Status="OK",
                                   Tokens=512,PromptTokens=20 if w=="short" else 2500,
                                   ProcessedPromptTokens=20 if w=="short" else 2500,
                                   Generation=rates[profile],PromptTPS=300,Seconds=10,EnergyJ=1000,
                                   DraftTokens=400,AcceptedDraftTokens=320,OutputSHA256=w,
                                   PeakVRAMMiB=7400,PeakTemperatureC=55,AfterTempC=54))
    return p,rows,warm


class Tests(unittest.TestCase):
    def test_single_variable(self):
        p=m.plan()
        self.assertEqual(len(p["schedule"]),6)
        self.assertEqual(m.ORDER,m.ORDER[::-1])
        self.assertEqual(sum(len(b["measure"]) for b in p["schedule"]),p["requests"])
        self.assertEqual(sum(len(b["warmup"]) for b in p["schedule"]),p["warmup_requests"])
        for f in p["flags"].values():
            self.assertEqual(f["--spec-draft-n-max"],"2")
            self.assertEqual({k:v for k,v in f.items() if k!="--spec-draft-p-min"},
                             {k:v for k,v in m.v15.flags("draft2").items() if k!="--spec-draft-p-min"})
        self.assertFalse(p["deploy"] or p["production_changes"])
        self.assertEqual(p["power_limit_w"],100)

    def test_summary(self):
        p,r,w=fixture()
        s=m.summarize(r,w,[],p)
        self.assertEqual(len(s["groups"]),6)
        self.assertEqual(len(s["blocks"]),12)
        self.assertEqual(len(s["comparisons"]),4)
        self.assertTrue(all(g["exact_to_baseline"] for g in s["groups"]))
        g=next(g for g in s["groups"] if g["profile"]=="p010" and g["workload"]=="long")
        self.assertEqual(g["draft_acceptance"],.8)
        self.assertEqual(g["nonaccepted_per_emitted"],80/512)
        self.assertFalse(g["all_at_least_70"])
        c=next(c for c in s["comparisons"] if c["profile"]=="p010" and c["workload"]=="long")
        self.assertAlmostEqual(c["mean_paired_tps_delta_pct"],100*(68/66-1))
        self.assertTrue(c["faster_in_both_rounds"])
        self.assertIn("68.00",m.render(s))

    def test_invalid_and_missing(self):
        p,r,w=fixture()
        with self.assertRaises(ValueError): m.summarize(r[:-1],w,[],p)
        r[0]["ProcessedPromptTokens"]+=1
        with self.assertRaises(ValueError): m.summarize(r,w,[],p)
        r[0]["ProcessedPromptTokens"]-=1
        r[0]["EnergyJ"]=None
        r[0]["OutputSHA256"]="changed"
        w[0]["Generation"]=80
        s=m.summarize(r,w,[],p)
        g=next(g for g in s["groups"] if g["profile"]=="p025" and g["workload"]=="long")
        self.assertIsNone(g["tokens_per_j"])
        self.assertFalse(g["exact_to_baseline"])
        self.assertEqual(g["mean_tps"],66) # warmup excluded

    def test_mocked_completed_run(self):
        p,rows,warm=fixture()
        calls=[]
        @contextlib.contextmanager
        def server(ctx,profile,mode,private,tag,*,p_min):
            calls.append(p_min)
            yield None,{"verified":True}
        def measured(entry,workload,settings,out_fixture,out,private):
            sample=next(r for r in rows if r["Profile"]==entry["runtime"] and r["Run"]==entry["round"] and r["Workload"]==workload)
            return {**sample,"Sequence":entry["sequence"]}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve(); model=root/"model"; projector=root/"projector"
            ctx=dict(gpu={},inventory={},models={"model":{},"projector":{}},nvcc="fixture",removed=[],
                     candidate=root,model=model,projector=projector,install=root)
            with patch.object(m,"ROOT",root), patch.object(m.v15,"probe_reasons",return_value=()), \
                 patch.object(m.v15,"server",side_effect=server), patch.object(m.v15,"guard"), \
                 patch.object(m.v15,"sample_stats",return_value={}), patch.object(m.b,"measured",side_effect=measured), \
                 patch.object(m.b,"save_rows"), patch.object(m.b.vision,"load_fixture",return_value=None), \
                 patch.object(m.b,"inventory",return_value={}), patch.object(m.v15.build,"fingerprint",return_value={}), \
                 patch.object(m.v15.v14.v9,"check_dll"), patch.object(m.v5,"publish") as publish, \
                 contextlib.redirect_stdout(__import__("io").StringIO()):
                m.benchmark(ctx,SimpleNamespace(no_publish=False),p)
            self.assertEqual(calls,[m.THRESHOLDS[q] for q in m.ORDER])
            out=next((root/"LocalData"/"Tuning").iterdir())
            import json
            self.assertTrue(json.loads((out/"Completed.json").read_text())["complete"])
            summary=json.loads((out/"PerformanceSummary.json").read_text())
            self.assertEqual(len(summary["telemetry"]),52)
            self.assertEqual(len(summary["warmup_rows"]),28)
            publish.assert_called_once_with(out,False)

    def test_server_rejects_unapproved_threshold_before_launch(self):
        with patch.object(m.v15.subprocess,"Popen") as proc:
            for profile,t in (("draft1","0.25"),("draft2","0.99")):
                with self.assertRaises(ValueError):
                    with m.v15.server({"candidate":Path(".")},profile,"text",Path("."),"tag",p_min=t):
                        pass
            proc.assert_not_called()

if __name__=="__main__": unittest.main()
