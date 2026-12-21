"""V17 offline plan, cache flag isolation, reporting and completion pipeline."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("v17",ROOT/"scripts"/"Experiment-EfficiencyV17.py")
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


def fixture():
    p=m.plan(); p["gpu"]={"vram_mib":8192}
    rows=[]; warm=[]; telemetry=[]
    seq=0
    for block in p["schedule"]:
        profile=block["profile"]
        for phase,target in (("warmup",warm),("measure",rows)):
            for workload in block[phase]:
                seq+=1
                target.append(dict(Profile=profile,Run=block["block"],Workload=workload,Sequence=seq,
                                   Status="OK",Tokens=512,PromptTokens=20 if workload=="short" else 2500,
                                   ProcessedPromptTokens=20 if workload=="short" else 2500,
                                   Generation={"q8":64,"q4k":70,"q4v":63}[profile],PromptTPS=300,Seconds=10,
                                   EnergyJ={"q8":1000,"q4k":900,"q4v":1100}[profile],
                                   DraftTokens=400,AcceptedDraftTokens=320,OutputSHA256=workload+profile,
                                   PeakVRAMMiB={"q8":7900,"q4k":7550,"q4v":7600}[profile],
                                   PeakTemperatureC=60,AfterTempC=59))
                telemetry.append(dict(phase=phase,profile=profile,workload=workload,active_samples=10,
                                      mean_clock_mhz=1000,mean_memory_clock_mhz=6800,
                                      mean_power_w=98,mean_temp_c=59))
    return p,rows,warm,telemetry


class Tests(unittest.TestCase):
    def test_plan_single_variable(self):
        p=m.plan()
        self.assertEqual(m.ORDER,m.ORDER[::-1])
        self.assertEqual(sum(len(b["measure"]) for b in p["schedule"]),24)
        self.assertEqual(sum(len(b["warmup"]) for b in p["schedule"]),28)
        base=p["flags"]["q8"]
        self.assertEqual(base,m.v15.flags("draft2"))
        for name,key in (("q4k","--cache-type-k"),("q4v","--cache-type-v")):
            self.assertEqual({k for k in base if p["flags"][name][k]!=base[k]},{key})
            self.assertEqual(p["flags"][name][key],"q4_0")
        self.assertEqual(base["--ctx-size"],"16384")
        self.assertEqual(base["--spec-draft-p-min"],"0.25")
        self.assertFalse(p["deploy"] or p["production_changes"])

    def test_actual_server_flags(self):
        p=m.plan()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            ctx=dict(candidate=path,model=path/"model",env={},pwsh="pwsh",toolkit=path)
            with patch.object(m.v15,"guard"), patch.object(m.v15.subprocess,"Popen") as proc, \
                 patch.object(m.v15.v5,"wait_ready"), patch.object(m.v15.b,"loaded_modules",return_value={}), \
                 patch.object(m.v15.v12,"validate_dependencies"), patch.object(m.v15.v6,"terminate_owned") as stop:
                for name in m.CACHE_FORMATS:
                    with m.start_server(ctx,name,path,name): pass
                    argv=proc.call_args.args[0]
                    for k,v in p["flags"][name].items():
                        self.assertEqual(argv.count(k),1)
                        self.assertEqual(argv[argv.index(k)+1],v)
                self.assertEqual(stop.call_count,3)
                for profile,mode,threshold,variant in (("draft1","text",None,"q4k"),("draft2","vision",None,"q4v"),
                                                      ("draft2","text","0.10","q4v"),("draft2","text",None,"both")):
                    with self.assertRaises(ValueError):
                        with m.v15.server(ctx,profile,mode,path,"bad",p_min=threshold,cache_variant=variant): pass
                self.assertEqual(proc.call_count,3)

    def test_summary(self):
        p,r,w,t=fixture()
        s=m.summarize(r,w,t,p)
        g=next(g for g in s["groups"] if g["profile"]=="q4k" and g["workload"]=="long")
        self.assertEqual(g["minimum_sampled_headroom_mib"],642)
        self.assertEqual(g["mean_clock_mhz"],1000)
        self.assertTrue(g["all_at_least_70"])
        self.assertFalse(g["exact_to_baseline"])
        c=next(c for c in s["comparisons"] if c["profile"]=="q4k" and c["workload"]=="long")
        self.assertTrue(c["performance_candidate"])
        self.assertEqual(c["peak_vram_saved_mib"],350)
        self.assertFalse(c["exact_to_baseline"])
        self.assertIn("q4_0/q8_0",m.render(s))
        for row in r:
            if row["Profile"]=="q4k": row["EnergyJ"]=None
        s=m.summarize(r,w,[],p)
        self.assertFalse(any(c["performance_candidate"] for c in s["comparisons"]))
        self.assertTrue(all(g["mean_clock_mhz"] is None for g in s["groups"]))
        with self.assertRaises(ValueError): m.summarize(r[:-1],w,t,p)

    def test_completed_pipeline(self):
        p,r,w,t=fixture()
        source={row["Sequence"]:row for row in r+w}
        calls=[]
        @contextlib.contextmanager
        def server(ctx,profile,private,tag):
            calls.append(profile)
            yield None,{"verified":True}
        def measured(entry,workload,settings,fixture,out,private):
            return source[entry["sequence"]]
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()
            ctx=dict(gpu=p["gpu"],inventory={},models={"model":{},"projector":{}},nvcc="fixture",removed=[],
                     candidate=root,model=root/"model",projector=root/"projector",install=root)
            v16=m.v16
            with patch.object(v16,"ROOT",root),patch.object(m.v15,"probe_reasons",return_value=()), \
                 patch.object(m.v15,"guard"),patch.object(m.v15,"sample_stats",return_value={"active_samples":0}), \
                 patch.object(v16.b,"measured",side_effect=measured),patch.object(v16.b,"save_rows"), \
                 patch.object(v16.b.vision,"load_fixture",return_value=None),patch.object(v16.b,"inventory",return_value={}), \
                 patch.object(m.v15.build,"fingerprint",return_value={}),patch.object(m.v15.v14.v9,"check_dll"), \
                 patch.object(v16.v5,"publish") as publish,contextlib.redirect_stdout(io.StringIO()):
                v16.benchmark(ctx,SimpleNamespace(no_publish=False),p,start_server=server,
                              summarize_report=m.summarize,render_report=m.render)
            out=next((root/"LocalData"/"Tuning").iterdir())
            complete=json.loads((out/"Completed.json").read_text())
            self.assertEqual(complete,dict(schema=17,complete=True,kind=p["kind"],rows=24,deploy=False))
            self.assertEqual(calls,list(m.ORDER))
            publish.assert_called_once_with(out,False)

if __name__=="__main__": unittest.main()
