import contextlib
import io
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

v = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/Experiment-PowerV39.py"))
env = v["main"].__globals__


class Power(unittest.TestCase):
    def test_limits(self):
        for cap in v["PHASES"].values():
            samples = [(i/2,["",str(cap-10),str(cap)]) for i in range(9)]
            self.assertEqual(v["integrate_energy"](samples,0,4,cap),((cap-10)*4,1))
            samples[4][1][2] = "150" if cap==100 else "100"
            with self.assertRaises(RuntimeError):
                v["integrate_energy"](samples,0,4,cap)
        for x in (float("nan"),150,200):
            with self.assertRaises(RuntimeError):
                v["require_cap"](x,100)
        with patch.object(v["v4"],"gpu_query",return_value=[
                ["0","RTX 3060 Ti",v["v14"].DRIVER,"150","8192","80"]]):
            with self.assertRaises(RuntimeError):
                v["guard"](150)

    def test_request(self):
        cells = ["0","140","150","7700","8192","90","75","65","1600","7000"]
        sampler = SimpleNamespace(rows=[(i/2,cells) for i in range(9)])
        response = dict(content="ok",timings=dict(predicted_n=512,prompt_n=20,
            predicted_per_second=128,prompt_per_second=300,draft_n=400,draft_n_accepted=300))
        with tempfile.TemporaryDirectory() as folder, patch.dict(env,guard=lambda cap:dict(temperature=60),
                time=SimpleNamespace(sleep=lambda _:None,monotonic=iter([0,4]).__next__)), \
                patch.object(v["v4"],"Sampler",return_value=contextlib.nullcontext(sampler)), \
                patch.object(v["v4"],"request",return_value=response):
            row, segments = v["measured"](dict(sequence=1,runtime="C150",round=1),"short",v["plan"](),
                               v["b"].vision.load_fixture(),Path(folder),Path(folder),150)
            self.assertEqual(row["EnergyJ"],560)
            v["b"].save_rows(Path(folder),[row])

    def test_resume_and_compare(self):
        p = v["plan"]()
        self.assertEqual(p["flags"]["--ubatch-size"],"512")
        self.assertEqual(p["flags"]["--ctx-size"],"16384")
        calls = []
        def phase(args,name,out,private,plan):
            calls.append(name)
            rows, stats = [], []
            for n,tasks in enumerate(plan["schedule"],1):
                for task in tasks:
                    seq = len(rows)+1
                    rows.append(dict(Profile=name,Workload=task,Run=n,Sequence=seq,Status="OK",
                        Generation=84 if name=="C150" else 70,PromptTPS=300,Tokens=512,
                        PromptTokens=20,ProcessedPromptTokens=20,OutputSHA256=task,CorrectFields=17,
                        Seconds=10,EnergyJ=1000,GPUCapVerified=True,PeakTemperatureC=60,PeakVRAMMiB=7500))
                    stats.append(dict(sequence=seq,segments=[dict(tps=70)]*4 if task=="extended" else [],active_reason_sample_fraction={},mean_clock_mhz=1500,
                        mean_memory_clock_mhz=7000,mean_gpu_utilization=98,mean_memory_utilization=70))
            return dict(phase=name,gpu=dict(power_limit_w=plan["phases"][name]),models={},runtime={},
                        modules=[{}]*4,warmups=[{}]*4,rows=rows,telemetry=stats)
        args=SimpleNamespace(plan_only=False,resume_session=None,no_publish=True)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch.dict(env,ROOT=Path(tmp).resolve(),os=SimpleNamespace(name="nt"),guard=lambda cap:cap,run_phase=phase):
            with patch("builtins.input",side_effect=["",KeyboardInterrupt]),self.assertRaises(KeyboardInterrupt):
                v["main"](args)
            out=next((Path(tmp)/"LocalData"/"Tuning").iterdir())
            args.resume_session=out.name
            with patch("builtins.input",return_value=""):
                v["main"](args)
            self.assertEqual(calls,list(v["PHASES"]))
            s=json.loads((out/"PerformanceSummary.json").read_text())
            for c in s["comparisons"]:
                self.assertAlmostEqual(c["decode_pct"],20 if c["phase"]=="C150" else 0)
                self.assertEqual(c["status"],"COMPARABLE")
            d=[json.loads((out/(name+".json")).read_text()) for name in calls]
            d[2]["rows"][0]["Generation"]=20
            d[1]["rows"][1]["OutputSHA256"]="changed"
            d[1]["rows"][2]["EnergyJ"]=None
            statuses={(c["task"],c["phase"]):c["status"] for c in v["summarize"](d)["comparisons"]}
            self.assertEqual(statuses["long","B125"],"CHECK_OUTPUT")
            self.assertEqual(statuses["vision","B125"],"MISSING_ENERGY")
            self.assertEqual(s["picks"]["extended"]["lowest_within_5pct"],"C150")
            self.assertEqual(len(s["groups"]),24)

    def test_steps(self):
        for cap in (125,175):
            for offset in (-1,0,1):
                v["require_cap"](cap+offset,cap)
            with self.assertRaises(RuntimeError):
                v["require_cap"](cap+2,cap)

    def test_stream(self):
        def event(n, final=False):
            return b"data: "+json.dumps(dict(tokens_predicted=n,stop=final,content="" if final else "a")).encode()
        events=[event(n) for n in (1,2049,4096,6146,8192)]+[event(8192,True)]
        with patch.dict(env,time=SimpleNamespace(monotonic=iter(range(20)).__next__)):
            result,parts=v["parse_stream"](events,8192,lambda:None)
            self.assertEqual(result["content"],"aaaaa")
            self.assertEqual([x["end_token"] for x in parts],[2049,4096,6146,8192])
            with self.assertRaises(ValueError):
                v["parse_stream"](events[:-1],8192,lambda:None)


if __name__=="__main__":
    unittest.main()
