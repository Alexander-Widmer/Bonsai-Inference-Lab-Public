import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import csv

path=Path(__file__).resolve().parents[1]/"scripts"/"Benchmark-Coding.py"
spec=importlib.util.spec_from_file_location("coding",path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
original_lookup=m.coding_research.lookup
class Tests(unittest.TestCase):
    def test_catalog(self):
        tasks=m.read_tasks()
        self.assertEqual(len(tasks),20)
        self.assertEqual(sum(len(t["checks"]) for t in tasks),90)
        self.assertEqual(len(m.fixture_hash()),64)
    def test_prompt_does_not_include_reference(self):
        for t in m.read_tasks():
            prompt=m.request_prompt(t)
            self.assertNotIn(t["reference"],prompt)
            for check in t["checks"]: self.assertNotIn(check,prompt)
    def test_source(self):
        self.assertEqual(m.extract_code("```cs\nclass Solution {}\n```"),"class Solution {}")
        for content in [None,"","```cs\nx\n```\nextra","x"*50001]:
            with self.assertRaises(ValueError): m.extract_code(content)
    def test_stage(self):
        for task in m.read_tasks():
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)
                m.stage_fixture(p,task,m.reference_source(task),"nonce")
                self.assertIn("nonce:",(p/"Harness"/"Program.cs").read_text())
                self.assertNotIn("nonce",(p/"Candidate"/"Solution.cs").read_text())
                self.assertIn("ProjectReference",(p/"Harness"/"Harness.csproj").read_text())
    def test_compiler_diagnostics(self):
        data = ("/tmp/work/Candidate/Solution.cs(38,31): error CS1061: "
                "'LinkedList<Solution.CacheItem>' does not contain a definition for 'MoveToFirst' "
                "[/tmp/work/Candidate/Candidate.csproj]\n"
                "/tmp/work/Harness/Program.cs(1,1): error CS0029: secret reference\n"
                "/tmp/work/Candidate/Solution.cs(44,51): error CS0029: LinkedListNode to CacheItem "
                "[/tmp/work/Candidate/Candidate.csproj]")
        messages = m.compiler_diagnostics(data + "\n" + data)
        self.assertEqual(len(messages), 2)
        self.assertIn("MoveToFirst", messages[0])
        self.assertNotIn("secret", str(messages))
        self.assertNotIn("/tmp/work", str(messages))
        query = m.coding_research.build_query(messages)
        self.assertIn("LinkedListNode",query)
        self.assertIn("CS1061",query)
        for forbidden in ("CacheItem","MoveToFirst","secret","/tmp"):
            self.assertNotIn(forbidden,query)
    def test_research(self):
        query=m.coding_research.build_query(["error CS1061: LinkedList"])
        text, meta=m.coding_research.lookup(query,lambda q:"Reference https://learn.microsoft.com/en-us/dotnet/api/system.collections.generic.linkedlist-1")
        self.assertEqual(meta["status"],"OK")
        self.assertEqual(len(meta["sha256"]),64)
        self.assertEqual(len(meta["urls"]),1)
        def fail(q): raise TimeoutError()
        self.assertEqual(m.coding_research.lookup(query,fail)[1]["status"],"UNAVAILABLE")
        self.assertEqual(m.coding_research.lookup(None,fail)[1]["calls"],0)
        self.assertIsNone(m.coding_research.build_query(["error CS9999 secret"]))
    def test_modes(self):
        task=m.read_tasks()[-3]
        outcome=dict(status="COMPILE_FAIL",passed=0,total=4,compiler_codes=["CS1061"],compiler_diagnostics=["line 38: error CS1061: MoveToFirst"])
        legacy=m.repair_prompt(task,outcome,"candidate","legacy")
        compiler=m.repair_prompt(task,outcome,"candidate","compiler")
        agent=m.repair_prompt(task,outcome,"candidate","agentic","DOCS")
        self.assertNotIn("MoveToFirst",legacy)
        self.assertIn("MoveToFirst",compiler)
        self.assertIn("DOCS",agent)
        self.assertNotIn(task["reference"],agent)
        for check in task["checks"]: self.assertNotIn(check,agent)
    def test_agentic_run_with_mocked_services(self):
        with tempfile.TemporaryDirectory() as d:
            output=Path(d)/"Benchmarks"/"test"
            args=SimpleNamespace(model="Bonsai-2.5-27B-MTP-Vision",tasks="18-lru",runs=1,repairs=1,
                                 max_tokens=8192,seed=42,no_gpu_sampler=True,references=False,mode="agentic",
                                 thinking="default",plan_only=False,image="unused",output=output,timeout=90)
            response={"choices":[{"finish_reason":"stop","message":{"content":"class Solution {}","reasoning_content":"brief"}}],"usage":{"completion_tokens":10},"timings":{"predicted_per_second":50}}
            fail=dict(status="COMPILE_FAIL",compiled=False,passed=0,total=4,compiler_codes=["CS1061"],
                      compiler_diagnostics=["error CS1061: LinkedList"],execution_seconds=1)
            passed=dict(status="PASS",compiled=True,passed=4,total=4,compiler_codes=[],compiler_diagnostics=[],execution_seconds=1)
            with patch.object(m,"image_id",return_value="sha256:fake"), patch.object(m,"gpu_snapshot",return_value=None), \
                 patch.object(m,"model_request",return_value=(response,1)) as model, \
                 patch.object(m,"evaluate",side_effect=[fail,passed]), \
                 patch.object(m.coding_research,"require_sdk",return_value="1.30.0"), \
                 patch.object(m.coding_research,"lookup",side_effect=lambda query: original_lookup(query,lambda q:"DOCS")):
                m.run(args)
            rows=list(csv.DictReader((output/"Results.csv").read_text().splitlines()))
            self.assertEqual([r["Status"] for r in rows],["COMPILE_FAIL","PASS"])
            self.assertEqual(rows[1]["ResearchStatus"],"OK")
            self.assertEqual(rows[1]["ReasoningChars"],"5")
            self.assertIn("DOCS",model.call_args_list[1].args[1])
            self.assertNotIn("DOCS",model.call_args_list[0].args[1])
            self.assertTrue((output/"Completed.json").exists())
    def test_summary(self):
        def row(status,passed): return dict(Task="01",Run=1,Status=status,Compiled=True,PassedChecks=passed,TotalChecks=4,GenerationTokensPerSecond=50)
        with tempfile.TemporaryDirectory() as d:
            m.summarize(Path(d),[row("TEST_FAIL",1),row("PASS",4)],{})
            s=json.loads((Path(d)/"CodingSummary.json").read_text())
            self.assertEqual((s["first_pass"],s["final_pass"],s["repaired"]),(0,1,1))
suite_path=path.with_name("Benchmark-CodingSuite.py")
suite_spec=importlib.util.spec_from_file_location("coding_suite",suite_path)
suite=importlib.util.module_from_spec(suite_spec);suite_spec.loader.exec_module(suite)

class SuiteTests(unittest.TestCase):
    def args(self, **overrides):
        values=dict(models=None,modes=None,tasks=None,runs=1,repairs=1,max_tokens=8192,seed=42,
                    image="test-image",no_gpu_sampler=True,thinking="default",no_publish=True,
                    resume=None,plan_only=False)
        values.update(overrides);return SimpleNamespace(**values)
    def test_full_matrix(self):
        plan=suite.plan(self.args())
        self.assertEqual((len(plan["cells"]),plan["initial_attempts"],plan["maximum_attempts"]),(16,320,560))
        self.assertEqual(plan["checks_per_cell"],90)
        self.assertEqual(len({suite.key(c) for c in plan["cells"]}),16)
        self.assertTrue(all(c["repairs"]==0 for c in plan["cells"] if c["mode"]=="native"))
        self.assertTrue(all("2.5" in m for m in plan["models"]))
        with self.assertRaises(ValueError): suite.plan(self.args(models="Bonsai-2.0-27B"))
    def test_smoke_matrix(self):
        plan=suite.plan(self.args(tasks="18-lru",modes="Native,Compiler,Agentic"))
        self.assertEqual((len(plan["cells"]),plan["initial_attempts"],plan["maximum_attempts"]),(12,12,20))
        self.assertEqual(plan["checks_per_cell"],4)
    def fake_child(self, command):
        values=dict(zip(command[3::2],command[4::2]))
        out=Path(values["--output"]);out.mkdir()
        task=values["--tasks"];model=values["--model"];mode=values["--mode"]
        row=dict(Model=model,RepairMode=mode,Task=task,Run=1,Attempt=0,Status="PASS",Compiled=True,
                 PassedChecks=4,TotalChecks=4,CompletionTokens=100,PromptTokens=50,ReasoningChars=20,
                 FinishReason="stop",GenerationTokensPerSecond=50,DurationSeconds=2,
                 ExecutionSeconds=1,ResearchCalls=0,ResearchSeconds=0,ResearchStatus="NOT_REQUESTED")
        manifest=dict(model=model,repair_mode=mode,tasks=[task],runs=1,repairs=int(values["--repairs"]),
                      max_tokens=int(values["--max-tokens"]),seed=int(values["--seed"]),
                      thinking=values["--thinking"],gpu_sampler=False,image_id=values["--image"],
                      fixture_sha256=suite.coding.fixture_hash())
        suite.write_json(out/"RunManifest.json",manifest)
        with (out/"Results.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader();writer.writerow(row)
        suite.write_json(out/"Completed.json",dict(complete=True,rows=1))
        return 0
    def test_resume_and_aggregate(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/"Benchmarks";root.mkdir()
            paths=iter([root/"2026-12-17_12-00-00",root/"2026-12-17_12-00-01",
                        root/"2026-12-17_12-00-02",root/"2026-12-17_12-00-03"])
            args=self.args(tasks="18-lru",models=suite.MODELS[0],modes="Native,Compiler")
            calls=[]
            def fail_second(command):
                calls.append(command)
                return self.fake_child(command) if len(calls)==1 else 1
            with patch.object(suite,"BENCHMARKS",root),patch.object(suite,"new_session",side_effect=lambda:next(paths)), \
                 patch.object(suite,"router_models",return_value=set(suite.MODELS)), \
                 patch.object(suite.coding,"image_id",return_value="sha256:fake"), \
                 patch.object(suite,"invoke",side_effect=fail_second):
                with self.assertRaises(RuntimeError): suite.main(args)
            folder=root/"2026-12-17_12-00-00"
            self.assertFalse((folder/"Completed.json").exists())
            self.assertEqual(suite.read_json(folder/"CodingSummary.json")["completed_cells"],1)
            with patch.object(suite,"BENCHMARKS",root),patch.object(suite,"new_session",side_effect=lambda:next(paths)), \
                 patch.object(suite,"router_models",return_value=set(suite.MODELS)), \
                 patch.object(suite.coding,"image_id",return_value="sha256:fake"), \
                 patch.object(suite,"invoke",side_effect=self.fake_child) as invoke:
                suite.main(self.args(resume=str(folder)))
                self.assertEqual(invoke.call_count,1)
            summary=suite.read_json(folder/"CodingSummary.json")
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["completed_cells"],2)
            self.assertEqual([c["final_pass"] for c in summary["cells"]],[1,1])
            self.assertTrue((folder/"Completed.json").exists())

if __name__=="__main__":unittest.main()
