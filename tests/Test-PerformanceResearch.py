import argparse
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch, MagicMock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cuda_v6", ROOT/"scripts"/"Profile-CudaV6.py")
v6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v6)
v5 = v6.v5


class ResearchTests(unittest.TestCase):
    def test_v5_plan(self):
        p = v5.plan()
        self.assertEqual(p["requests"], 32)
        self.assertEqual(p, v5.plan())
        for run in (1, 2):
            order = [r for r in p["schedule"] if r["run"] == run]
            self.assertEqual(order[0]["profile"], "baseline-before")
            self.assertEqual(order[-1]["profile"], "baseline-after")
            self.assertEqual(order[0]["flags"], order[-1]["flags"])
            self.assertEqual(set(x["profile"] for x in order[1:-1]), set(v5.PROFILES))
            for r in order:
                self.assertEqual(set(r["workloads"]), {"short", "long"})
        self.assertEqual(v5.plan("draft2-p025", 1)["requests"], 6)
        with self.assertRaises(ValueError):
            v5.plan("baseline")
        with self.assertRaises(ValueError):
            v5.plan("draft2-p025,draft2-p025")

    def test_counter(self):
        self.assertEqual(v5.power_counter("SW Power Capping : Active\nSW Power Capping : 12345 us\n"), 12345)
        self.assertIsNone(v5.power_counter("SW Power Capping : Not Active"))
        self.assertIsNone(v5.power_counter("SW Power Capping : 12 us\nSW Power Capping : 34 us"))
        self.assertEqual(v5.counter_delta(10, 40), (30, "OK"))
        self.assertEqual(v5.counter_delta(40, 10), (None, "RESET"))
        self.assertEqual(v5.counter_delta(None, 10), (None, "UNAVAILABLE"))

    def test_paired_comparison(self):
        settings = v5.plan("draft2-p025", runs=1)
        def row(name, seq, speed, digest="hash"):
            return dict(Profile=name, Run=1, Workload="short", Status="OK", Sequence=seq,
                        Generation=speed, PromptTokens=20, Tokens=512, EnergyJ=800, Seconds=9,
                        PromptTPS=150, DraftTokens=100, AcceptedDraftTokens=90, OutputSHA256=digest,
                        PowerCounterStatus="OK", PowerCapDeltaUs=123)
        rows = [row("baseline-before", 1, 60), row("draft2-p025", 2, 66, "other"),
                row("baseline-after", 3, 50)]
        group = v5.summarize(rows, settings)[0]
        self.assertAlmostEqual(group["mean_delta_pct"], 20)
        self.assertTrue(group["drift_warning"])
        self.assertEqual(group["exact_output_matches"], 0)
        self.assertEqual(group["draft_acceptance_pct"], 90)
        self.assertAlmostEqual(group["tokens_per_j"], .64)
        rows[-1]["Status"] = "INCOMPLETE"
        self.assertEqual(v5.summarize(rows, settings)[0]["paired_runs"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            rows[1].update(BeforeTempC=50, AfterTempC=55)
            v5.save_rows(Path(tmp), rows)
            self.assertTrue((Path(tmp)/"Results.csv").is_file())

    def test_v6_plan_and_args(self):
        a = argparse.Namespace(tool="systems", workload="short", tokens=128, draft=1,
                               pmin="0.00", kernel=None, skip=0, count=1)
        settings = v6.plan(a)
        args = v6.profiler_args(settings, Path("trace"))
        self.assertIn("--trace=cuda", args)
        self.assertIn("--sample=none", args)
        self.assertIn("--duration=90", args)
        self.assertIn("--kill=true", args)
        self.assertIn("--cuda-graph-trace=graph", args)
        self.assertEqual(settings["flags"], v5.BASE)
        server = v6.server_args(Path("llama-server.exe"), Path("model.gguf"), settings)
        self.assertIn("--spec-draft-window", server)
        self.assertIn("--parallel", server)
        self.assertNotIn("--single-turn", server)
        self.assertEqual(v6.completion_body(settings)["n_predict"], 128)
        self.assertFalse(v6.completion_body(settings)["cache_prompt"])
        a.graph_trace = "node"
        node_settings = v6.plan(a)
        self.assertIn("--cuda-graph-trace=node", v6.profiler_args(node_settings, Path("trace")))
        self.assertEqual(node_settings["flags"], settings["flags"])
        a.tool = "compute"
        a.kernel = "ptq"
        with self.assertRaises(ValueError):
            v6.plan(a)
        a.graph_trace = "graph"
        a.kernel = None
        with self.assertRaises(ValueError):
            v6.plan(a)
        a.kernel = ".*ptq.*"
        settings = v6.plan(a)
        settings["cli_interaction"] = v6.choose_cli_mode("-st, --single-turn")
        self.assertIn("--single-turn", v6.cli_args(Path("llama-cli.exe"), Path("model.gguf"), settings))
        self.assertNotIn("--no-conversation", v6.cli_args(Path("llama-cli.exe"), Path("model.gguf"), settings))
        args = v6.profiler_args(settings, Path("trace"))
        self.assertEqual(args[args.index("--clock-control")+1], "none")
        self.assertEqual(args[args.index("--cache-control")+1], "none")
        self.assertEqual(args[args.index("--launch-count")+1], "1")

    def test_server_completion_evidence(self):
        response = {"content": "test", "timings": {"predicted_n": 128, "prompt_n": 19,
                    "draft_n": 100, "draft_n_accepted": 80}}
        evidence = v6.completion_evidence(response, 128)
        self.assertEqual(evidence["accepted_draft_tokens"], 80)
        self.assertIsNone(evidence["generation_tokens_per_second"])
        self.assertNotIn("content", evidence)
        response["timings"].update(prompt_ms=20.0, prompt_per_second=950,
                                   predicted_ms=2000, predicted_per_second=64)
        evidence = v6.completion_evidence(response, 128)
        self.assertEqual(evidence["generation_tokens_per_second"], 64)
        self.assertEqual(evidence["generation_ms"], 2000)
        self.assertEqual(evidence["prompt_tokens_per_second"], 950)
        self.assertEqual(evidence["prompt_ms"], 20.0)
        response["timings"]["predicted_per_second"] = float("nan")
        self.assertIsNone(v6.completion_evidence(response, 128)["generation_tokens_per_second"])
        with self.assertRaises(RuntimeError):
            v6.completion_evidence(response, 256)
        response["timings"]["draft_n"] = 0
        with self.assertRaises(RuntimeError):
            v6.completion_evidence(response, 128)

    def test_server_profile_lifecycle(self):
        settings = v6.plan(argparse.Namespace(tool="systems", workload="long", tokens=128, draft=1,
                            pmin="0.00", kernel=None, skip=0, count=1))
        response = {"content": "test", "timings": {"predicted_n": 128, "prompt_n": 1000,
                    "draft_n": 100, "draft_n_accepted": 80}}
        proc = MagicMock()
        proc.wait.return_value = 0
        proc.poll.return_value = 0
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(v6.subprocess, "Popen", return_value=proc), \
             patch.object(v6.v5, "wait_ready") as ready, \
             patch.object(v6.v4, "request", return_value=response) as request, \
             patch.object(v6.v4, "require_free_port") as free, \
             patch.object(v6, "terminate_owned") as cleanup:
            path = Path(tmp)/"profiler.log"
            result = v6.profile_server(["nsys"], path, {}, settings)
            ready.assert_called_once_with(proc)
            request.assert_called_once_with("completion", v6.completion_body(settings), timeout=90)
            cleanup.assert_called_once_with(proc)
            free.assert_called_once()
            self.assertEqual(result["completion_tokens"], 128)
            self.assertGreaterEqual(result["request_wall_seconds"], 0)
            request.side_effect = TimeoutError
            with self.assertRaises(TimeoutError):
                v6.profile_server(["nsys"], path, {}, settings)
            self.assertEqual(cleanup.call_count, 2)

    def test_cli_mode_aliases_and_boundaries(self):
        for helptext, flag, mode in (
            ("-st, --single-turn\n--no-conversation", "--single-turn", "single-turn"),
            ("-st", "-st", "single-turn"),
            ("-no-cnv", "-no-cnv", "raw"),
            ("--no-cnv", "--no-cnv", "raw"),
            ("--no-conversation", "--no-conversation", "raw"),
        ):
            self.assertEqual(v6.choose_cli_mode(helptext), {"mode": mode, "flag": flag})
        self.assertFalse(v6.has_option("--temperature", "--temp"))
        self.assertFalse(v6.has_option("--no-cnv", "-no-cnv"))
        for invalid in ("--conversation", "--single-turn-extra", "--no-conversation-example", ""):
            with self.assertRaises(RuntimeError):
                v6.choose_cli_mode(invalid)

    def test_systems_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"kernel.csv"
            path.write_text('Time (%),Total Time (ns),Instances,Name\n25,100,1,small\n75,300,2,"larger<int, float>"\n')
            result = v6.parse_systems(path)
            self.assertEqual(result["calls"], 3)
            self.assertEqual(result["top"][0]["name"], "larger<int, float>")
            self.assertEqual(result["top"][0]["share_pct"], 75)
            path.write_text('Total Time (ns),Instances,Name,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns)\n300,2,K,150,150,100,200,NA\n')
            row = v6.parse_systems(path)["top"][0]
            self.assertEqual(row["avg_ns"], 150)
            self.assertEqual(row["median_ns"], 150)
            self.assertEqual(row["min_ns"], 100)
            self.assertEqual(row["max_ns"], 200)
            self.assertIsNone(row["stddev_ns"])
            path.write_text("unexpected\n")
            with self.assertRaises(ValueError):
                v6.parse_systems(path)

    def test_compute_import(self):
        raw = 'banner\n"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n' \
              '"0","K","Duration","us","1.73"\n"0","K","Achieved Occupancy","%","2.08"\n' \
              '"0","K","ignored","x","0"\n'
        result = v6.parse_compute(raw)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["value"], 1.73)
        with self.assertRaises(ValueError):
            v6.parse_compute("No data")

    def test_profiling_summary_compatible_publisher(self):
        spec = importlib.util.spec_from_file_location("analyzer", ROOT/"scripts"/"Analyze-Experiment.py")
        analyzer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(analyzer)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            payload = {"kind": "cuda-profiling-v6", "data": {"kernels": 10}}
            v5.v4.write_json(path/"PerformanceSummary.json", payload)
            (path/"PerformanceSummary.md").write_text("# Test\n")
            with self.assertRaises(ValueError):
                analyzer.analyze(path)
            v5.v4.write_json(path/"Completed.json", {"complete": True})
            analyzer.analyze(path)
            self.assertEqual(json.loads((path/"Analysis.json").read_text()), payload)


if __name__ == "__main__":
    unittest.main()
