import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[1] / "scripts" / "Analyze-Experiment.py"
spec = importlib.util.spec_from_file_location("analyzer", MODULE)
analyzer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyzer)


class AnalyzeExperimentTests(unittest.TestCase):
    def test_benchmark_and_tuning_schemas(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for folder, header, rows, tag, expected in [
                ("benchmark", "Model,Run,Status,GenerationTokensPerSecond,DurationSeconds",
                 "Bonsai,1,OK,40,2\nBonsai,2,FAILED,,\n", "Bonsai-run1", 40),
                ("tuning", "Profile,Run,Status,Generation,Seconds",
                 "draft1,1,OK,60,2\ndraft1,2,OK,50,2\n", "draft1-1", 55),
            ]:
                path = root / folder
                path.mkdir()
                (path / "Results.csv").write_text(header + "\n" + rows, encoding="utf-8")
                (path / (tag + ".json")).write_text(json.dumps({
                    "choices": [{"finish_reason": "length", "message": {
                        "content": "", "reasoning_content": "thinking"}}],
                    "timings": {"draft_n": 10, "draft_n_accepted": 8},
                }), encoding="utf-8")
                (path / (tag + "-gpu.csv")).write_text("timestamp,power\nnow,90\n", encoding="utf-8")
                analyzer.analyze(path)
                result = json.loads((path / "Analysis.json").read_text(encoding="utf-8"))[0]
                self.assertEqual(result["mean_tps"], expected)
                self.assertEqual(result["details"][0]["final_chars"], 0)
                self.assertEqual(result["details"][0]["finish_reason"], "length")
                self.assertEqual(result["details"][0]["gpu_samples"], 1)
                self.assertEqual(result["details"][0]["wall_seconds"], 2)


perf_spec = importlib.util.spec_from_file_location("perf", MODULE.with_name("Benchmark-PerformanceV4.py"))
perf = importlib.util.module_from_spec(perf_spec)
perf_spec.loader.exec_module(perf)


class PerformanceV4Tests(unittest.TestCase):
    def test_default_and_subset_plan(self):
        settings = perf.plan()
        self.assertEqual(settings["requests"], 36)
        baseline = settings["profiles"][0]["flags"]
        for row in settings["profiles"][1:-1]:
            self.assertEqual(sum(v != baseline.get(k) for k,v in row["flags"].items()), 1)
        self.assertEqual(settings["profiles"][-1]["flags"], baseline)
        self.assertEqual([r["name"] for r in perf.plan("window512")["profiles"]],
                         ["baseline", "window512", "baseline-end"])
        with self.assertRaises(ValueError):
            perf.plan("unknown")

    def samples(self, limit=100):
        return [(i/2, ["timestamp", "80", str(limit)]) for i in range(23)]

    def test_energy_integration_and_guard(self):
        joules, coverage = perf.energy(self.samples(), .25, 10.25)
        self.assertAlmostEqual(joules, 800)
        self.assertGreater(coverage, .8)
        self.assertIsNone(perf.energy(self.samples()[:3], .25, 10.25)[0])
        with self.assertRaises(RuntimeError):
            perf.energy(self.samples(101), .25, 10.25)

    def test_energy_exact_boundary_samples(self):
        joules, coverage = perf.energy(self.samples(), 0, 10)
        self.assertAlmostEqual(joules, 800)
        self.assertEqual(coverage, 1)
        self.assertIsNone(perf.energy(self.samples(), -.01, 10)[0])
        self.assertIsNone(perf.energy(self.samples(), 0, 11.01)[0])

    def test_measure_request_writes_telemetry_and_result(self):
        class FakeSampler:
            def __enter__(self):
                self.rows = [(9.5 + i / 2, ["timestamp", "80", "100", "7500",
                              "8192", "97", "70", "50", "900", "6801"])
                             for i in range(11)]
                return self

            def __exit__(self, *args):
                return None

        response = {
            "content": "completion",
            "timings": {"predicted_n": 512, "prompt_n": 20,
                        "predicted_per_second": 128, "prompt_per_second": 50,
                        "draft_n": 300, "draft_n_accepted": 250},
        }
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(perf, "Sampler", FakeSampler), \
                patch.object(perf.time, "monotonic", side_effect=[10, 14]), \
                patch.object(perf.time, "sleep") as sleep, \
                patch.object(perf, "request", return_value=response) as request:
            root = Path(temp)
            row = perf.measure("baseline", "short", 1, 512, root)
            request.assert_called_once()
            self.assertEqual(request.call_args.args[0], "completion")
            self.assertEqual(request.call_args.args[1]["n_predict"], 512)
            self.assertEqual(sleep.call_count, 2)
            self.assertEqual(row["Status"], "OK")
            self.assertEqual(row["Seconds"], 4)
            self.assertEqual(row["EnergyJ"], 320)
            self.assertEqual(row["TokensPerJ"], 1.6)
            self.assertEqual(row["AcceptedDraftTokens"], 250)
            csv_text = (root / "baseline-short-1-gpu.csv").read_text()
            self.assertIn("-0.5,timestamp,80,100", csv_text)
            self.assertIn("4.5,timestamp,80,100", csv_text)

    def test_summary_and_publication(self):
        settings = perf.plan("window512", runs=1)
        def row(profile, speed, output, energy):
            return dict(Profile=profile, Workload="short", Run=1, Status="OK",
                        Tokens=512, PromptTokens=100, Generation=speed, PromptTPS=250,
                        OutputSHA256=output, EnergyJ=energy)
        rows = [row("baseline", 50, "a", 800), row("window512", 60, "b", 640),
                row("baseline-end", 49, "a", None)]
        groups = perf.summarize(rows, settings)
        variant = next(g for g in groups if g["profile"]=="window512" and g["workload"]=="short")
        self.assertEqual(variant["output_matches"], 0)
        self.assertEqual(variant["delta_pct"], 20)
        self.assertEqual(variant["mean_tokens_per_j"], .8)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            perf.write_json(root/"PerformanceSummary.json", groups)
            (root/"PerformanceSummary.md").write_text(perf.summary_markdown(groups), encoding="utf-8")
            with self.assertRaises(ValueError):
                analyzer.analyze(root)
            perf.write_json(root/"Completed.json", {"complete": True})
            analyzer.analyze(root)
            self.assertEqual(json.loads((root/"Analysis.json").read_text()), groups)
            self.assertIn("Tokens/J", (root/"Analysis.md").read_text())


if __name__ == "__main__":
    unittest.main()
