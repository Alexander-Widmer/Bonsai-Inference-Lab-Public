"""Hardware-free checks for the actual multimodal request, scoring and persistence."""
import base64
import csv
import importlib.util
import json
import tempfile
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[1] / "scripts" / "Benchmark-Vision.py"
spec = importlib.util.spec_from_file_location("vision", MODULE)
vision = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vision)


class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference, cls.image, cls.prompt = vision.load_fixture()
        cls.expected = cls.reference["expected"]

    def response(self, content=None, finish="stop"):
        if content is None:
            content = json.dumps(self.expected)
        return {"choices": [{"finish_reason": finish, "message": {
            "content": content, "reasoning_content": "internal reasoning"}}],
            "usage": {"prompt_tokens": 1400, "completion_tokens": 300},
            "timings": {"predicted_per_second": 50, "prompt_per_second": 200,
                        "draft_n": 100, "draft_n_accepted": 80}}

    def test_plan_and_actual_image_payload(self):
        profiles = vision.plan(Path("dummy"), "Both", 3, 4096, True)
        self.assertEqual([p["model"] for p in profiles], [vision.PLAIN, vision.MTP])
        self.assertEqual([p["draft"] for p in profiles], [0, 1])
        for p in profiles:
            self.assertIn("--mmproj", p["arguments"])
            self.assertEqual(p["context"], 16384)
            self.assertFalse(p["chained"])
            self.assertEqual(p["runs"], 3)
        self.assertNotIn("--spec-type", profiles[0]["arguments"])
        self.assertEqual(profiles[1]["arguments"][profiles[1]["arguments"].index("--spec-draft-n-max") + 1], "1")
        body = vision.request_body(vision.MTP, self.image, self.prompt, 4096)
        content = body["messages"][0]["content"]
        self.assertEqual(content[0], {"type": "text", "text": self.prompt})
        self.assertEqual(len(content), 2)
        self.assertEqual(content[1]["type"], "image_url")
        url = content[1]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/png;base64,"))
        self.assertEqual(base64.b64decode(url.split(",", 1)[1]), self.image)
        self.assertFalse(body["cache_prompt"])
        self.assertEqual(body["temperature"], 0)
        self.assertNotIn("0B17-I05", self.prompt)
        self.assertNotIn("return _cache[key];", self.prompt)

    def test_perfect_and_numeric_equivalence(self):
        actual = dict(self.expected, tests_passed=7.0, speed_difference_tps=44.50000001)
        score = vision.score_response(self.response(json.dumps(actual)), self.expected)
        self.assertEqual((score["status"], score["correct"]), ("PASS", 17))

    def test_wrong_numeric_type_and_extra_field(self):
        actual = dict(self.expected, tests_passed="7", tests_total=True, extra="unexpected")
        score = vision.score_response(self.response(json.dumps(actual)), self.expected)
        self.assertEqual((score["status"], score["correct"]), ("FAIL", 15))
        self.assertEqual(score["extra_fields"], ["extra"])
        self.assertFalse(vision.equal(True, 1))

    def test_extra_field_only_fails(self):
        score = vision.score_response(self.response(json.dumps(dict(self.expected, extra=1))), self.expected)
        self.assertEqual((score["status"], score["correct"]), ("FAIL", 17))

    def test_missing_and_null(self):
        actual = dict(self.expected, corrected_line=None)
        del actual["build_id"]
        score = vision.score_response(self.response(json.dumps(actual)), self.expected)
        self.assertEqual((score["status"], score["correct"]), ("FAIL", 15))
        self.assertFalse(score["fields"]["build_id"]["present"])

    def test_invalid_json(self):
        for content in ['{} trailing', '[]', '```json\n{}\n```', '{"a":1,"a":2}',
                        '{"a":NaN}', '{"a":1e999}']:
            with self.subTest(content=content):
                score = vision.score_response(self.response(content), self.expected)
                self.assertEqual((score["status"], score["correct"]), ("FAIL", 0))
                self.assertFalse(score["json_valid"])

    def test_incomplete_never_passes(self):
        score = vision.score_response(self.response(finish="length"), self.expected)
        self.assertEqual((score["status"], score["correct"]), ("INCOMPLETE", 17))
        score = vision.score_response(self.response("", finish="length"), self.expected)
        self.assertEqual((score["status"], score["correct"]), ("INCOMPLETE", 0))

    def test_run_writes_artifacts_and_separates_quality(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            profile = vision.plan(Path("dummy"), "MTP", 1, 4096, False)[0]
            body = vision.request_body(vision.MTP, self.image, self.prompt, 4096)
            with patch.object(vision, "http_json", return_value=self.response("", "length")) as request:
                row = vision.measured_run(profile, 1, body, self.expected, out)
                request.assert_called_once_with("/v1/chat/completions", body)
            self.assertEqual(row["Status"], "OK")
            self.assertEqual(row["QualityStatus"], "INCOMPLETE")
            self.assertEqual(row["CorrectFields"], 0)
            self.assertEqual(row["PromptTokens"], 1400)
            self.assertEqual(row["GpuStatus"], "DISABLED")
            tag = f"{vision.MTP}-run1"
            self.assertTrue((out / f"{tag}.json").is_file())
            self.assertTrue((out / f"{tag}-score.json").is_file())
            with patch.object(vision, "http_json", side_effect=TimeoutError("timeout")):
                failed = vision.measured_run(profile, 2, body, self.expected, out)
            self.assertEqual((failed["Status"], failed["QualityStatus"]), ("FAILED", "NOT_RUN"))
            vision.save_results(out, [row, failed])
            with (out / "Results.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["QualityStatus"], "INCOMPLETE")
            vision.summarize(out, [row, failed])
            self.assertIn("0/2", (out / "VisionSummary.md").read_text(encoding="utf-8"))


class GpuSamplerTests(unittest.TestCase):
    def fake_command(self, directory, buffered=False):
        # Simulate nvidia-smi with a real child process. No NVIDIA dependency.
        fake = directory / "fake_smi.py"
        header = ",".join(vision.GPU_QUERY.split(","))
        data = ",".join(["2026/12/17 05:00:00.000"] + ["1"] * (len(header.split(",")) - 1))
        fake.write_text(
            "import sys,time\n"
            "loop = '-l' in sys.argv\n"
            f"buffered = {buffered!r}\n"
            f"header = {header!r}\n"
            f"data = {data!r}\n"
            "if loop and buffered:\n"
            "    while True: time.sleep(1)\n"
            "print(header, flush=True)\n"
            "print(data, flush=True)\n"
            "if loop:\n"
            "    while True:\n"
            "        time.sleep(0.05)\n"
            "        print(data, flush=True)\n",
            encoding="utf-8")
        return [sys.executable, str(fake)]

    def collect(self, buffered):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            path = out / "gpu.csv"
            command = self.fake_command(out, buffered)
            sampler = vision.GpuSampler(path, command=command,
                                        startup_timeout=0.25 if buffered else 3,
                                        interval=0.05)
            try:
                sampler.start()
                self.assertTrue(sampler.ready.is_set())
                sampler.begin()
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    if sum(t >= sampler.started for t in sampler.arrivals) >= 2:
                        break
                    time.sleep(0.02)
                sampler.end()
            finally:
                result = sampler.finish()
            self.assertEqual(result["GpuMode"], "POLL" if buffered else "STREAM")
            self.assertEqual(result["GpuStatus"], "OK")
            self.assertGreaterEqual(result["GpuActiveSamples"], 2)
            self.assertEqual(result["GpuSamples"], vision.sample_count(path))
            with path.open(newline="", encoding="utf-8") as source:
                self.assertEqual(next(csv.reader(source))[-1], "sample_received_utc")
            self.assertIsNone(sampler.process)
            self.assertIsNone(sampler.thread)
            self.assertEqual(sampler.finish(), result)
            if buffered:
                self.assertIn("No live streaming sampler", result["GpuError"])

    def test_persistent_stdout_is_flushed(self):
        self.collect(False)

    def test_no_stream_samples_fall_back_to_polling(self):
        self.collect(True)

    def test_missing_executable_is_visible(self):
        with tempfile.TemporaryDirectory() as temp:
            sampler = vision.GpuSampler(Path(temp) / "gpu.csv")
            with patch.object(vision.shutil, "which", return_value=None):
                sampler.start()
            sampler.begin()
            sampler.end()
            result = sampler.finish()
            self.assertEqual(result["GpuStatus"], "NO_ACTIVE_SAMPLES")
            self.assertEqual(result["GpuActiveSamples"], 0)
            self.assertIn("not found", result["GpuError"])

    def test_baseline_not_counted_as_active(self):
        with tempfile.TemporaryDirectory() as temp:
            sampler = vision.GpuSampler(Path(temp) / "gpu.csv")
            sampler.arrivals = [10.0]
            sampler.started, sampler.ended = 11.0, 30.0
            result = sampler.finish()
            self.assertEqual(result["GpuSamples"], 1)
            self.assertEqual(result["GpuActiveSamples"], 0)
            self.assertEqual(result["GpuStatus"], "NO_ACTIVE_SAMPLES")

    def test_long_arrival_gap_is_partial(self):
        with tempfile.TemporaryDirectory() as temp:
            sampler = vision.GpuSampler(Path(temp) / "gpu.csv")
            sampler.mode = "STREAM"
            sampler.arrivals = [11.0, 20.0]
            sampler.started, sampler.ended = 10.0, 21.0
            result = sampler.finish()
            self.assertEqual(result["GpuStatus"], "PARTIAL")
            self.assertEqual(result["GpuMaxGapSeconds"], 9.0)


if __name__ == "__main__":
    unittest.main()
