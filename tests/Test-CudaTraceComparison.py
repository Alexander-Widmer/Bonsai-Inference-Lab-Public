import argparse
from contextlib import closing
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cuda_v7", ROOT/"scripts"/"Compare-CudaTracesV7.py")
v7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v7)

KERNEL = "void mul_mat_vec_ptq1_0_pt<(int)4, (int)4, (bool)1, (bool)1>(const void *)"
OTHER = "unrelated kernel"
FAST = "2026-12-17_20-08-38"
SLOW = "2026-12-17_20-10-24"


def fixture(db, scale=1, changed_geometry=False, resources=True):
    fields = v7.GEOMETRY + (v7.RESOURCES[:3] if resources else ())
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        con.executemany("INSERT INTO StringIds VALUES (?, ?)", [(1, KERNEL), (2, OTHER)])
        con.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL ("start" INTEGER, "end" INTEGER, '
                    'demangledName INTEGER, streamId INTEGER, ' +
                    ", ".join(f"{name} INTEGER" for name in fields) + ")")
        shape1 = [64, 1, 1, 128, 1, 1]
        shape2 = [128 if changed_geometry else 64, 1, 1, 128, 1, 1]
        rows = [[1000, 1000+100*scale, 1, 7, *shape1],
                [10000, 10000+200*scale, 1, 7, *shape2],
                [20000, 20017, 2, 8, *shape1]]
        for row in rows:
            if resources:
                row.extend([32, 1024, 0])
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES ("+
                        ",".join("?" for _ in row)+")", row)
    return {"calls": 3, "total_ns": 300*scale+17, "top": [
        {"name": KERNEL, "calls": 2, "total_ns": 300*scale},
        {"name": OTHER, "calls": 1, "total_ns": 17}]}


def manifest():
    return {"tool": "systems", "cuda_graph_trace": "node", "flags": {"--spec-draft-n-max": "2"},
            "artifacts": {"ggml-cuda.dll": {"sha256": "a"*64}},
            "prompt_sha256": "b"*64, "workload": "short", "tokens": 256,
            "seed": 42, "temperature": 0, "runtime_version": "fixture",
            "tool_version": "fixture", "gpu": {"power_limit_w": 100}, "target": "server",
            "capture_seconds": 90, "clock_control": "unchanged", "cache_control": "unchanged",
            "removed_environment_keys": [],
            "completion_evidence": {"prompt_tokens": 20, "completion_tokens": 256,
                                    "draft_tokens": 234, "accepted_draft_tokens": 137,
                                    "output_sha256": "c"*64}}


class OfflineTests(unittest.TestCase):
    def test_same_shape_slow_kernel(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            x, y = root/"fast.sqlite", root/"slow.sqlite"
            ex, ey = fixture(x), fixture(y, scale=9)
            hashes = v7.sha(x), v7.sha(y)
            fast, slow = v7.read_trace(x, ex), v7.read_trace(y, ey)
            result = v7.compare(fast, slow)
            self.assertEqual(hashes, (v7.sha(x), v7.sha(y)))
            self.assertTrue(result["same_geometry_counts"])
            self.assertTrue(result["same_signature_counts"])
            self.assertTrue(result["same_ordered_signature_hash"])
            self.assertTrue(result["required_resource_metadata_complete"])
            self.assertEqual(result["kernels"][0]["slow_fast_total_ratio"], 9)
            launch = result["launch_groups"][0]
            self.assertEqual(launch["launch"]["registersPerThread"], 32)
            self.assertEqual(launch["launch"]["dynamicSharedMemory"], 0)
            self.assertIsNone(launch["launch"]["localMemoryPerThread"])
            self.assertEqual(launch["fast"]["timing"]["median_ns"], 150)
            self.assertEqual(launch["fast"]["first_relative_ns"], 0)
            self.assertEqual(launch["fast"]["distinct_ids"]["streamId"], 1)
            self.assertIsNone(launch["fast"]["distinct_ids"]["contextId"])

    def test_shape_difference_and_optional_absence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            x, y = root/"fast.sqlite", root/"slow.sqlite"
            a = v7.read_trace(x, fixture(x))
            b = v7.read_trace(y, fixture(y, changed_geometry=True, resources=False))
            result = v7.compare(a, b)
            self.assertFalse(result["same_optional_columns"])
            self.assertFalse(result["same_geometry_counts"])
            self.assertFalse(result["same_signature_counts"])
            self.assertFalse(result["same_ordered_signature_hash"])
            self.assertFalse(result["required_resource_metadata_complete"])
            self.assertEqual(len(result["launch_groups"]), 3)
            self.assertTrue(all(g["slow_fast_total_ratio"] is None for g in result["launch_groups"]))

    def test_reject_mismatched_census_and_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory)/"fixture.sqlite"
            expected = fixture(db)
            expected["calls"] += 1
            with self.assertRaisesRegex(ValueError, "census mismatch"):
                v7.read_trace(db, expected)
            expected["calls"] -= 1
            expected["top"][0]["calls"] += 1
            with self.assertRaisesRegex(ValueError, "PTQ kernel mismatch"):
                v7.read_trace(db, expected)
            with closing(sqlite3.connect(db)) as con, con:
                con.execute("DROP TABLE StringIds")
            with self.assertRaisesRegex(ValueError, "Unsupported SQLite export schema"):
                v7.read_trace(db, expected)

    def test_provenance_guard(self):
        a, b = manifest(), manifest()
        v7.validate_pair(a, b)
        b["completion_evidence"]["output_sha256"] = "d"*64
        with self.assertRaisesRegex(ValueError, "output_sha256"):
            v7.validate_pair(a, b)
        b = manifest()
        b["flags"]["--spec-draft-n-max"] = "1"
        with self.assertRaisesRegex(ValueError, "flags"):
            v7.validate_pair(a, b)

    def test_export_only_when_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder/"trace.nsys-rep").write_bytes(b"synthetic")
            def export(args, **kwargs):
                self.assertEqual(args[:5], ["nsys", "export", "--type", "sqlite", "--force-overwrite=false"])
                (folder/"trace.sqlite").write_bytes(b"synthetic")
            with patch.object(v7.subprocess, "run", side_effect=export) as runner:
                self.assertTrue(v7.ensure_sqlite(folder).exists())
                self.assertTrue(v7.ensure_sqlite(folder).exists())
                self.assertEqual(runner.call_count, 1)

    def test_end_to_end_no_profiler_or_publish(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, scale in ((FAST, 1), (SLOW, 9)):
                folder = root/"LocalData"/"ProfilingPrivate"/name
                folder.mkdir(parents=True)
                (folder/"trace.nsys-rep").write_bytes(b"synthetic")
                expected = fixture(folder/"trace.sqlite", scale)
                source = root/"LocalData"/"Tuning"/name
                source.mkdir(parents=True)
                for file, data in (
                    ("RunManifest.json", manifest()),
                    ("Completed.json", {"complete": True, "profiled": True, "tool": "systems"}),
                    ("PerformanceSummary.json", {"kind": "cuda-profiling-v6",
                                                 "data": {"cuda_gpu_kern_sum": expected}})):
                    (source/file).write_text(json.dumps(data), encoding="utf-8")
            with patch.object(v7.subprocess, "run") as runner:
                v7.main(argparse.Namespace(fast=FAST, slow=SLOW, no_publish=True), root)
                runner.assert_not_called()
            session, = [p for p in (root/"LocalData"/"Tuning").iterdir() if p.name not in (FAST, SLOW)]
            self.assertEqual({p.name for p in session.iterdir()},
                             {"RunManifest.json", "PerformanceSummary.json", "PerformanceSummary.md", "Completed.json"})
            result = v7.read_json(session/"PerformanceSummary.json")
            self.assertTrue(result["data"]["same_signature_counts"])
            self.assertEqual(result["data"]["kernels"][0]["slow_fast_total_ratio"], 9)
            self.assertFalse(v7.read_json(session/"Completed.json")["profiled"])


if __name__ == "__main__":
    unittest.main()
