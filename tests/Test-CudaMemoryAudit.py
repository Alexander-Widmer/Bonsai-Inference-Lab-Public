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
spec = importlib.util.spec_from_file_location("v8", ROOT/"scripts"/"Analyze-CudaMemoryV8.py")
v8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v8)
spec = importlib.util.spec_from_file_location("fixture", ROOT/"tests"/"Test-CudaTraceComparison.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def make_fixture(db, scale):
    expected = old.fixture(db, scale)
    kernel3 = old.KERNEL.replace("(int)4, (int)4", "(int)3, (int)4")
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("INSERT INTO StringIds VALUES (3, ?)", (kernel3,))
        con.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET demangledName=3 WHERE start=1000")
        con.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, bytes INTEGER, copyKind INTEGER, migrationCause INTEGER)')
        con.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?,?)",
                        [(990, 1050, 4096, 1, None), (1050, 1120, 1024, 1, 0), (2000, 3000, 8, 2, None)])
        con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET (start INTEGER, end INTEGER, bytes INTEGER)")
        con.execute("CREATE TABLE CUDA_UM_CPU_PAGE_FAULT_EVENTS (start INTEGER)")
        con.execute("INSERT INTO CUDA_UM_CPU_PAGE_FAULT_EVENTS VALUES (1010)")
        con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION (start INTEGER, end INTEGER, syncType INTEGER)")
        con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_SYNCHRONIZATION VALUES (1000, 1010, 1)")
        con.executemany("INSERT INTO StringIds VALUES (?,?)", [(4,"cudaStreamSynchronize_v3020"), (5,"cudaLaunchKernel")])
        con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, nameId INTEGER)")
        con.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?)", [(1005,1015,4),(1000,1020,5)])
    expected["top"] = [{"name":kernel3,"calls":1,"total_ns":100*scale},
                       {"name":old.KERNEL,"calls":1,"total_ns":200*scale},
                       {"name":old.OTHER,"calls":1,"total_ns":17}]
    targets = {r["name"]: {"label":label, "fast":r, "slow":r}
               for r,label in zip(expected["top"][:2], ("ptq3-4-true-true","ptq4-4-true-true"))}
    return expected, targets


class AuditTests(unittest.TestCase):
    def test_interval_union(self):
        w = v8.Intervals([(10,20),(15,30),(35,40),(40,45)])
        self.assertEqual(w.overlap(5,50),30)
        self.assertEqual(w.overlap(20,40),15)
        self.assertEqual(w.overlap(30,35),0)
        self.assertEqual(w.describe(0)["gap_ns"],5)
        self.assertEqual(v8.Intervals([]).overlap(0,100),0)

    def test_actual_sqlite_aggregation_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp)/"trace.sqlite"
            expected, targets = make_fixture(db,1)
            before = v8.V7.sha(db)
            r = v8.analyze(db,expected,targets,"fast")
            self.assertEqual(v8.V7.sha(db),before)
            self.assertEqual(r["inventory"]["CUDA_UM_CPU_PAGE_FAULT_EVENTS"]["rows"],1)
            self.assertIsNone(r["inventory"]["CUDA_UM_GPU_PAGE_FAULT_EVENTS"]["rows"])
            self.assertEqual(r["memset"]["status"],"NO_ROWS_IN_EXPORT")
            g = r["memcpy"]["groups"][0]
            self.assertEqual(g["bytes"],5120)
            self.assertEqual(g["timing"]["total_ns"],130)
            self.assertEqual(g["migration_cause_codes"],{"0":1})
            self.assertEqual(g["overlap"]["ptq3-4-true-true"],{"events":2,"summed_overlap_ns":100})
            self.assertEqual(r["runtime_api"]["excluded_api_rows"],1)
            self.assertEqual(r["runtime_api"]["groups"][0]["category"],"cudaStreamSynchronize_v3020")
            self.assertEqual(r["synchronization"]["groups"][0]["timing"]["total_ns"],10)
            self.assertEqual(r["kernel_timeline"]["union_ns"],317)
            self.assertEqual(r["driver_api"]["status"],"NOT_RECORDED_OR_EXPORTED")
            expected["calls"] += 1
            with self.assertRaisesRegex(ValueError,"census mismatch"):
                v8.analyze(db,expected,targets,"fast")

    def test_partial_schema_and_null_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp)/"trace.sqlite"
            expected, targets = make_fixture(db,1)
            with closing(sqlite3.connect(db)) as con, con:
                con.execute("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=NULL WHERE start=990")
                con.execute("ALTER TABLE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION DROP COLUMN syncType")
            r = v8.analyze(db,expected,targets,"fast")
            self.assertIsNone(r["memcpy"]["groups"][0]["bytes"])
            self.assertEqual(r["memcpy"]["groups"][0]["unknown_byte_rows"],1)
            self.assertEqual(r["synchronization"]["status"],"UNSUPPORTED_SCHEMA")

    def test_end_to_end_and_hash_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tuning = root/"LocalData"/"Tuning"
            for name,scale in ((old.FAST,1),(old.SLOW,9)):
                p = root/"LocalData"/"ProfilingPrivate"/name
                p.mkdir(parents=True)
                (p/"trace.nsys-rep").write_bytes(b"synthetic")
                expected,_ = make_fixture(p/"trace.sqlite",scale)
                d = tuning/name
                d.mkdir(parents=True)
                for filename,data in (("RunManifest.json",old.manifest()),
                    ("Completed.json",{"complete":True,"profiled":True,"tool":"systems"}),
                    ("PerformanceSummary.json",{"kind":"cuda-profiling-v6","data":{"cuda_gpu_kern_sum":expected}})):
                    (d/filename).write_text(json.dumps(data),encoding="utf-8")
            # Fixed V7/V8 timestamps avoid same-second fixture collisions.
            with patch.object(v8.V7,"datetime") as clock, patch.object(v8.V7.subprocess,"run") as runner:
                clock.now.return_value.strftime.return_value="2026-12-17_20-22-27"
                v8.V7.main(argparse.Namespace(fast=old.FAST,slow=old.SLOW,no_publish=True),root)
                runner.assert_not_called()
            args = argparse.Namespace(v7_session="2026-12-17_20-22-27", no_publish=True)
            with patch.object(v8,"datetime") as clock, patch.object(v8.subprocess,"run") as runner:
                clock.now.return_value.strftime.return_value="2026-12-17_20-23-27"
                v8.main(args,root)
                runner.assert_not_called()
            d = tuning/"2026-12-17_20-23-27"
            self.assertFalse(v8.V7.read_json(d/"Completed.json")["profiled"])
            self.assertEqual(v8.V7.read_json(d/"PerformanceSummary.json")["kind"],"cuda-offline-v8")
            (root/"LocalData"/"ProfilingPrivate"/old.FAST/"trace.nsys-rep").write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError,"hash mismatch"):
                v8.main(args,root)


if __name__ == "__main__":
    unittest.main()
