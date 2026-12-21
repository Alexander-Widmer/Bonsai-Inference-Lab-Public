import argparse
import csv
import importlib.util
import io
import unittest
import tempfile
from unittest.mock import Mock, patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("v10", ROOT/"scripts"/"Profile-CudaV10.py")
v10 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v10)
SHAPE = dict(gridX=1451,gridY=1,gridZ=1,blockX=128,blockY=1,blockZ=1,
             registersPerThread=168,staticSharedMemory=0,dynamicSharedMemory=11808)

def options(**kw):
    return argparse.Namespace(**dict(v9_session="2026-12-17_20-56-56",
                                     targets="gate3",runs=1,skip=0)|kw)

def raw(target="gate3", change=None, two=False):
    values = {"ID":"0","Process ID":"123","Kernel Name":v10.symbol(target),
              **{m:str(SHAPE[k]) for m,k in v10.LAUNCH.items()},
              **{m:"42.000000" for m in v10.REQUIRED},v10.OPTIONAL[0]:"n/a"}
    if change:
        values.update(change)
    header = list(values)
    units = {m:"sector" for m in (v10.LOCAL_LOAD,v10.LOCAL_STORE)}
    units["gpu__time_duration.sum"] = "nsecond"
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["==PROF== import"])
    writer.writerow(header)
    writer.writerow([units.get(m,"") for m in header])
    writer.writerow([values[m] for m in header])
    if two:
        writer.writerow([values[m] for m in header])
    return buffer.getvalue()

class CounterTests(unittest.TestCase):
    def test_plan(self):
        plan = v10.plan(options(targets="all",runs=2))
        self.assertEqual(len(plan["schedule"]),8)
        self.assertEqual(plan["launch_count"],1)
        self.assertEqual(plan["power_limit_w"],100)
        self.assertEqual(plan["flags"],{**v10.v5.BASE,"--spec-draft-n-max":"2"})
        self.assertEqual(plan["schedule"],v10.plan(options(targets="all",runs=2))["schedule"])
        for args in (dict(targets="gate3,gate3"),dict(targets="bad"),dict(runs=4),dict(skip=33)):
            with self.assertRaises(ValueError):
                v10.plan(options(**args))
    def test_pinned_symbol(self):
        self.assertEqual(v10.v9.symbol_hash(v10.symbol("gate3")),
                         "4dc1f1d77d87fde1c89a6641287633b3b7224230480e3640ecb1f8aba0650d71")
        self.assertEqual(v10.v9.symbol_hash(v10.symbol("gate4")),
                         "378eb40dffaa2f98b76b84be942a2d4101b753f04774ab60f2e2878cf5d15b5c")
    def test_available_metrics(self):
        raw = "\n".join((*v10.REQUIRED,v10.OPTIONAL[0],v10.OPTIONAL[1]+"_other"))
        self.assertEqual(v10.metric_plan(raw),[*v10.REQUIRED,v10.OPTIONAL[0]])
        with self.assertRaises(ValueError):
            v10.metric_plan(v10.LOCAL_LOAD)
    def test_args(self):
        settings = v10.plan(options())
        args = v10.profiler_args(settings,"gate3",v10.REQUIRED,"report")
        for flag,value in (("--clock-control","none"),("--cache-control","none"),
                           ("--pipeline-boost-state","dynamic"),("--config-file","off"),
                           ("--launch-count","1"),("--kill","yes"),("--kernel-name",v10.symbol("gate3")),
                           ("--graph-profiling","node")):
            self.assertEqual(args[args.index(flag)+1],value)
    def test_raw(self):
        result = v10.parse_raw(raw(),"gate3",[*v10.REQUIRED,v10.OPTIONAL[0]],[SHAPE])
        self.assertEqual(result["launch"],SHAPE)
        self.assertEqual(result["metrics"][v10.LOCAL_LOAD],{"value":42.0,"unit":"sector"})
        self.assertIsNone(result["metrics"][v10.OPTIONAL[0]]["value"])
        zero = v10.parse_raw(raw(change={v10.LOCAL_LOAD:"0"}),"gate3",v10.REQUIRED,[SHAPE])
        self.assertEqual(zero["metrics"][v10.LOCAL_LOAD]["value"],0)
    def test_raw_fails_closed(self):
        for data in (raw(target="gate4"),raw(change={"launch__grid_dim_x":"1452"}),raw(two=True),
                     raw(change={v10.LOCAL_LOAD:"n/a"}),raw(change={v10.LOCAL_STORE:"1;2"}),
                     raw(change={"gpu__time_duration.sum":"0"}),raw(change={v10.LOCAL_LOAD:"-1"}),""):
            with self.assertRaises(ValueError):
                v10.parse_raw(data,"gate3",v10.REQUIRED,[SHAPE])
    def test_optional_scalars(self):
        self.assertEqual(v10.scalar("1.25e3"),1250)
        for bad in ("N/A","NaN","inf","-1","1,25","1;2",""):
            self.assertIsNone(v10.scalar(bad))

    def test_swiss_grouped_scalars(self):
        for separator in ("'", "\u2019", "\u00a0", "\u202f", " "):
            self.assertEqual(v10.scalar(f"1{separator}451"),1451)
            self.assertEqual(v10.scalar(f"2{separator}123{separator}456.5"),2123456.5)
        for bad in ("1'45", "12’34.5", "1234’567", "1’234'567", "1,234", "1.2’34", "1’234;2"):
            self.assertIsNone(v10.scalar(bad))

    def test_raw_windows_codepage(self):
        source = raw(change={"launch__grid_dim_x":"1’451",
                             "launch__shared_mem_per_block_dynamic":"11’808",
                             v10.LOCAL_LOAD:"12’345",
                             "gpu__time_duration.sum":"2’770.5"})
        for encoding in ("cp1252", "utf-8", "utf-8-sig", "utf-16"):
            data = source.encode(encoding)
            if encoding == "cp1252":
                self.assertIn(b"\x92", data)
                with self.assertRaises(UnicodeDecodeError):
                    data.decode("utf-8-sig", errors="strict")
            decoded, detected = v10.decode_raw(data)
            self.assertEqual(detected,encoding)
            result = v10.parse_raw(decoded,"gate3",v10.REQUIRED,[SHAPE])
            self.assertEqual(result["launch"],SHAPE)
            self.assertEqual(result["metrics"][v10.LOCAL_LOAD]["value"],12345)
            self.assertEqual(result["metrics"]["gpu__time_duration.sum"]["value"],2770.5)
        with self.assertRaises(UnicodeDecodeError):
            v10.decode_raw(b"\xef\xbb\xbf\x92")

    def test_capture_owned_process_cleanup(self):
        settings = v10.plan(options())
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp)/"test.log"
            proc = Mock()
            proc.poll.return_value = None
            proc.wait.return_value = 0
            env = {}
            with patch.object(v10.subprocess,"Popen",return_value=proc), \
                 patch.object(v10.v5,"wait_ready") as ready, \
                 patch.object(v10.v4,"request",side_effect=ConnectionResetError), \
                 patch.object(v10.v4,"require_free_port") as free, \
                 patch.object(v10.v6,"terminate_owned") as cleanup:
                self.assertEqual(v10.bounded_capture(["ncu"],log,env,settings),
                                 "INTERRUPTED_BY_PROFILER_OR_TRANSPORT")
                ready.assert_called_once_with(proc)
                cleanup.assert_called_once_with(proc)
                free.assert_called_once()
            with patch.object(v10.subprocess,"Popen",return_value=proc), \
                 patch.object(v10.v5,"wait_ready",side_effect=RuntimeError("startup")), \
                 patch.object(v10.v4,"request") as request, \
                 patch.object(v10.v6,"terminate_owned") as cleanup:
                with self.assertRaisesRegex(RuntimeError,"startup"):
                    v10.bounded_capture(["ncu"],log,env,settings)
                request.assert_not_called()
                cleanup.assert_called_once_with(proc)

    def test_cap_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"gpu.csv"
            sampler = Mock()
            cells = ["2026-12-17", "99", "100", "7000", "8192", "90", "70", "50", "900", "6801"]
            sampler.rows = [(1.0,cells)]
            v10.gpu_samples(path,sampler,0.0)
            self.assertTrue(path.is_file())
            cells[2] = "200"
            with self.assertRaises(RuntimeError):
                v10.gpu_samples(path,sampler,0.0)

    def test_report_extensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp)/"gate3-r1"
            compressed = trace.with_suffix(".ncu-repz")
            legacy = trace.with_suffix(".ncu-rep")
            with self.assertRaises(FileNotFoundError):
                v10.find_report(trace)
            compressed.touch()
            with self.assertRaisesRegex(ValueError,"Empty"):
                v10.find_report(trace)
            compressed.write_bytes(b"compressed fixture")
            self.assertEqual(v10.find_report(trace),compressed)
            legacy.write_bytes(b"legacy fixture")
            with self.assertRaisesRegex(ValueError,"Ambiguous"):
                v10.find_report(trace)
            compressed.unlink()
            self.assertEqual(v10.find_report(trace),legacy)

    def test_recover_compressed_report_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp)/"gate3-r1"
            rep = trace.with_suffix(".ncu-repz")
            rep.write_bytes(b"compressed fixture")
            log = trace.with_suffix(".log")
            log.write_text("0.04.524.856 I slot launch_slot_: id 0\n"
                           f'==PROF== Profiling "{v10.symbol("gate3")}": 0%\n'
                           "....50%....100% - 8 passes\n"
                           f"==PROF== Report: C:/example/{rep.name}\n")
            output = trace.with_suffix(".csv")
            settings = v10.plan(options())
            settings.update(metrics_collected=list(v10.REQUIRED),
                            expected_shapes={"gate3":{"shapes":[SHAPE]}})
            item = settings["schedule"][0]
            def fake_import(args, path, env, timeout):
                self.assertEqual(args[args.index("--import")+1],str(rep))
                self.assertNotIn("--launch-count",args)
                path.write_text(raw(),encoding="utf-8")
            with patch.object(v10.v6,"run_logged",side_effect=fake_import) as runner:
                row = v10.import_capture("ncu",{},settings,item,trace,output,
                                         "ORIGINAL_REQUEST_STATUS_NOT_RECORDED",recovered=True)
                runner.assert_called_once()
                self.assertEqual(row["report_format"],".ncu-repz")
                self.assertEqual(row["reported_replay_pass_counts"],[8])
                self.assertEqual(row["report_sha256"],v10.v4.sha(rep))
            log.write_text("==PROF== Report: " + rep.name)
            with patch.object(v10.v6,"run_logged") as runner:
                with self.assertRaisesRegex(ValueError,"Insufficient"):
                    v10.import_capture("ncu",{},settings,item,trace,output,"unknown",recovered=True)
                runner.assert_not_called()

    def test_partial_recovery_requires_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = v10.plan(options(targets="gate3,gate4",runs=1))
            trace = root/"gate3-r1"
            trace.with_suffix(".ncu-repz").write_bytes(b"fixture")
            trace.with_suffix(".log").write_text("fixture")
            sampler = Mock()
            sampler.rows = [(1.0,["2026-12-17","99","100","7000","8192","90","70","50","900","6801"])]
            v10.gpu_samples(root/"gate3-r1-gpu.csv",sampler,0.0)
            with self.assertRaisesRegex(ValueError,"Incomplete"):
                v10.recovery_items(settings,root,root,False)
            present,missing = v10.recovery_items(settings,root,root,True)
            self.assertEqual([x["target"] for x in present],["gate3"])
            self.assertEqual(missing,["gate4-r1"])
            path = root/"gate3-r1-gpu.csv"
            path.write_text(path.read_text().replace(",100,",",200,"))
            with self.assertRaisesRegex(ValueError,"telemetry/cap"):
                v10.recovery_items(settings,root,root,True)

    def test_offline_recovery_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            timestamp = "2026-12-17_21-09-30"
            original = root/"LocalData"/"Tuning"/timestamp
            private = root/"LocalData"/"ProfilingPrivate"/timestamp
            original.mkdir(parents=True)
            private.mkdir(parents=True)
            settings = v10.plan(options())
            settings.update(metrics_collected=list(v10.REQUIRED), metrics_not_advertised=list(v10.OPTIONAL),
                            expected_shapes={"gate3":{"shapes":[SHAPE]}},
                            v9_summary_sha256="fixture", expected_artifacts={}, source_trace_sessions=[],
                            gpu={"driver":"fixture", "power_limit_w":100}, tool_version="NCU fixture")
            manifest = original/"RunManifest.json"
            v10.v4.write_json(manifest, settings)
            old_hash = v10.v4.sha(manifest)
            rep = private/"gate3-r1.ncu-repz"
            rep.write_bytes(b"fixture")
            (private/"gate3-r1.log").write_text("slot launch_slot_\n"
                                                f'==PROF== Profiling "{v10.symbol("gate3")}": 0%\n'
                                                "....100% - 8 passes\n"
                                                f"==PROF== Report: {rep.name}\n")
            sampler = Mock()
            sampler.rows = [(1.0,["2026-12-17","99","100","7000","8192","90","70","50","900","6801"])]
            v10.gpu_samples(original/"gate3-r1-gpu.csv",sampler,0.0)
            dest = original.parent/"2026-12-17_21-12-00"
            dest.mkdir()
            args = options(recover_session=timestamp,allow_partial_recovery=False,no_publish=True)
            def fake_import(command, output, env, timeout):
                self.assertEqual(command[command.index("--import")+1],str(rep))
                output.write_bytes(raw(change={v10.LOCAL_LOAD:"12’345"}).encode("cp1252"))
            with patch.object(v10,"evidence",return_value={"gpu":{"driver":"fixture"}}), \
                 patch.object(v10.shutil,"which",return_value="ncu"), \
                 patch.object(v10.v4,"call",side_effect=["NCU fixture"," ".join(v10.IMPORT_ARGS)]), \
                 patch.object(v10.v4,"session",return_value=dest), \
                 patch.object(v10.v6,"run_logged",side_effect=fake_import), \
                 patch.object(v10.v4,"gpu_guard") as gpu, \
                 patch.object(v10,"bounded_capture") as capture, \
                 patch.object(v10.v5,"publish") as publish:
                v10.recover(args,root)
                gpu.assert_not_called()
                capture.assert_not_called()
                publish.assert_called_once_with(dest,True)
            final = v10.v9.V7.read_json(dest/"Completed.json")
            self.assertTrue(final["recovered_offline"])
            self.assertTrue(final["complete_original_schedule"])
            self.assertEqual(v10.v9.V7.read_json(dest/"RunManifest.json")["recovered_from"],timestamp)
            results = v10.v9.V7.read_json(dest/"PerformanceSummary.json")["data"]
            self.assertEqual(results[0]["raw_encoding"],"cp1252")
            self.assertEqual(results[0]["metrics"][v10.LOCAL_LOAD]["value"],12345)
            self.assertEqual(v10.v4.sha(manifest),old_hash)
            self.assertFalse((original/"Completed.json").exists())

if __name__ == "__main__":
    unittest.main()
