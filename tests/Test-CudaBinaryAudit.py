import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v9", ROOT/"scripts"/"Analyze-CudaBinaryV9.py")
v9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v9)
spec = importlib.util.spec_from_file_location("fixture", ROOT/"tests"/"Test-CudaTraceComparison.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

FAST, SLOW = old.FAST, old.SLOW
V7_SESSION = "2026-12-17_20-22-27"
V8_SESSION = "2026-12-17_20-31-31"


def symbol(k):
    n,r,f,g = k
    return f"_ZL21mul_mat_vec_ptq1_0_ptILi{n}ELi{r}ELb{f}ELb{g}EEvPKvS1_"


def resources(arch="sm_86"):
    result = ["Fatbin elf code:", f"arch = {arch}", "Resource usage:", " Common:", "  GLOBAL:0"]
    for key in sorted(v9.KEYS):
        result.extend([f" Function {symbol(key)}:", "  REG:168 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:512"])
    return "\n".join(result)+"\n"


def sass(arch="sm_86"):
    result = ["Fatbin elf code:", f"arch = {arch}", f"code for {arch}"]
    for key in sorted(v9.KEYS):
        result.extend([f"Function : {symbol(key)}",
                       ' .headerflags @"EF_CUDA_SM86"',
                       " /*0000*/ LDG.E.128 R4, [R8.64] ; /* 0x0000000000000000 */",
                       "                                   /* 0x000fc00000000000 */",
                       " /*0010*/ @!P0 IMAD.MOV.U32 R8, RZ, RZ, R4 ;",
                       " /*0020*/ STS.128 [R8], R4 ;",
                       " /*0030*/ EXIT ;",
                       " /*0040*/ NOP ;"])
    return "\n".join(result)+"\n"


def write(directory, filename, obj):
    directory.mkdir(parents=True,exist_ok=True)
    (directory/filename).write_text(json.dumps(obj),encoding="utf-8")


def fixture(root, dll_meta):
    tuning = root/"LocalData"/"Tuning"
    m = old.manifest()
    m["artifacts"] = {"ggml-cuda.dll": dll_meta}
    m["runtime_version"] = "version: 0.7.0-dev (build 12303, commit ba8becbe8)"
    sources = [{"session": name,"sqlite_sha256":"a"*64,"nsys_rep_sha256":"b"*64} for name in (FAST,SLOW)]
    for name in (FAST,SLOW):
        write(tuning/name,"RunManifest.json",m)
        write(tuning/name,"Completed.json",{"complete":True,"profiled":True,"tool":"systems"})
        write(tuning/name,"PerformanceSummary.json",{"kind":"cuda-profiling-v6","data":{"cuda_gpu_kern_sum":{}}})
    meta = {"schema":7,"fast_session":FAST,"slow_session":SLOW,"sources":sources,
            "artifact_hashes":m["artifacts"],"source_flags":m["flags"],
            "prompt_sha256":m["prompt_sha256"],
            "completion_evidence":{"fast":m["completion_evidence"],"slow":m["completion_evidence"]}}
    rows = []
    for key in sorted(v9.KEYS):
        n,r,f,g = key
        rows.append({"name":f"void {v9.NAME}<(int){n}, (int){r}, (bool){f}, (bool){g}>(const void *)",
                     "launch":{"registersPerThread":168,"staticSharedMemory":0,"dynamicSharedMemory":128},
                     "fast":{"timing":{"calls":2,"total_ns":100}},
                     "slow":{"timing":{"calls":2,"total_ns":200}}})
    d7 = tuning/V7_SESSION
    write(d7,"RunManifest.json",meta)
    write(d7,"PerformanceSummary.json",{"kind":"cuda-offline-v7","data":{"launch_groups":rows}})
    write(d7,"Completed.json",{"complete":True,"profiled":False,"tool":"offline-sqlite"})
    d8 = tuning/V8_SESSION
    write(d8,"RunManifest.json",{"schema":8,"fast_session":FAST,"slow_session":SLOW,"sources":sources,
                               "v7_session":V7_SESSION,"v7_summary_sha256":v9.V7.sha(d7/"PerformanceSummary.json")})
    write(d8,"PerformanceSummary.json",{"kind":"cuda-offline-v8","data":{}})
    write(d8,"Completed.json",{"complete":True,"profiled":False,"tool":"offline-sqlite"})


class BinaryAuditTests(unittest.TestCase):
    def test_symbol_and_arch_matching(self):
        selected = v9.parse_resources((resources("sm_80")+resources()).splitlines())
        self.assertEqual(set(selected),v9.KEYS)
        self.assertEqual(selected[(3,4,1,1)][0]["resources"]["REG"],168)
        self.assertIsNone(v9.key_from_symbol(symbol((3,4,1,1)).replace("_ZL21","_ZL22")))
        self.assertIsNone(v9.key_from_symbol("prefix"+symbol((3,4,1,1))))
        with self.assertRaisesRegex(ValueError,"lacks exact"):
            v9.parse_resources(resources("sm_89").splitlines())

    def test_missing_duplicate_and_incomplete(self):
        repeated = v9.parse_resources((resources()+resources()).splitlines())
        self.assertEqual(repeated[(4,4,0,0)][0]["occurrences"],2)
        self.assertEqual(len(repeated[(4,4,0,0)]),1)
        with self.assertRaisesRegex(ValueError,"Missing static resources"):
            v9.parse_resources(resources().replace("STACK:0","").splitlines())
        with self.assertRaisesRegex(ValueError,"lacks exact"):
            v9.parse_resources(resources().replace(symbol((4,4,1,1)),"_Z3foov").splitlines())

    def test_sass_exactness_and_histogram(self):
        selected = v9.parse_resources(resources().splitlines())
        rows = v9.parse_sass((sass("sm_90")+sass()).splitlines(),selected)
        self.assertEqual(rows[(3,4,1,1)][0]["static_instruction_slots"],5)
        self.assertEqual(rows[(3,4,1,1)][0]["predicated_slots"],1)
        self.assertEqual(rows[(3,4,1,1)][0]["base_opcode_counts"]["LDG"],1)
        self.assertEqual(rows[(3,4,1,1)][0]["opcode_counts"]["IMAD.MOV.U32"],1)
        self.assertNotIn("R8",json.dumps(v9.public_candidate(rows[(3,4,1,1)][0])))
        with self.assertRaisesRegex(ValueError,"Missing SM_86 SASS"):
            v9.parse_sass(sass("sm_90").splitlines(),selected)
        with self.assertRaisesRegex(ValueError,"duplicate SASS"):
            v9.parse_sass(sass().replace("/*0020*/","/*0010*/").splitlines(),selected)
        with self.assertRaisesRegex(ValueError,"Unrecognized"):
            v9.parse_sass(sass().replace("EXIT ;","unexpected ;").splitlines(),selected)

    def test_multiple_distinct_bodies_do_not_collapse(self):
        selected = v9.parse_resources((resources()+resources()).splitlines())
        # Identical opcodes, different operands and encoded words.
        different = sass().replace("R8.64", "R12.64").replace("0x000fc00000000000", "0x000fc00000000001")
        found = v9.parse_sass((sass()+different).splitlines(), selected)
        for candidates in found.values():
            self.assertEqual(len(candidates),2)
            self.assertEqual(candidates[0]["opcode_sequence_sha256"],
                             candidates[1]["opcode_sequence_sha256"])
            self.assertNotEqual(candidates[0]["disassembly_text_sha256"],
                                candidates[1]["disassembly_text_sha256"])
        with tempfile.TemporaryDirectory() as d:
            fixture(Path(d),v9.EXPECTED_DLL)
            _, variants = v9.provenance(Path(d),V8_SESSION)
            result = v9.combine(variants,selected,found)
            self.assertTrue(all(r["candidate_status"] == "AMBIGUOUS_CANDIDATES"
                                and r["static_instruction_slots"] is None for r in result))

    def test_distinct_resources_or_occurrence_counts_remain_ambiguous(self):
        selected = v9.parse_resources((resources()+resources().replace("REG:168","REG:169")).splitlines())
        found = v9.parse_sass((sass()+sass()).splitlines(),selected)
        with tempfile.TemporaryDirectory() as d:
            fixture(Path(d),v9.EXPECTED_DLL)
            _, variants = v9.provenance(Path(d),V8_SESSION)
            result = v9.combine(variants,selected,found)
            self.assertTrue(all(r["candidate_status"] == "AMBIGUOUS_CANDIDATES"
                                and r["static_resources"] is None for r in result))
            self.assertEqual([r["trace_resources_match"] for r in result[0]["resource_candidates"]],[True,False])
            selected = v9.parse_resources((resources()+resources()).splitlines())
            found = v9.parse_sass(sass().splitlines(),selected)
            result = v9.combine(variants,selected,found)
            self.assertTrue(all(r["candidate_status"] == "AMBIGUOUS_CANDIDATES" for r in result))

    def test_same_template_different_full_symbols(self):
        selected = v9.parse_resources((resources()+resources().replace("EEvPKvS1_","EEvPKvS2_")).splitlines())
        self.assertEqual(len(v9.selected_symbols(selected)),12)
        found = v9.parse_sass((sass()+sass().replace("EEvPKvS1_","EEvPKvS2_")).splitlines(), selected)
        self.assertTrue(all(len(candidates)==2 for candidates in found.values()))
        with tempfile.TemporaryDirectory() as d:
            fixture(Path(d),v9.EXPECTED_DLL)
            _, variants = v9.provenance(Path(d),V8_SESSION)
            result = v9.combine(variants,selected,found)
            self.assertTrue(all(r["candidate_status"] == "AMBIGUOUS_CANDIDATES" for r in result))
            partial = v9.parse_sass(sass().splitlines(),selected)
            result = v9.combine(variants,selected,partial)
            self.assertTrue(all(r["candidate_status"] == "AMBIGUOUS_CANDIDATES"
                                and len(r["missing_sass_symbol_sha256"]) == 1 for r in result))
        with self.assertRaisesRegex(ValueError,"Missing SM_86 SASS"):
            v9.parse_sass(sass().replace(symbol((4,4,1,1)), "_Z3foov").splitlines(),selected)

    def test_source_provenance_and_resource_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root,v9.EXPECTED_DLL)
            meta,variants = v9.provenance(root,V8_SESSION)
            self.assertEqual(meta["source"]["commit"],v9.REVISION)
            selected = v9.parse_resources(resources().splitlines())
            assembly = v9.parse_sass(sass().splitlines(),selected)
            rows = v9.combine(variants,selected,assembly)
            self.assertEqual(len(rows),6)
            self.assertEqual(rows[0]["slow_fast_ratio"],2)
            selected[(3,4,1,1)][0]["resources"]["REG"]=169
            with self.assertRaisesRegex(ValueError,"resource mismatch"):
                v9.combine(variants,selected,assembly)
            p=root/"LocalData"/"Tuning"/V7_SESSION/"PerformanceSummary.json"
            p.write_text(p.read_text()+" ",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"V7 evidence"):
                v9.provenance(root,V8_SESSION)

    def test_dll_guard(self):
        with tempfile.TemporaryDirectory() as d:
            dll=Path(d)/"ggml-cuda.dll"
            dll.write_bytes(b"fixture")
            with self.assertRaisesRegex(ValueError,"differs"):
                v9.check_dll(dll)
            exact={"bytes":dll.stat().st_size,"sha256":v9.V7.sha(dll)}
            with patch.object(v9,"EXPECTED_DLL",exact):
                v9.check_dll(dll)
                dll.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError,"differs"):
                    v9.check_dll(dll)

    def test_complete_offline_workflow_no_publication_or_gpu(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            dll=root/"ggml-cuda.dll"
            dll.write_bytes(b"fixture")
            exact={"bytes":dll.stat().st_size,"sha256":v9.V7.sha(dll)}
            fixture(root,exact)
            def fake_tool(tool, options, output, private):
                self.assertEqual(output.parent,private)
                if options == ["--version"]:
                    output.write_text("CUDA 13.5 fixture",encoding="utf-8")
                elif "--dump-resource-usage" in options:
                    self.assertEqual(options,["--gpu-architecture","sm_86","--dump-resource-usage",dll])
                    output.write_text(resources()+resources(),encoding="utf-8")
                else:
                    self.assertEqual(options[:4],["--gpu-architecture","sm_86","--dump-sass","--function"])
                    self.assertEqual(set(options[4].split(",")),{symbol(k) for k in v9.KEYS})
                    output.write_text(sass()+sass(),encoding="utf-8")
            with patch.object(v9,"EXPECTED_DLL",exact), patch.object(v9.shutil,"which",return_value="/fake/cuobjdump"), \
                 patch.object(v9,"run_tool",side_effect=fake_tool) as runner, patch.object(v9.subprocess,"run") as proc, \
                 patch.object(v9,"datetime") as clock:
                clock.now.return_value.strftime.return_value="2026-12-17_20-40-00"
                v9.main(argparse.Namespace(v8_session=V8_SESSION,dll=str(dll),no_publish=True),root)
                self.assertEqual(runner.call_count,3)
                proc.assert_not_called()
            out=root/"LocalData"/"Tuning"/"2026-12-17_20-40-00"
            self.assertEqual({p.name for p in out.iterdir()},{"RunManifest.json","PerformanceSummary.json","PerformanceSummary.md","Completed.json"})
            summary=v9.V7.read_json(out/"PerformanceSummary.json")
            self.assertEqual(summary["kind"],"cuda-offline-v9")
            self.assertEqual(len(summary["data"]["variants"]),6)
            self.assertTrue(all(r["candidate_status"] == "REPEATED_SAME_OBSERVED_RECORDS"
                                for r in summary["data"]["variants"]))
            self.assertNotIn("_ZL21",json.dumps(summary))
            self.assertFalse(v9.V7.read_json(out/"Completed.json")["profiled"])
            self.assertEqual(v9.V7.sha(dll),exact["sha256"])


if __name__ == "__main__":
    unittest.main()
