"""V12 offline tests. No GPU, build tools, model weight downloads or publication."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("v12", ROOT/"scripts"/"Experiment-CudaV12.py")
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def commands(src,build,suffix=""):
    return [{"file":str(src/"ggml"/"mmvq.cu"),"directory":str(build),
             "command":f'nvcc --generate-code=arch=compute_86,code=[sm_86] -I"{src}" -o "{build/"x.obj"}" {suffix}',
             "output":str(build/"x.obj")}]


def static(rows,reg=100,stack=16):
    lines=["Fatbin elf code:","arch = sm_86"]
    for n in (3,4):
        for f,g in ((0,0),(1,0),(1,1)):
            lines.extend([f" Function _ZL21mul_mat_vec_ptq1_0_ptILi{n}ELi{rows}ELb{f}ELb{g}EEvPKvS1_:",
                          f"  REG:{reg} STACK:{stack} SHARED:0 LOCAL:0 CONSTANT[0]:512"])
    return "\n".join(lines)+"\n"


def rows(runs=4, gain=1.05):
    result=[]
    for workload in ("short","long","vision"):
        for rnd in range(1,runs+1):
            for profile in m.RUNTIMES:
                result.append(dict(Profile=profile,Workload=workload,Run=rnd,Status="OK",
                    PromptTokens=100,ProcessedPromptTokens=100,Tokens=512,
                    Generation=60*(gain if profile=="rows2" else 1),PromptTPS=200,
                    Seconds=9.0,EnergyJ=800,DraftTokens=250,AcceptedDraftTokens=230,
                    PeakVRAMMiB=7000,OutputSHA256="same",
                    QualityStatus="PASS" if workload=="vision" else "NOT_SCORED",
                    CorrectFields=17 if workload=="vision" else None))
    return result


class V12Tests(unittest.TestCase):
    def test_plan_single_patch_and_balanced_pairs(self):
        p=m.plan()
        c=p["comparison"]
        self.assertEqual((p["patch"]["from"],p["patch"]["to"]),(4,2))
        self.assertEqual(p["options"],m.build.OPTIONS)
        self.assertEqual(p["build_target"],"ggml-cuda")
        self.assertEqual(c["requests"],24)
        self.assertEqual(len(c["schedule"]),16)
        self.assertEqual(c["flags"]["--spec-draft-n-max"],"2")
        self.assertEqual(c["flags"]["--spec-draft-p-min"],"0.25")
        self.assertEqual(c["required_backend_shapes"],12)
        for mode in ("text","vision"):
            self.assertEqual([x["runtime"] for x in c["schedule"] if x["mode"]==mode],
                             ["reference","rows2","rows2","reference"]*2)
        self.assertFalse(p["deploy"] or p["production_changes"])
        self.assertEqual(m.plan(draft=1)["comparison"]["flags"]["--spec-draft-p-min"],"0.00")
        self.assertFalse(m.plan(build_only=True)["gpu_workload"])
        self.assertIsNone(m.plan(build_only=True)["comparison"])
        self.assertFalse(m.plan(candidate_session="2026-12-17_23-36-00")["build_required"])

    def test_invalid_plans(self):
        for args in (dict(jobs=5),dict(runs=1),dict(draft=3),dict(candidate_session="../bad"),
                     dict(build_only=True,candidate_session="2026-12-17_23-36-00")):
            with self.assertRaises(ValueError):
                m.plan(**args)

    def test_cli_plan(self):
        r=subprocess.run([sys.executable,str(ROOT/"scripts"/"Experiment-CudaV12.py"),"--plan-only"],
                         capture_output=True,text=True,check=True)
        self.assertEqual(json.loads(r.stdout),m.plan())

    def test_exact_single_line_patch(self):
        raw=b"before\n"+m.OLD+b"\nafter\n"
        expected=b"before\n"+m.NEW+b"\nafter\n"
        with patch.dict(m.PATCH,original_blob=m.build.git_blob(raw)):
            with patch.object(m,"PATCHED_BLOB",m.build.git_blob(expected)):
                self.assertEqual(m.patch_header(raw),expected)
                for x in (raw+b"changed",raw.replace(m.OLD,m.NEW),raw+raw):
                    with self.assertRaises(ValueError): m.patch_header(x)
            with self.assertRaises(ValueError): m.patch_header(raw)

    def test_patch_source_state(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)
            target=src/m.HEADER; target.parent.mkdir(parents=True)
            target.write_bytes(b"patched")
            with patch.object(m.build,"SOURCE_BLOBS",{m.HEADER:"unused"}), \
                 patch.object(m,"PATCHED_BLOB",m.build.git_blob(b"patched")):
                successful=[m.build.REVISION,"M "+m.HEADER,"1\t1\t"+m.HEADER]
                with patch.object(m.build,"capture",side_effect=successful):
                    m.verify_patch(src,"git",{})
                for bad in ([m.build.REVISION,"M other","1\t1\t"+m.HEADER],
                            [m.build.REVISION,"M "+m.HEADER,"2\t1\t"+m.HEADER]):
                    with patch.object(m.build,"capture",side_effect=bad):
                        with self.assertRaises(ValueError): m.verify_patch(src,"git",{})

    def test_command_comparison_rejects_other_flags(self):
        a,b,c,d=map(Path,("/ref/src","/ref/build","/candidate/src","/candidate/build"))
        with patch.object(m,"REFERENCE_CUDA_COMMAND_COUNT",1):
            self.assertEqual(m.audit_commands(commands(a,b),a,b,commands(c,d),c,d),1)
            for flags in ("-O0","-DPTQ1_0_PT_ROWS_34=2","--maxrregcount=128"):
                with self.assertRaises(ValueError):
                    m.audit_commands(commands(a,b),a,b,commands(c,d,flags),c,d)
            broken=commands(c,d); broken[0]["command"]=broken[0]["command"].replace("sm_86","sm_89")
            with self.assertRaises(ValueError):
                m.audit_commands(commands(a,b),a,b,broken,c,d)

    def test_resource_audit_new_specializations_and_delta(self):
        paired=m.resource_delta(m.static_resources(static(4,168,608),4),
                                m.static_resources(static(2,100,16),2))
        self.assertEqual(len(paired),6)
        self.assertEqual(paired[0]["reference"]["REG"],168)
        self.assertEqual(paired[0]["rows2"]["STACK"],16)
        for data in ("",static(4),static(2)+static(4),static(2)+static(2,99,17)):
            with self.assertRaises(ValueError): m.static_resources(data,2)
        self.assertEqual(m.static_resources(static(2)+static(2),2)[0]["candidates"][0]["occurrences"],2)

    def test_stage_only_cuda_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            ref=root/"ref"; ref.mkdir()
            candidate=root/"compiled.dll"; candidate.write_bytes(b"new CUDA")
            for name in (m.DLL,"ggml-base.dll","llama-server.exe"):
                (ref/name).write_bytes(name.encode())
            inv=m.b.inventory(ref)
            with patch.object(m,"REFERENCE_RUNTIME",inv):
                staged=m.stage_runtime(ref,candidate,root/"new")
                self.assertEqual(staged[m.DLL],m.build.fingerprint(candidate))
                self.assertEqual(staged["ggml-base.dll"],inv["ggml-base.dll"])
                self.assertEqual(m.b.inventory(ref),inv)
                with self.assertRaises(FileExistsError): m.stage_runtime(ref,candidate,root/"new")

    def test_dll_guard(self):
        inv=dict(m.REFERENCE_RUNTIME)
        inv[m.DLL]={"bytes":1,"sha256":"new"}
        m.verify_dll_only(inv)
        for bad in (m.REFERENCE_RUNTIME,{**inv,"another.dll":{"bytes":1,"sha256":"x"}},
                    {**inv,"ggml-base.dll":{"bytes":1,"sha256":"x"}}):
            with self.assertRaises(ValueError): m.verify_dll_only(bad)

    def test_dependency_guard(self):
        m.validate_dependencies({"cuda_dependencies":m.REFERENCE_CUDA})
        with self.assertRaises(RuntimeError): m.validate_dependencies({"cuda_dependencies":{}})

    def test_same_backend_cases(self):
        case={"op":"MUL_MAT","shape":[1,2,3],"parameters":"x"}
        a={"status":"PASS","executed":18,"cases":[case]*18}
        m.compare_backend(a,a)
        for bad in ({**a,"executed":17},{**a,"status":"FAIL"},{**a,"cases":[{**case,"parameters":"y"}]*18}):
            with self.assertRaises(ValueError): m.compare_backend(a,bad)

    def test_decision_promising(self):
        result=m.evaluated(rows(),m.plan()["comparison"])
        self.assertEqual(result["decision"],"PROMISING_REPLICATE")
        self.assertTrue(result["equivalence_pass"])
        self.assertEqual(len(result["pair_details"]),12)
        self.assertFalse(result["deploy"])
        self.assertAlmostEqual(result["comparisons"][0]["paired_mean_delta_pct"],5)

    def test_screening_no_false_promotion(self):
        s=m.plan()["comparison"]
        self.assertEqual(m.evaluated(rows(gain=1.02),s)["decision"],"NO_CLEAR_IMPROVEMENT")
        self.assertEqual(m.evaluated(rows(runs=2),m.plan(runs=2)["comparison"])["decision"],"SMOKE_ONLY")
        a=rows(); a[0]["EnergyJ"]=None
        self.assertEqual(m.evaluated(a,s)["decision"],"INCOMPLETE_ENERGY_EVIDENCE")
        for field,val in (("OutputSHA256","different"),("AcceptedDraftTokens",229),("PromptTokens",99)):
            a=rows(); a[0][field]=val
            self.assertEqual(m.evaluated(a,s)["decision"],"EQUIVALENCE_OR_QUALITY_FAILED")
        a=rows(); a[-1]["Status"]="QUALITY_FAIL"; a[-1]["QualityStatus"]="FAIL"
        self.assertEqual(m.evaluated(a,s)["decision"],"EQUIVALENCE_OR_QUALITY_FAILED")
        a=rows()[:-1]
        self.assertEqual(m.evaluated(a,s)["decision"],"EQUIVALENCE_OR_QUALITY_FAILED")

    def test_long_consistency_and_energy_regression(self):
        s=m.plan()["comparison"]
        a=rows(gain=1.10)
        next(r for r in a if r["Workload"]=="long" and r["Profile"]=="rows2")["Generation"]=59
        self.assertEqual(m.evaluated(a,s)["decision"],"NO_CLEAR_IMPROVEMENT")
        a=rows(gain=1.10)
        for r in a:
            if r["Profile"]=="rows2": r["EnergyJ"]=900
        self.assertEqual(m.evaluated(a,s)["decision"],"NO_CLEAR_IMPROVEMENT")


if __name__=="__main__":
    unittest.main()
