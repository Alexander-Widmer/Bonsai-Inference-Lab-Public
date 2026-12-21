"""Offline validation of V11 runtime comparison; no model, CUDA or server required."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v11runtime", ROOT/"scripts"/"Benchmark-RuntimeV11.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def backend_text():
    lines = ["Testing 2 devices", "Backend 1/2: CUDA0"]
    for shape in sorted(m.PLAIN):
        a,b,c = shape
        lines.append(f"  MUL_MAT(type_a=ptq1_0,type_b=f32,m={a},n={b},k={c},bs=[1,1],nr=[1,1],perm=[0,1,2,3]): \x1b[1;32mOK\x1b[0m")
    for a,b,c in sorted(m.GATES):
        lines.append(f"  MUL_MAT_VEC_FUSION(type=ptq1_0,glu_op=2,m={a},n={b},k={c},use_id=0,n_mats=1,n_used=1,b=0,with_bias=0,with_gate=1,with_lane_scale=0,batch_dims=[1,1],skip=0): OK")
    return "\n".join(lines+["  12/12 tests passed", "  Backend CUDA0: OK", "Backend 2/2: CPU", "  Skipping", "2/2 backends passed"])


def text_response():
    return {"content":"Test", "timings":{"predicted_n":512,"prompt_n":98,"predicted_per_second":58.0,
            "prompt_per_second":250.0,"draft_n":275,"draft_n_accepted":245}}


def image_response(expected):
    r = text_response()
    r.pop("content")
    r["choices"] = [{"message":{"content":json.dumps(expected)},"finish_reason":"stop"}]
    r["usage"] = {"completion_tokens":512,"prompt_tokens":1379}
    return r


def row(workload, name, rnd, status="OK"):
    return dict(Profile=name, Workload=workload, Run=rnd, Status=status, PromptTokens=98,
                ProcessedPromptTokens=98, Tokens=512, Generation=60 if name=="vendor" else 66,
                PromptTPS=200, Seconds=10, DraftTokens=300, AcceptedDraftTokens=270,
                EnergyJ=900, PeakVRAMMiB=7000, OutputSHA256="same",
                QualityStatus="PASS" if workload=="vision" else "NOT_SCORED", CorrectFields=17 if workload=="vision" else None)


class RuntimeTests(unittest.TestCase):
    def test_balanced_plan(self):
        p = m.plan()
        self.assertEqual(p["required_backend_shapes"],12)
        self.assertEqual(p["requests"],12)
        self.assertEqual(len(p["schedule"]),8)
        self.assertEqual(p["vision_fields"],17)
        self.assertFalse(p["deploy"] or p["production_changes"])
        for mode in ("text","vision"):
            self.assertEqual([x["runtime"] for x in p["schedule"] if x["mode"]==mode],["vendor","sm86","sm86","vendor"])
        self.assertEqual(m.plan(4)["requests"],24)
        self.assertEqual(m.plan(backend_only=True)["schedule"],[])
        self.assertEqual(m.plan(draft=2,p_min="0.25")["flags"]["--spec-draft-p-min"],"0.25")
        for kwargs in ({"runs":1},{"tokens":1},{"draft":3},{"p_min":"0.99"},{"vision_tokens":999}):
            with self.assertRaises(ValueError):
                m.plan(**kwargs)

    def test_cli_plan(self):
        r = subprocess.run([sys.executable,str(ROOT/"scripts"/"Benchmark-RuntimeV11.py"),"--plan-only"],
                           capture_output=True,text=True,check=True)
        self.assertEqual(json.loads(r.stdout),m.plan())

    def test_backend_complete(self):
        self.assertEqual(m.parse_backend(backend_text())["executed"],12)

    def test_backend_rejects_skip_or_failure(self):
        for status in ("not supported [CUDA0]","FAIL","skipping large tensors for speed"):
            with self.assertRaises(ValueError):
                m.parse_backend(backend_text().replace(": OK\n",": "+status+"\n",1))

    def test_backend_rejects_missing_shapes_counts_and_wrong_device(self):
        raw=backend_text()
        for invalid in (raw.replace("Backend 1/2: CUDA0","Backend 1/2: CPU"),
                        raw.replace("12/12 tests passed","11/12 tests passed"),
                        "\n".join(raw.splitlines()[:2]+raw.splitlines()[3:]),
                        "Backend 1/1: CUDA0\n0/0 tests passed\nBackend CUDA0: OK"):
            with self.assertRaises(ValueError):
                m.parse_backend(invalid)

    def test_runtime_env(self):
        d,t=Path("/test/runtime"),Path("/test/toolkit")
        source={"Path":"old","GGML_CUDA_FORCE_MMQ":"1","LLAMA_MTP_CHAIN":"1",
                "CUDA_PATH_V13_5":"other","CUDA_LAUNCH_BLOCKING":"1","CUBLAS_WORKSPACE_CONFIG":"bad",
                "SystemRoot":"/test/windows","TEMP":"keep"}
        e,removed=m.runtime_env(d,t,source)
        self.assertEqual(e["PATH"].split(os.pathsep),list(map(str,[d,t/"bin",t/"bin"/"x64",Path("/test/windows/System32"),Path("/test/windows")])))
        self.assertEqual(e["CUDA_PATH"],str(t))
        self.assertEqual(e["TEMP"],"keep")
        self.assertNotIn("Path",e)
        self.assertEqual(set(removed),set(source)-{"Path","SystemRoot","TEMP"})

    def test_build_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            s=root/"LocalData"/"Tuning"/m.BUILD_SESSION; s.mkdir(parents=True)
            b=root/"LocalData"/"BuildPrivate"/m.BUILD_SESSION/"build"/"bin"; b.mkdir(parents=True)
            for name in m.PINNED:
                (b/name).write_bytes(name.encode())
            fingerprints={name:m.build.fingerprint(b/name) for name in m.PINNED}
            manifest={"schema":11,"revision":m.build.REVISION,"options":m.build.OPTIONS,
                      "build_status":"PASS","patch":None,"artifacts":fingerprints}
            m.v4.write_json(s/"PerformanceSummary.json",manifest)
            m.v4.write_json(s/"Completed.json",{"complete":True,"executed_binaries":False})
            with patch.object(m,"PINNED",{name:(v["bytes"],v["sha256"]) for name,v in fingerprints.items()}):
                self.assertEqual(m.verify_build(root),b)
                manifest["patch"]="unexpected"
                m.v4.write_json(s/"PerformanceSummary.json",manifest)
                with self.assertRaises(ValueError): m.verify_build(root)
                manifest["patch"]=None
                m.v4.write_json(s/"PerformanceSummary.json",manifest)
                (b/"ggml-cuda.dll").write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError,"artifact mismatch"): m.verify_build(root)

    def test_text_metrics(self):
        r=m.metrics(text_response(),"short",512,{})
        self.assertEqual(r["Status"],"OK")
        self.assertEqual(r["QualityStatus"],"NOT_SCORED")
        self.assertEqual(r["AcceptedDraftTokens"],245)
        for key in ("predicted_n","draft_n","draft_n_accepted","predicted_per_second","prompt_n"):
            x=text_response(); x["timings"].pop(key)
            with self.assertRaises(ValueError): m.metrics(x,"long",512,{})
        with self.assertRaises(ValueError): m.metrics(text_response(),"short",1024,{})

    def test_vision_metrics(self):
        expected=m.vision.load_fixture()[0]["expected"]
        r=image_response(expected)
        x=m.metrics(r,"vision",512,expected)
        self.assertEqual((x["QualityStatus"],x["CorrectFields"],x["PromptTokens"],x["ProcessedPromptTokens"]),("PASS",17,1379,98))
        for invalid in ("{}", "", ["bad"]):
            r["choices"][0]["message"]["content"]=invalid
            self.assertEqual(m.metrics(r,"vision",512,expected)["Status"],"QUALITY_FAIL")
        r["usage"]["completion_tokens"]=511
        with self.assertRaises(ValueError): m.metrics(r,"vision",512,expected)

    def test_pairing_and_quality(self):
        rows=[row(w,n,r) for w in ("short","long","vision") for n in m.RUNTIMES for r in (1,2)]
        result=m.summarize(rows,m.plan())
        self.assertEqual([g["paired_runs"] for g in result],[2,2,2])
        self.assertAlmostEqual(result[0]["paired_mean_delta_pct"],10)
        self.assertEqual(result[0]["exact_output_matches"],2)
        rows[-1]["Status"]="QUALITY_FAIL"
        rows[-2]["PromptTokens"]=999
        rows[0]["EnergyJ"]=None
        result=m.summarize(rows,m.plan())
        self.assertEqual(result[-1]["paired_runs"],0)
        self.assertIsNone(result[0]["vendor"]["tokens_per_j"])

    def test_modules(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            d=root/"runtime"; d.mkdir()
            t=root/"toolkit"; (t/"bin").mkdir(parents=True)
            dll=t/"bin"/"cudart64_13.dll"; dll.write_bytes(b"cuda")
            paths=[str(d/n) for n in ("llama-server.exe","llama-server-impl.dll","ggml-cuda.dll")]+[str(dll)]
            with patch.object(m.subprocess,"run",return_value=SimpleNamespace(stdout=json.dumps(paths))):
                output=m.loaded_modules(SimpleNamespace(pid=1),"pwsh",d,t,root/"modules.json",{})
                self.assertEqual(output["cuda_dependencies"][dll.name],m.build.fingerprint(dll))
            for bad in (paths[:2],paths[:2]+[str(root/"ggml-cuda.dll")],paths[:3]+[str(root/"cublas64_13.dll")]):
                with patch.object(m.subprocess,"run",return_value=SimpleNamespace(stdout=json.dumps(bad))):
                    with self.assertRaises(RuntimeError):
                        m.loaded_modules(SimpleNamespace(pid=1),"pwsh",d,t,root/"modules.json",{})

    def test_temperature_guards(self):
        with patch.object(m.v4,"gpu_query",return_value=[["55","100"]]):
            self.assertEqual(m.temperature(),55)
        for data in ([["80","100"]],[["55","200"]],[["nan","100"]],[["55","nan"]],[]):
            with patch.object(m.v4,"gpu_query",return_value=data):
                with self.assertRaises(RuntimeError): m.temperature()


if __name__=="__main__":
    unittest.main()
