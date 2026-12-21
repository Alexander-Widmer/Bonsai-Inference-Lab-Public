from pathlib import Path
import runpy
import unittest

v = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/Experiment-ResidencyV37.py"))


class Microbatch(unittest.TestCase):
    def test_plan(self):
        p = v["plan"]()
        self.assertEqual(p["flags"]["ub128"], {**p["flags"]["default"], "--ubatch-size": "128"})
        self.assertEqual(p["flags"]["default"]["--verbosity"], "4")
        self.assertEqual(p["flags"]["default"]["--ctx-size"], "16384")
        self.assertEqual([b["profile"] for b in p["schedule"]], ["default","ub128","ub128","default"]*2)
        self.assertEqual(sum(len(b["measure"]) for b in p["schedule"]), 24)
        self.assertFalse(p["deploy"])

    def test_log(self):
        check = v["verify_ubatch"]
        self.assertEqual(check("n_ubatch = 512\nn_ubatch = 32","default"), 512)
        self.assertEqual(check("n_ubatch = 128","ub128"), 128)
        for log, profile in [("", "ub128"), ("n_ubatch = 128","default"), ("n_ubatch = 512","ub128")]:
            with self.assertRaises(RuntimeError):
                check(log,profile)

    def test_server_log_levels(self):
        check = v["verify_ubatch"]
        warning = "W srv cap image_max_tokens (n_ubatch = 128) because mixed batch\r\n"
        with self.assertRaises(RuntimeError):
            check(warning, "ub128")
        for profile, flags in v["plan"]()["flags"].items():
            log = warning
            if int(flags.get("--verbosity", 3)) >= 4:
                value = flags.get("--ubatch-size", "512")
                log += f"0.01.003.002 I llama_context: n_ubatch              = {value}\r\n"
                log += "I llama_context: n_ubatch              = 32\r\n"
            self.assertEqual(check(log, profile), 512 if profile == "default" else 128)

    def test_screen(self):
        rows, telemetry = [], []
        for block in v["plan"]()["schedule"]:
            for w in block["measure"]:
                p,n,d,a,h = v["EXPECTED"][w]
                i = len(rows)
                rows.append(dict(Profile=block["profile"], Workload=w, Run=block["round"], Sequence=i,
                                 Status="OK", PromptTokens=p, ProcessedPromptTokens=p, Tokens=n,
                                 DraftTokens=d, AcceptedDraftTokens=a, OutputSHA256=h,
                                 QualityStatus="PASS", CorrectFields=17, Generation=68, Seconds=12,
                                 EnergyJ=1000, PeakVRAMMiB=7900 if block["profile"]=="default" else 7800))
                telemetry.append(dict(sequence=i,wddm=dict(available=False)))
        def result():
            return v["summarize"](rows,telemetry,dict(requests=24,gpu=dict(vram_mib=8192)))
        self.assertEqual(result()["decision"], "HEADROOM_PROMISING_REPLICATE")
        self.assertIn("Median seconds",v["render"](result()))
        rows[3]["Generation"]=20
        self.assertEqual(result()["decision"], "NO_CLEAR_HEADROOM_BENEFIT")
        rows[3]["OutputSHA256"]="bad"
        self.assertEqual(result()["decision"], "EQUIVALENCE_FAILED")


if __name__ == "__main__":
    unittest.main()
