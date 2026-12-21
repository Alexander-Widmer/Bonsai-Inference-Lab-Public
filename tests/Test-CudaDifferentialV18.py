"""Offline V18 trace attribution and safety checks; no GPU or profiler required."""
import copy
import importlib.util
from pathlib import Path
import sqlite3
import tempfile
import unittest
from contextlib import closing

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v18", ROOT/"scripts"/"Profile-CudaV18.py")
v18 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v18)
S = 1_000_000_000


def fixture(db):
    events = []
    rows = [(0, 100, 1)]
    for i,n in enumerate(v18.COUNTS):
        start = (12+i*10)*S
        rows.extend([(start,start+1_000_000,1),
                     (start+500_000,start+2_000_000,2)])
        if n>1:
            rows.append((start+2_000_000,start+10_000_000,2))
        events.append(dict(sequence=i+1,phase="warmup" if i<2 else "probe",
                           completion_tokens=n,prompt_tokens=2797,output_sha256=str(n),
                           draft_tokens=n//2,accepted_draft_tokens=n//3,
                           start_ns=start+S-10_000_000,end_ns=start+S+20_000_000))
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY,value TEXT)")
        con.executemany("INSERT INTO StringIds VALUES (?,?)",[(1,"prefill"),(2,"gate")])
        con.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL ("start" INTEGER,"end" INTEGER,demangledName INTEGER)')
        con.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?)",rows)
    return events


class DifferentialTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db=Path(self.temp.name)/"trace.sqlite"
        self.events=fixture(self.db)
        self.groups=v18.kernel_groups(self.db)

    def test_plan(self):
        p=v18.plan()
        self.assertEqual([r["tokens"] for r in p["schedule"]],[256,256,1,128,128,1])
        self.assertEqual(p["flags"]["--spec-draft-p-min"],"0.25")
        self.assertEqual(p["flags"]["--cache-type-k"],"q8_0")
        self.assertEqual(p["flags"]["--cache-type-v"],"q8_0")
        self.assertEqual(p["power_limit_w"],100)
        self.assertEqual(p["capture_seconds"],300)
        self.assertEqual(p["request_timeout_seconds"],60)
        self.assertEqual(p["deadline_margin_seconds"],10)
        self.assertIn("--duration=300",v18.profiler_args(Path("trace")))
        self.assertFalse(p["deploy"] or p["production_changes"] or p["profiler_replay"])

    def test_observed_schedule_fits_capture(self):
        # Replay the measured five durations with conservative startup/validation
        # overhead and six five-second gaps. No actual GPU load.
        elapsed=25+6*5+sum((20.72,28.17,16.27,22.25,22.16))
        self.assertGreater(v18.require_request_budget(elapsed,6),70)

    def test_reject_insufficient_capture_budget(self):
        self.assertEqual(v18.require_request_budget(230,6),70)
        with self.assertRaisesRegex(RuntimeError,"budget insufficient before request 6"):
            v18.require_request_budget(230.01,6)
        with self.assertRaises(RuntimeError):
            v18.require_request_budget(300,6)

    def test_union_and_overlap(self):
        self.assertEqual(len(self.groups),7)
        self.assertEqual(self.groups[3]["total_ns"],2_500_000)
        self.assertEqual(self.groups[3]["active_ns"],2_000_000)

    def test_summary(self):
        result=v18.summarize(self.groups,self.events)
        self.assertEqual(result["ignored_startup_groups"],1)
        for pair in result["pairs"]:
            self.assertEqual(pair["delta_kernel_ns"],8_000_000)
            self.assertEqual(pair["delta_active_ns"],8_000_000)
            self.assertEqual(pair["top"][0]["name"],"gate")
            self.assertAlmostEqual(pair["delta_kernel_ns_per_extra_token"],8_000_000/127)

    def test_reject_extra_and_missing_group(self):
        for groups in (self.groups[:-1],self.groups+[v18.new_group(100*S)]):
            with self.assertRaises(ValueError):
                v18.align(groups,self.events)

    def test_ambiguous_match(self):
        extra=copy.deepcopy(self.groups[1:])
        for g in extra:
            g["start_ns"]+=100*S;g["end_ns"]+=100*S
        with self.assertRaises(ValueError):
            v18.align(self.groups+extra,self.events)

    def test_mismatched_hash(self):
        self.events[4]["output_sha256"]="different"
        with self.assertRaisesRegex(ValueError,"Non-reproducible"):
            v18.summarize(self.groups,self.events)

    def test_mismatched_prompt(self):
        self.events[4]["prompt_tokens"]+=1
        with self.assertRaisesRegex(ValueError,"Unequal prompt"):
            v18.summarize(self.groups,self.events)

    def test_one_token_no_draft(self):
        response=dict(content="text",timings=dict(prompt_n=2797,predicted_n=1,draft_n=0,draft_n_accepted=0))
        self.assertEqual(v18.request_evidence(response,1)["draft_tokens"],0)
        response["timings"]["draft_n_accepted"]=1
        with self.assertRaises(ValueError):
            v18.request_evidence(response,1)

    def test_incomplete_request(self):
        with self.assertRaises(ValueError):
            v18.request_evidence(dict(content="",timings=dict(prompt_n=0,predicted_n=1)),128)


if __name__=="__main__":
    unittest.main()
