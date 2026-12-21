"""Synthetic Systems geometry comparison and fail-closed evidence checks."""
import copy
import importlib.util
from pathlib import Path
import sqlite3
import tempfile
import unittest
from contextlib import closing

spec=importlib.util.spec_from_file_location("v21",Path(__file__).resolve().parents[1]/"scripts"/"Profile-CudaV21.py")
v21=importlib.util.module_from_spec(spec);spec.loader.exec_module(v21)


def fixture(path,runtime,duration):
    events=[]
    t=v21.TEMPLATES[runtime]
    name=f"void mul_mat_vec_ptq1_0_pt<(int){t[0]}, (int){t[1]}, (bool){t[2]}, (bool){t[3]}>(void*)"
    shape=v21.GEOMETRY[runtime]
    rows=[]
    for i,n in enumerate(v21.v18.COUNTS):
        start=(12+i*10)*10**9
        rows.append((start,start+1000,1,*shape.values()))
        if n>1:
            rows += [(start+1000,start+1000+duration,2,*shape.values()),
                     (start+1000+duration,start+1000+2*duration,2,*shape.values())]
        events.append(dict(sequence=i+1,phase="warmup" if i<2 else "probe",completion_tokens=n,prompt_tokens=2797,
                           output_sha256=str(n),draft_tokens=n//2,accepted_draft_tokens=n//3,
                           start_ns=start+10**9-1000,end_ns=start+10**9+1000+2*duration+2000))
    with closing(sqlite3.connect(path)) as con,con:
        con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY,value TEXT)")
        con.executemany("INSERT INTO StringIds VALUES (?,?)",[(1,"prefill"),(2,name)])
        fields=",".join(f"{f} INTEGER" for f in v21.v19.FIELDS)
        con.execute(f'CREATE TABLE {v21.v7.TABLE} (start INTEGER,end INTEGER,demangledName INTEGER,{fields})')
        con.executemany(f'INSERT INTO {v21.v7.TABLE} VALUES ({",".join("?" for _ in range(3+len(shape)))})',rows)
    return events


class TraceTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.ref=Path(temp.name)/"reference.sqlite"
        self.rows=Path(temp.name)/"rows2.sqlite"
        self.a=fixture(self.ref,"reference",10000)
        self.c=fixture(self.rows,"rows2",9000)

    def summaries(self):
        return (v21.capture_summary(self.ref,self.a,"reference"),
                v21.capture_summary(self.rows,self.c,"rows2"))

    def test_plan_no_replay(self):
        p=v21.plan()
        self.assertEqual(p["order"],["reference","rows2"])
        self.assertEqual(v21.plan(True)["order"],["rows2","reference"])
        self.assertEqual([r["tokens"] for r in p["schedule"]],[256,256,1,128,128,1])
        self.assertFalse(p["profiler_replay"] or p["production_changes"] or p["deploy"])

    def test_comparison(self):
        a,c=self.summaries()
        result=v21.compare(a,c)
        self.assertTrue(result["comparable"])
        self.assertAlmostEqual(result["mean_large_latency_change_pct"],-10)
        self.assertAlmostEqual(result["mean_total_kernel_delta_change_pct"],-10)
        self.assertFalse(result["native_throughput_measured"] or result["proven_same_tensor"])

    def test_mismatched_outputs(self):
        a,c=self.summaries()
        c["requests"][3]["evidence"]["output_sha256"]="different"
        result=v21.compare(a,c)
        self.assertFalse(result["comparable"])
        self.assertIsNone(result["mean_large_latency_change_pct"])

    def test_mismatched_draft_counts(self):
        a,c=self.summaries()
        c["requests"][3]["evidence"]["accepted_draft_tokens"]+=1
        self.assertFalse(v21.compare(a,c)["comparable"])

    def test_missing_geometry_diagnostic(self):
        with closing(sqlite3.connect(self.rows)) as con,con:
            con.execute(f"UPDATE {v21.v7.TABLE} SET dynamicSharedMemory=4704 WHERE demangledName=2")
        a,c=self.summaries()
        result=v21.compare(a,c)
        self.assertFalse(result["comparable"])
        self.assertIsNone(result["pairs"][0]["large_latency_change_pct"])

    def test_wrong_count_diagnostic(self):
        a,c=self.summaries()
        c["target_pairs"][1]["delta_calls"]+=1
        self.assertFalse(v21.compare(a,c)["comparable"])

    def test_census_inconsistent_rejected(self):
        seq,_,_=v21.v18.align(v21.v18.kernel_groups(self.ref),self.a)
        key=next(n for n in seq[0]["kernels"] if "mul_mat_vec" in n)
        seq[0]["kernels"][key][0]+=1
        with self.assertRaisesRegex(ValueError,"does not reproduce"):
            v21.geometry_census(self.ref,seq,"reference")


if __name__=="__main__":
    unittest.main()
