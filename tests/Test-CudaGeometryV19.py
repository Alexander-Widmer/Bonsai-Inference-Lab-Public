"""Synthetic geometry census, reproducibility and safety tests."""
import importlib.util
from pathlib import Path
import sqlite3
import tempfile
import unittest
from contextlib import closing

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("v19",ROOT/"scripts"/"Analyze-CudaGeometryV19.py")
v19=importlib.util.module_from_spec(spec);spec.loader.exec_module(v19)
NAME="void mul_mat_vec_ptq1_0_pt<(int)3, (int)4, (bool)1, (bool)0>(const void *)"
SHAPE=tuple(v19.V13_SHAPE.values())
LARGE=(3840,*SHAPE[1:])
S=1_000_000_000


class GeometryTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.db=Path(temp.name)/"trace.sqlite"
        self.events=[]
        rows=[(0,100,1,*SHAPE)]
        for i,n in enumerate(v19.v18.COUNTS):
            start=(12+i*10)*S
            rows.append((start,start+100,1,*SHAPE))
            if n>1:
                rows.extend([(start+200,start+600,1,*LARGE),(start+700,start+1100,1,*LARGE)])
            self.events.append(dict(sequence=i+1,phase="warmup" if i<2 else "probe",
                completion_tokens=n,prompt_tokens=2797,output_sha256=str(n),
                draft_tokens=n//2,accepted_draft_tokens=n//3,
                start_ns=start+S-1000,end_ns=start+S+2000))
        with closing(sqlite3.connect(self.db)) as con,con:
            con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY,value TEXT)")
            con.execute("INSERT INTO StringIds VALUES (1,?)",(NAME,))
            fields=",".join(f"{f} INTEGER" for f in v19.FIELDS)
            con.execute(f'CREATE TABLE {v19.v7.TABLE} (start INTEGER,end INTEGER,demangledName INTEGER,{fields})')
            con.executemany(f'INSERT INTO {v19.v7.TABLE} VALUES ({",".join("?" for _ in range(3+len(SHAPE)))})',rows)
        groups=v19.v18.kernel_groups(self.db)
        self.summary=v19.v18.summarize(groups,self.events)
        self.seq=v19.reconstruct(self.db,self.events,self.summary)

    def test_plan_is_offline(self):
        p=v19.plan()
        self.assertFalse(p["gpu_workload"] or p["production_changes"] or p["deploy"])
        self.assertEqual(p["source_session"],"2026-12-18_16-58-52")

    def test_rank_different_shape(self):
        r=v19.rank(v19.census(self.db,self.seq))
        c=r["control3_recommended"]
        self.assertEqual(c["launch"]["gridX"],3840)
        self.assertFalse(c["matches_v13_control3_geometry"])
        self.assertTrue(c["reproducible_count"])
        self.assertEqual(c["pairs"][0]["delta_calls"],2)
        self.assertAlmostEqual(c["mean_delta_ns_per_token"],800/127)
        self.assertEqual(len(r["geometry_groups"]),2)

    def test_reject_summary_mismatch(self):
        self.summary["requests"][0]["kernel_calls"]+=1
        with self.assertRaisesRegex(ValueError,"replay differs"):
            v19.reconstruct(self.db,self.events,self.summary)

    def test_reject_missing_resource(self):
        with closing(sqlite3.connect(self.db)) as con,con:
            con.execute(f"UPDATE {v19.v7.TABLE} SET registersPerThread=NULL WHERE start>0")
        with self.assertRaisesRegex(ValueError,"Invalid or missing"):
            v19.census(self.db,self.seq)

    def test_reject_wrong_request_totals(self):
        self.seq[2]["kernels"][NAME][0]+=1
        with self.assertRaisesRegex(ValueError,"does not reproduce"):
            v19.census(self.db,self.seq)

    def test_no_recommendation_when_counts_differ(self):
        data=v19.census(self.db,self.seq)
        key=next(k for k in data[4] if k[2]==LARGE)
        data[4][key][0]+=1
        self.assertIsNone(v19.rank(data)["control3_recommended"])


if __name__=="__main__":
    unittest.main()
