"""V20 offline selection and fail-closed geometry tests."""
import csv
import io
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location("v20",Path(__file__).resolve().parents[1]/"scripts"/"Profile-CudaV20.py")
v20=importlib.util.module_from_spec(spec);spec.loader.exec_module(v20)


class LargeControlTests(unittest.TestCase):
    def setUp(self):
        self.windows=[dict(start_ns=100+i*100,end_ns=150+i*100) for i in range(6)]
        self.records=[(1,2,v20.v19.V13_SHAPE)]
        self.counts=[]
        for i,w in enumerate(self.windows):
            t=w["start_ns"]
            self.records.append((t,t+1,v20.v19.V13_SHAPE))
            if i not in (2,5):
                self.records.extend([(t+2,t+3,v20.LARGE),(t+4,t+5,v20.LARGE)])
                self.counts.append(3)
            else:
                self.counts.append(1)

    def test_ordinal_includes_startup(self):
        s=v20.select_ordinal(self.records,self.windows,self.counts)
        self.assertEqual(s["launch_skip"],2)
        self.assertEqual(s["per_request_first_large_ordinal"],[1,1,None,1,1,None])

    def test_ambiguous_order_rejected(self):
        self.records.insert(1,self.records[0])
        with self.assertRaisesRegex(ValueError,"ordering"):
            v20.select_ordinal(self.records,self.windows,self.counts)

    def test_gap_rejected(self):
        self.records.insert(4,(151,152,v20.LARGE))
        with self.assertRaisesRegex(ValueError,"outside"):
            v20.select_ordinal(self.records,self.windows,self.counts)

    def test_counts_rejected(self):
        self.counts[0]+=1
        with self.assertRaisesRegex(ValueError,"census"):
            v20.select_ordinal(self.records,self.windows,self.counts)

    def test_wrong_geometry_rejected(self):
        with self.assertRaisesRegex(ValueError,"large Control3"):
            v20.validate_row({"launch":v20.v19.V13_SHAPE},"reference")
        with self.assertRaisesRegex(ValueError,"large Control3"):
            v20.validate_row({"launch":v20.LARGE},"rows2")

    def test_both_shapes_compatible(self):
        ref=v20.validate_row({"launch":v20.LARGE},"reference")
        rows=v20.validate_row({"launch":v20.ROWS2},"rows2")
        self.assertTrue(all(r in rows for r in ref))
        self.assertEqual({r["blocks_per_row"] for r in ref},{136,273})

    def test_probe_schedule_and_metrics(self):
        s=v20.plan(1,probe=True)
        self.assertEqual(s["kind"],v20.PROBE_KIND)
        self.assertEqual([r["runtime"] for r in s["schedule"]],["reference"])
        self.assertFalse(s["comparison"])
        self.assertEqual(v20.selected_metrics("gpu__time_duration.sum Unit: ns",True),
                         list(v20.TIMING_METRICS))
        with self.assertRaises(ValueError):
            v20.selected_metrics("gpu__time_duration.sum.other",True)
        with self.assertRaises(ValueError):
            v20.plan(2,probe=True)

    def test_timing_only_csv_and_full_counter_rejection(self):
        v10=v20.v10
        metric=v20.TIMING_METRICS[0]
        values={"ID":"0","Kernel Name":v20.v13.symbol("control3","reference"),
                **{m:str(v20.LARGE[k]) for m,k in v10.LAUNCH.items()},metric:"123.45"}
        buf=io.StringIO()
        writer=csv.writer(buf)
        writer.writerow(values.keys())
        writer.writerow(["nsecond" if m==metric else "" for m in values])
        writer.writerow(values.values())
        row=v10.parse_raw(buf.getvalue(),"control3",[metric],[v20.LARGE],
                          values["Kernel Name"],required_metrics=v20.TIMING_METRICS)
        self.assertEqual(row["metrics"],{metric:{"value":123.45,"unit":"nsecond"}})
        with self.assertRaises(ValueError):
            v10.parse_raw(buf.getvalue(),"control3",v10.REQUIRED,[v20.LARGE],values["Kernel Name"])

    def timing_rows(self):
        settings=v20.plan(3,timing_only=True)
        values={1:(1000,900),2:(1200,1200),3:(1000,1100)}
        rows=[]
        for item in settings["schedule"]:
            n=item["runtime"]
            rows.append(dict(item,launch=v20.LARGE if n=="reference" else v20.ROWS2,
                metrics={v20.TIMING_METRICS[0]:{"value":values[item["run"]][n=="rows2"],"unit":"ns"}},
                reported_replay_pass_counts=[1]))
        return settings,rows

    def test_timing_pairs(self):
        settings,rows=self.timing_rows()
        self.assertEqual(settings["kind"],v20.TIMING_KIND)
        self.assertTrue(settings["require_single_pass"])
        self.assertEqual([r["runtime"] for r in rows],
                         ["reference","rows2","rows2","reference","reference","rows2"])
        summary=v20.timing_summary(rows,settings)
        self.assertAlmostEqual(summary["paired_latency_change_pct"]["min"],-10)
        self.assertEqual(summary["paired_latency_change_pct"]["median"],0)
        self.assertAlmostEqual(summary["paired_latency_change_pct"]["max"],10)
        self.assertFalse(summary["all_pairs_rows2_faster"])
        self.assertFalse(summary["native_throughput_measured"])
        self.assertFalse(summary["proven_same_tensor"])
        self.assertEqual(summary["pairs_count"],3)
        self.assertIn("Median paired latency change",v20.render_timing(summary))

    def test_invalid_timing_pair_rejected(self):
        for key,value in (("reported_replay_pass_counts",[2]),
                          ("reported_replay_pass_counts",[]),
                          ("metrics",{v20.TIMING_METRICS[0]:{"value":100,"unit":"ms"}}),
                          ("metrics",{v20.TIMING_METRICS[0]:{"value":float("nan"),"unit":"ns"}}),
                          ("launch",v20.v19.V13_SHAPE)):
            settings,rows=self.timing_rows()
            rows[1][key]=value
            with self.assertRaises(ValueError):
                v20.timing_summary(rows,settings)
        settings,rows=self.timing_rows()
        for invalid in (rows[:-1],[rows[1],rows[0],*rows[2:]]):
            with self.assertRaises(ValueError):
                v20.timing_summary(invalid,settings)
        with self.assertRaises(ValueError):
            v20.plan(1,probe=True,timing_only=True)

    def test_schedule_and_guarded_flags(self):
        s=v20.plan(3)
        self.assertEqual([r["runtime"] for r in s["schedule"]],
                         ["reference","rows2","rows2","reference","reference","rows2"])
        self.assertEqual(s["flags"],v20.v15.flags("draft2"))
        self.assertEqual(s["power_limit_w"],100)
        self.assertEqual(s["workload"],"long")
        self.assertIsNone(s["launch_skip"])
        self.assertFalse(s["deploy"] or s["production_changes"])


if __name__=="__main__":
    unittest.main()
