"""V19: read-only launch geometry attribution for the completed Gate34 V18 trace."""
import argparse
from collections import defaultdict
from contextlib import closing
import importlib.util
import json
from pathlib import Path
import re
import sqlite3

spec=importlib.util.spec_from_file_location("v18",Path(__file__).with_name("Profile-CudaV18.py"))
v18=importlib.util.module_from_spec(spec);spec.loader.exec_module(v18)
v7,v4,v5,ROOT=v18.v7,v18.v4,v18.v5,v18.ROOT
v14=v18.v15.v14
SOURCE="2026-12-18_16-58-52"
SQLITE_SHA="9a86ee43d125661b2382cc5f47d6ffefb6bb154c2f1bb797221a1f476c4d7d9b"
TRACE_SHA="cfc3ddf0949f2fdb9964bdf874b0209212fa9d545009a0e00668feb930f41994"
TARGETS={(3,4,1,0):"control3",(3,2,1,1):"gate3",(3,4,0,0):"plain3"}
FIELDS=v7.GEOMETRY+v7.RESOURCES[:3]
PATTERN=re.compile(r"\bmul_mat_vec_ptq1_0_pt<\(int\)(\d+),\s*\(int\)(\d+),\s*\(bool\)([01]),\s*\(bool\)([01])>")
V13_SHAPE={"gridX":640,"gridY":1,"gridZ":1,"blockX":128,"blockY":1,"blockZ":1,
           "registersPerThread":168,"staticSharedMemory":0,"dynamicSharedMemory":4704}
PAIRS=((2,3),(5,4))


def plan():
    return dict(schema=19,kind="gate34-offline-geometry-v19",source_session=SOURCE,
                sqlite_sha256=SQLITE_SHA,trace_sha256=TRACE_SHA,
                targets=[dict(template=list(k),label=v) for k,v in TARGETS.items()],
                comparison_v13=dict(session=v14.EVIDENCE,control3_reference_launch=V13_SHAPE),
                required_fields=list(FIELDS),gpu_workload=False,deploy=False,production_changes=False,
                scope="Differential launch geometry census from existing V18 nodes; no hardware counters or exact phase markers.")


def reconstruct(db,events,summary):
    groups=v18.kernel_groups(db)
    reproduced=v18.summarize(groups,events)
    for key,value in reproduced.items():
        if key=="scope":
            continue
        if value!=summary.get(key):
            raise ValueError("V18 replay differs: "+key)
    seq,_,_=v18.align(groups,events)
    return seq


def census(db,seq):
    """Full geometry signatures, grouped in exactly the verified V18 windows."""
    data=[defaultdict(lambda:[0,0]) for _ in seq]
    with closing(sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True)) as con:
        con.execute("PRAGMA query_only=ON");con.execute("PRAGMA trusted_schema=OFF")
        if not {"start","end","demangledName",*FIELDS}<=v7.columns(con,v7.TABLE):
            raise ValueError("Trace lacks required launch/resource metadata")
        sql=(f'SELECT k.start,k.end,s.value,{",".join(f"k.{f}" for f in FIELDS)} '
             f'FROM "{v7.TABLE}" k LEFT JOIN StringIds s ON k.demangledName=s.id ORDER BY k.start,k.end')
        index=0
        for start,end,name,*shape in con.execute(sql):
            match=PATTERN.search(name) if isinstance(name,str) else None
            if not match or tuple(map(int,match.groups())) not in TARGETS:
                continue
            if any(type(x) is not int or x<=0 for x in shape[:6]) or any(type(x) is not int or x<0 for x in shape[6:]):
                raise ValueError("Invalid or missing target launch geometry")
            while index<len(seq) and start>=seq[index]["end_ns"]:
                index+=1
            if index>=len(seq) or start<seq[index]["start_ns"]:
                continue # startup only, verified below against complete request totals
            if end>seq[index]["end_ns"]:
                raise ValueError("Kernel overlaps a request boundary")
            key=(tuple(map(int,match.groups())),name,tuple(shape))
            row=data[index][key];row[0]+=1;row[1]+=end-start
    for g,by in zip(seq,data):
        totals=defaultdict(lambda:[0,0])
        for (_,name,_),row in by.items():
            totals[name][0]+=row[0];totals[name][1]+=row[1]
        expected={name:values for name,values in g["kernels"].items()
                  if (m:=PATTERN.search(name)) and tuple(map(int,m.groups())) in TARGETS}
        if dict(totals)!=expected:
            raise ValueError("Geometry census does not reproduce V18 kernel totals")
    if len(set().union(*(set(row) for row in data)))>500:
        raise ValueError("Too many distinct geometry signatures")
    return data


def rank(data):
    keys=set().union(*(set(row) for row in data))
    result=[]
    for key in keys:
        template,name,shape=key
        comparisons=[]
        for a,z in PAIRS:
            short,long=data[a].get(key,(0,0)),data[z].get(key,(0,0))
            comparisons.append(dict(short_calls=short[0],long_calls=long[0],short_ns=short[1],long_ns=long[1],
                                    delta_calls=long[0]-short[0],delta_ns=long[1]-short[1]))
        a,b=comparisons
        launch=dict(zip(FIELDS,shape))
        result.append(dict(label=TARGETS[template],template=list(template),kernel=name,launch=launch,
                           pairs=comparisons,mean_delta_ns_per_token=(a["delta_ns"]+b["delta_ns"])/254,
                           reproducible_count=a["delta_calls"]==b["delta_calls"]>0,
                           positive_both=a["delta_ns"]>0 and b["delta_ns"]>0,
                           matches_v13_control3_geometry=(launch==V13_SHAPE if template==(3,4,1,0) else None)))
    result.sort(key=lambda x:(-x["mean_delta_ns_per_token"],x["label"],tuple(x["launch"].values()),x["kernel"]))
    eligible=[x for x in result if x["label"]=="control3" and x["reproducible_count"] and x["positive_both"]]
    return dict(geometry_groups=result,control3_recommended=eligible[0] if eligible else None,
                recommendation_scope="Select a matching long-workload launch for hardware counters; no performance claim or automatic build.")


def run(root):
    root=root.resolve()
    tuning=root/"LocalData"/"Tuning";source=tuning/SOURCE
    private=root/"LocalData"/"ProfilingPrivate"/SOURCE
    for path in (tuning,source,private):
        v14.v12.require_local(path)
    completed=v7.read_json(source/"Completed.json")
    summary=v7.read_json(source/"PerformanceSummary.json")
    if (completed.get("complete") is not True or completed.get("kind")!="gate34-differential-cuda-trace-v18"
        or summary.get("schema")!=18 or summary.get("kind")!=completed["kind"]
        or summary.get("sqlite_sha256")!=SQLITE_SHA or summary.get("trace_sha256")!=TRACE_SHA
        or summary.get("expected_dll")!=v18.v15.DLL or summary.get("flags")!=v18.v15.flags("draft2")):
        raise ValueError("Source is not the pinned completed V18 experiment")
    db=private/"trace.sqlite";trace=private/"trace.nsys-rep";windows=private/"request-windows.json"
    for path in (db,trace,windows):
        v14.v12.require_local(path)
    if v7.sha(db)!=SQLITE_SHA or v7.sha(trace)!=TRACE_SHA:
        raise ValueError("Original trace or SQLite fingerprint mismatch")
    events=v7.read_json(windows)
    seq=reconstruct(db,events,summary)
    result=rank(census(db,seq))
    if v7.sha(db)!=SQLITE_SHA:
        raise ValueError("SQLite changed during analysis")
    return dict(plan(),**result)


def markdown(result):
    lines=["# V19 — Offline Gate34 launch geometry","",
           "Signed differential kernel times from the exact V18 capture. No new GPU work.","",
           "| Target | Grid X | Block X | Reg/thread | Dynamic shared B | Pair A calls | Pair B calls | Mean ms/extra token |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for x in result["geometry_groups"]:
        g=x["launch"];a,b=x["pairs"]
        lines.append(f"| {x['label']} | {g['gridX']} | {g['blockX']} | {g['registersPerThread']} | {g['dynamicSharedMemory']} | {a['delta_calls']} | {b['delta_calls']} | {x['mean_delta_ns_per_token']/1e6:.5f} |")
    candidate=result["control3_recommended"]
    lines+=["",("Control3 candidate: "+json.dumps(candidate["launch"])+
               "; matches V13 geometry: "+str(candidate["matches_v13_control3_geometry"])) if candidate else
               "No reproducible positive Control3 geometry; no target recommended.",
               "Same geometry is not proof of same tensor, phase or hardware bottleneck. "
               "Durations are instrumented; no native throughput or occupancy claimed."]
    return "\n".join(lines)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only",action="store_true")
    parser.add_argument("--no-publish",action="store_true")
    args=parser.parse_args()
    if args.plan_only:
        print(json.dumps(plan(),indent=2));return
    print("Reading pinned V18 trace; no new GPU workload.",flush=True)
    result=run(ROOT)
    out=v4.session(ROOT/"LocalData"/"Tuning")
    v4.write_json(out/"RunManifest.json",plan())
    v4.write_json(out/"PerformanceSummary.json",result)
    report=markdown(result)
    (out/"PerformanceSummary.md").write_text(report,encoding="utf-8")
    v4.write_json(out/"Completed.json",dict(schema=19,kind=result["kind"],complete=True,profiled=False,deploy=False))
    print(report,flush=True)
    print(f"Completed: {out}",flush=True)
    v5.publish(out,args.no_publish)


if __name__=="__main__":
    main()
