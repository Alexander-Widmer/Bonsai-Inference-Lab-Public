"""V13: isolated paired hardware counters for the two validated V12 binaries."""
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import time
from types import SimpleNamespace

import importlib.util


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v10 = load('v10', 'Profile-CudaV10.py')
v12 = load('v12', 'Experiment-CudaV12.py')
b, v4, v5, v6, v9 = v12.b, v10.v4, v10.v5, v10.v6, v10.v9
ROOT = v12.ROOT
CANDIDATE = '2026-12-17_23-58-52'
COMPARISON = '2026-12-18_00-22-09'
DLL = {'bytes': 43974144, 'sha256': 'ddd1856fbee9beac709535dac635c7fef4d556f5afb36bc30f43d5d77c3aa751'}
DRIVER = '621.24'
RUNTIMES = ('reference', 'rows2')


def symbol(target, runtime):
    if runtime not in RUNTIMES:
        raise ValueError('Unknown runtime')
    n, _, fusion, gate = v10.TARGETS[target]
    rows = 4 if runtime == 'reference' else 2
    return f'_Z21mul_mat_vec_ptq1_0_ptILi{n}ELi{rows}ELb{fusion}ELb{gate}' + v10.ABI


def plan(targets='all', runs=3, skip=0):
    targets = list(v10.TARGETS) if targets == 'all' else targets.split(',')
    if not targets or len(set(targets)) != len(targets) or not set(targets) <= v10.TARGETS.keys():
        raise ValueError('Invalid or repeated target')
    if not 1 <= runs <= 3 or not 0 <= skip <= 32:
        raise ValueError('Runs 1..3, skip 0..32')
    rng = random.Random(42)
    schedule = []
    for run in range(1, runs+1):
        order = targets.copy()
        rng.shuffle(order)
        for i, target in enumerate(order):
            runtimes = RUNTIMES if (run+i)%2 else RUNTIMES[::-1]
            for runtime in runtimes:
                schedule.append(dict(target=target, run=run, runtime=runtime,
                    binary_symbol_sha256=v9.symbol_hash(symbol(target, runtime))))
    return dict(schema=13, kind='cuda-rows2-counters-v13', schedule=schedule,
        candidate_session=CANDIDATE, comparison_session=COMPARISON, candidate_dll=DLL,
        reference_session=v12.REFERENCE_SESSION, source=v9.SOURCE, flags={**v4.COMMON, **v4.BASE,
        '--spec-draft-n-max':'2', '--spec-draft-p-min':'0.25'}, workload='short', tokens=256,
        seed=42, temperature=0, prompt_sha256=v4.plan()['prompt_sha256']['short'],
        launch_skip=skip, launch_count=1, max_attempt_seconds=v10.DEADLINE, power_limit_w=100,
        clock_control='none', cache_control='none', graph_profiling='node', replay_mode='kernel',
        production_changes=False, deploy=False, expected_shapes={t:{'shapes':None} for t in targets})


def rows_per_cta(bpr, columns, tile):
    # Mirrors the pinned upstream launcher; ROWS denotes rows per item, NOT per CTA.
    rmax = max(tile, min(16, 4096 // (columns * (bpr+1))))
    rmax -= rmax % tile
    best, best_util = tile, 0.0
    for r in range(tile, rmax+1, tile):
        items = (r//tile)*bpr
        util = items / (((items+127)//128)*128)
        if util > best_util+1e-9:
            best, best_util = r, util
        if util > .999:
            break
    return best


def possible_shapes(launch, target, runtime):
    n, _, _, gate = v10.TARGETS[target]
    tile = 4 if runtime == 'reference' else 2
    if tuple(launch[k] for k in ('blockX','blockY','blockZ','gridY','gridZ')) != (128,1,1,1,1):
        return []
    # Dynamic shared bytes = ncols * rows_per_cta * (blocks_per_row+1) * 4 * (1+gate).
    # Infer a set of feasible shapes, not the actual argument values or tensor identity.
    size = launch['dynamicSharedMemory']
    result = []
    for r in range(tile,17,tile):
        divisor = n*r*4*(1+gate)
        if size % divisor:
            continue
        bpr = size//divisor-1
        if bpr <= 0 or rows_per_cta(bpr,n,tile) != r:
            continue
        grid = launch['gridX']
        result.append(dict(blocks_per_row=bpr, rows_per_cta=r,
                           min_rows=(grid-1)*r+1, max_rows=grid*r))
    return result


def compare(first, second):
    if first['target'] != second['target'] or first['run'] != second['run'] or (first['runtime'],second['runtime']) != RUNTIMES:
        raise ValueError('Invalid pair')
    shapes = []
    for a in first['possible_shapes']:
        for c in second['possible_shapes']:
            lo, hi = max(a['min_rows'],c['min_rows']), min(a['max_rows'],c['max_rows'])
            if a['blocks_per_row'] == c['blocks_per_row'] and lo <= hi:
                shapes.append(dict(blocks_per_row=a['blocks_per_row'], min_rows=lo, max_rows=hi))
    # Even an exact inferred shape is not proof of the same actual tensor/phase.
    observations = {}
    for key in v10.REQUIRED:
        a, c = first['metrics'][key], second['metrics'][key]
        observations[key] = dict(reference=a, rows2=c,
            descriptive_percent=(100*(c['value']/a['value']-1) if shapes and a['unit'] and a['unit']==c['unit'] and a['value']>0 else None))
    return dict(target=first['target'], run=first['run'], compatible_geometry=bool(shapes),
                common_possible_shapes=shapes, proven_same_tensor=False, observations=observations)


def evidence(settings):
    reference = v12.verify_reference(ROOT)
    candidate, build_summary = v12.validate_candidate(ROOT,CANDIDATE)
    if build_summary['runtime_artifacts'][v12.DLL] != DLL:
        raise ValueError('V12 candidate DLL differs from validated artifact')
    loc = ROOT/'LocalData'/'Tuning'/COMPARISON
    summary = v12.read_json(loc/'PerformanceSummary.json')
    completed = v12.read_json(loc/'Completed.json')
    expected = dict(schema=12,kind='cuda-rows2-comparison-v12',candidate_session=CANDIDATE,
        candidate_build_sha256=DLL['sha256'],equivalence_pass=True,production_changes=False,deploy=False,
        model_artifacts=v12.REFERENCE_MODELS,flags=settings['flags'])
    if any(summary.get(k)!=v for k,v in expected.items()) or completed.get('complete') is not True or completed.get('equivalence_pass') is not True:
        raise ValueError('Expected successful V12 A/B comparison and exact flags')
    if summary.get('runtime_artifacts') != {'reference': v12.REFERENCE_RUNTIME, 'rows2': build_summary['runtime_artifacts']}:
        raise ValueError('V12 comparison used other binaries')
    if summary.get('gpu',{}).get('driver') != DRIVER:
        raise ValueError('V12 driver differs from pinned baseline')
    settings['comparison_sha256'] = v4.sha(loc/'PerformanceSummary.json')
    ref_raw = reference.parent.parent/'resources.txt'
    reference_variants = v12.static_resources(ref_raw.read_text(encoding='utf-8'),4)
    if hashlib.sha256(json.dumps(reference_variants,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=v12.REFERENCE_RESOURCES_SHA:
        raise ValueError('Reference static resource digest mismatch')
    variants = {'reference':reference_variants, 'rows2':build_summary['variants']}
    settings['static_resources'] = {}
    for runtime in RUNTIMES:
        for target in settings['expected_shapes']:
            n, _, fusion, gate = v10.TARGETS[target]
            key = [n,4 if runtime=='reference' else 2,fusion,gate]
            match = [r for r in variants[runtime] if r['template']==key]
            if len(match)!=1 or len(match[0]['candidates'])!=1:
                raise ValueError('Ambiguous static variant')
            row = match[0]['candidates'][0]
            if row['symbol'] != symbol(target,runtime):
                raise ValueError('Static symbol hash mismatch')
            settings['static_resources'][runtime+'-'+target] = row['resources']
    return dict(reference=reference,rows2=candidate)


def module_audit(log, pwsh, directory, toolkit, output, cache):
    data = log.read_text(encoding='utf-8',errors='replace')
    pids = re.findall(r'==PROF== Connected to process (\d+) \([^\r\n]*llama-server\.exe\)',data,re.I)
    if len(pids)!=1:
        raise RuntimeError('Cannot identify exactly one owned NCU server; see log')
    modules = b.loaded_modules(SimpleNamespace(pid=int(pids[0])),pwsh,directory,toolkit,output,cache)
    v12.validate_dependencies(modules)
    if 'llama-server.exe' not in modules['verified_modules']:
        raise RuntimeError('Owned server executable missing from module audit')
    return modules


def render(rows,pairs):
    lines=['# V13 — V12 row-tile counter comparison','',
           'One matching native-text launch per fresh server; replay timings are not throughput. ',
           'Geometry is inferred from the pinned launcher and dynamic shared memory, not actual arguments. ',
           'Compatible geometry does not prove identical tensor or phase. No vision-specific causality or deployment.','',
           '| Target | Repeat | Runtime | Grid X | Dynamic shared B | Local reads | Local writes | Kernel duration |','|---|---:|---|---:|---:|---:|---:|---:|']
    for r in rows:
        m=r['metrics']; g=r['launch']
        lines.append(f"| {r['target']} | {r['run']} | {r['runtime']} | {g['gridX']} | {g['dynamicSharedMemory']} | {m[v10.LOCAL_LOAD]['value']} | {m[v10.LOCAL_STORE]['value']} | {m[v10.REQUIRED[2]]['value']} {m[v10.REQUIRED[2]]['unit']} |")
    lines += ['',f"Geometry-compatible pairs: {sum(p['compatible_geometry'] for p in pairs)}/{len(pairs)}.",
              'Read the JSON for possible work bounds, raw counters and conditional descriptive deltas.','']
    return '\n'.join(lines)


def main(a):
    settings=plan(a.targets,a.runs,a.skip)
    if a.plan_only:
        print(json.dumps(settings,indent=2)); return
    if os.name!='nt' or not ctypes.windll.shell32.IsUserAnAdmin():
        raise RuntimeError('Administrative Windows PowerShell required')
    dirs=evidence(settings)
    gpu=v4.gpu_guard()
    if gpu['driver']!=DRIVER:
        raise RuntimeError('Driver differs from V12')
    toolkit,nvcc=b.cuda_toolkit()
    tool,pwsh=shutil.which('ncu'),shutil.which('pwsh')
    if not tool or not pwsh:
        raise RuntimeError('NCU and PowerShell 7 required')
    tool=str(Path(tool).resolve())
    root=Path(a.install_root).resolve()
    models=[root/'Models'/n for n in v12.REFERENCE_MODELS]
    if {p.name:v12.build.fingerprint(p) for p in models}!=v12.REFERENCE_MODELS:
        raise ValueError('Model artifacts differ from V12')
    v9.check_dll(root/'Runtime'/v12.DLL)
    before={n:b.inventory(p) for n,p in dirs.items()}
    envs={n:b.runtime_env(p,toolkit,os.environ)[0] for n,p in dirs.items()}
    out=v4.session(ROOT/'LocalData'/'Tuning')
    private=ROOT/'LocalData'/'ProfilingPrivate'/out.name
    private.mkdir(parents=True,exist_ok=False)
    print(f'Session: {out}\nPrivate reports: {private}',flush=True)
    tool_help=v4.call([tool,'--help'])
    query=['--config-file','off','--devices','0','--query-metrics-mode','all']
    v10.guard_tools(tool_help,query)
    v6.run_logged([tool,*query],private/'available-metrics.txt',envs['reference'],90)
    metrics=v10.metric_plan(v10.decode_raw((private/'available-metrics.txt').read_bytes())[0])
    v10.guard_tools(tool_help,[*v10.profiler_args(settings,'gate3',metrics,'report'),*v10.IMPORT_ARGS])
    for n,p in dirs.items():
        helptext=subprocess.check_output([str(p/'llama-server.exe'),'--help'],cwd=p,env=envs[n],stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,timeout=60).decode('utf-8',errors='replace')
        v10.guard_tools(helptext,[*v6.SERVER_FLAGS,*settings['flags']])
    settings.update(gpu=gpu,nvcc_version=nvcc,tool_version=v4.call([tool,'--version']).strip(),metrics_collected=metrics,
                    runtime_artifacts=before,model_artifacts=v12.REFERENCE_MODELS)
    v4.write_json(out/'RunManifest.json',settings)
    rows=[]; dependency_cache={}
    for item in settings['schedule']:
        n,t=item['runtime'],item['target']; tag=f"{n}-{t}-r{item['run']}"
        print(f'[{len(rows)+1}/{len(settings["schedule"])}] {tag}',flush=True)
        v4.require_free_port(); v4.gpu_guard(); b.temperature()
        trace=private/tag; log=trace.with_suffix('.log'); sym=symbol(t,n)
        args=[tool,*v10.profiler_args(settings,t,metrics,trace,sym),*v6.server_args(dirs[n]/'llama-server.exe',models[0],settings)]
        audited={}
        def ready():
            audited.update(module_audit(log,pwsh,dirs[n],toolkit,private/(tag+'-modules.json'),dependency_cache))
        with v4.Sampler() as sampler:
            start=time.monotonic()
            status=v10.bounded_capture(args,log,envs[n],settings,on_ready=ready,cwd=dirs[n])
        v10.gpu_samples(out/(tag+'-gpu.csv'),sampler,start)
        if any(not math.isfinite(v6.number(c[7])) or v6.number(c[7])>=80 for _,c in sampler.rows):
            raise RuntimeError('Temperature sample invalid or >=80 C')
        v4.gpu_guard(); b.temperature()
        row=v10.import_capture(tool,envs[n],settings,item,trace,trace.with_suffix('.csv'),status,recovered=True,expected_symbol=sym)
        row.update(runtime=n,possible_shapes=possible_shapes(row['launch'],t,n),module_check=audited)
        static=settings['static_resources'][n+'-'+t]
        if row['launch']['registersPerThread']!=static['REG'] or row['launch']['staticSharedMemory']!=static['SHARED']:
            raise ValueError('Launch resources differ from selected binary')
        rows.append(row); v4.write_json(out/'PartialCounters.json',rows)
    if before!={n:b.inventory(p) for n,p in dirs.items()} or any(v12.build.fingerprint(Path(p))!=h for p,h in dependency_cache.items()):
        raise RuntimeError('Runtime/dependency changed')
    if {p.name:v12.build.fingerprint(p) for p in models}!=v12.REFERENCE_MODELS:
        raise RuntimeError('Models changed')
    v9.check_dll(root/'Runtime'/v12.DLL)
    pairs=[]
    for r in rows:
        if r['runtime']=='reference':
            c=next(x for x in rows if x['runtime']=='rows2' and x['target']==r['target'] and x['run']==r['run'])
            pairs.append(compare(r,c))
    v4.write_json(out/'PerformanceSummary.json',dict(kind=settings['kind'],data=rows,pairs=pairs))
    (out/'PerformanceSummary.md').write_text(render(rows,pairs),encoding='utf-8')
    v4.write_json(out/'Completed.json',dict(schema=13,complete=True,profiled=True,tool='compute',captures=len(rows),deploy=False))
    (out/'PartialCounters.json').unlink()
    print(render(rows,pairs),flush=True); print(f'Completed: {out}',flush=True)
    v5.publish(out,a.no_publish)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--install-root',default=str(v4.DEFAULT_ROOT))
    p.add_argument('--targets',default='all'); p.add_argument('--runs',type=int,default=3)
    p.add_argument('--skip',type=int,default=0); p.add_argument('--plan-only',action='store_true')
    p.add_argument('--no-publish',action='store_true')
    main(p.parse_args())
