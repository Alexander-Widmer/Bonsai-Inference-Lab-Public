"""V14: gate-specific PTQ1_0 row tiling on the pinned SM86 reference."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v12 = load('v12', 'Experiment-CudaV12.py')
b, build, v4, v9, ROOT = v12.b, v12.build, v12.v4, v12.v9, v12.ROOT
HEADER = v12.HEADER
DISPATCH = 'ggml/src/ggml-cuda/mmvq.cu'
VARIANTS = ('gate34', 'gate4')
EVIDENCE = '2026-12-18_11-55-39'
EVIDENCE_COMMIT = 'bd5e3a010a509fbfb19cc672ce6703dabfcbcd36'
EVIDENCE_FILES = {
    'Completed.json': 'a9196a8c27a0c93f0f050a34002e6522601aea98a6f7c4e2e3782d5e8df7577f',
    'PerformanceSummary.json': '13fe2b6aa2f1bf3479efd45dbea3f5d4d9f7eaffb3d29e6d0421f08bf337c708',
    'RunManifest.json': '4a8f8ec76018950b6a74d230e5b896ece810d88c4a618835c4d6c8ff05a8664b',
}
DRIVER = '621.24'
# Filled using the pristine upstream Git blobs, not a mutable local checkout.
PATCHED = {
    'gate34': {HEADER: '838bd32092839b17416d712a5bc761eb8ea7469a', DISPATCH: '06b933b257bcab7b9854f6a88d877e32838220d1'},
    'gate4': {HEADER: '033ba7e3ebc64f7f4df0f1f32392be28bd08c837', DISPATCH: '06b933b257bcab7b9854f6a88d877e32838220d1'},
}


def select_rows(variant, columns, rows, gate):
    if variant not in VARIANTS:
        raise ValueError('Unknown hybrid variant')
    return 2 if gate and (columns == 4 or (variant == 'gate34' and columns == 3)) else rows


def edits(variant, filename):
    if variant not in VARIANTS:
        raise ValueError('Unknown hybrid variant')
    if filename == DISPATCH:
        return [(b'ptq1_0_pt_rows_per_item_for_cc(ncols_dst, ggml_cuda_info().devices[device].cc);',
                 b'ptq1_0_pt_rows_per_item_for_cc(ncols_dst, ggml_cuda_info().devices[device].cc, true);')]
    if filename != HEADER:
        raise ValueError('Unexpected patch path')
    columns = b'(ncols_dst == 3 || ncols_dst == 4)' if variant == 'gate34' else b'ncols_dst == 4'
    signature = b'static __host__ int ptq1_0_pt_rows_per_item_for_cc(const int ncols_dst, const int cc) {'
    return [
        (signature, b'// V14 experiment: keep the original non-gate tile; specialize selected gate columns.\n'
         b'static constexpr __host__ int ptq1_0_pt_gate_rows(const int ncols_dst, const int rows, const bool has_gate) {\n'
         b'    return has_gate && (' + columns + b') ? 2 : rows;\n}\n\n'
         b'static __host__ int ptq1_0_pt_rows_per_item_for_cc(const int ncols_dst, const int cc, const bool has_gate) {'),
        (b'    return ptq1_0_pt_rows_per_item(ncols_dst);\n}',
         b'    return ptq1_0_pt_gate_rows(ncols_dst, ptq1_0_pt_rows_per_item(ncols_dst), has_gate);\n}'),
        (b'    const int rows_per_cta = ptq1_0_pt_rows_per_cta(bpr, ncols, nrows_x, ROWS);',
         b'    const int selected_rows = ptq1_0_pt_gate_rows(ncols, ROWS, has_gate);\n'
         b'    const int rows_per_cta = ptq1_0_pt_rows_per_cta(bpr, ncols, nrows_x, selected_rows);'),
        (b'ptq1_0_pt_smem_bytes(bpr, ncols, nrows_x, ROWS, has_gate);',
         b'ptq1_0_pt_smem_bytes(bpr, ncols, nrows_x, selected_rows, has_gate);'),
        (b'mul_mat_vec_ptq1_0_pt<ncols, ROWS, FUS, GATE>',
         b'mul_mat_vec_ptq1_0_pt<ncols, ptq1_0_pt_gate_rows(ncols, ROWS, GATE), FUS, GATE>'),
        (b'ptq1_0_pt_rows_per_item_for_cc(ncols_dst, cc);',
         b'ptq1_0_pt_rows_per_item_for_cc(ncols_dst, cc, fusion.gate != nullptr);'),
    ]


def replace_exact(variant, filename, data):
    for old, new in edits(variant, filename):
        if data.count(old) != 1:
            raise ValueError('Unexpected or repeated pinned patch anchor: ' + filename)
        data = data.replace(old, new, 1)
    return data


def patch_file(variant, filename, data):
    if filename not in (HEADER, DISPATCH) or build.git_blob(data) != build.SOURCE_BLOBS[filename]:
        raise ValueError('Source does not match pinned upstream blob: ' + filename)
    data = replace_exact(variant, filename, data)
    if build.git_blob(data) != PATCHED[variant][filename]:
        raise ValueError('Patched blob mismatch: ' + filename)
    return data


def verify_patch(variant, src, git, env):
    args = [git, '-C', src]
    if build.capture(args+['rev-parse','HEAD'],env) != build.REVISION:
        raise ValueError('Unexpected source revision')
    status = build.capture(args+['status','--porcelain','--untracked-files=all'],env)
    if sorted(x.strip() for x in status.splitlines()) != sorted(['M '+HEADER,'M '+DISPATCH]):
        raise ValueError('Only the two pinned files may be modified')
    for filename, digest in build.SOURCE_BLOBS.items():
        if build.git_blob((src/filename).read_bytes()) != PATCHED[variant].get(filename,digest):
            raise ValueError('Patched checkout mismatch: ' + filename)
    # Reject changes staged in the index and unexpected file-mode differences.
    if build.capture(args+['diff','--cached','--name-only'],env):
        raise ValueError('Unexpected staged source edit')
    if build.capture(args+['diff','--summary','HEAD'],env):
        raise ValueError('Unexpected source file-mode change')


def expected_keys(variant):
    return {(n,select_rows(variant,n,4,g),f,g) for n in (3,4) for f,g in ((0,0),(1,0),(1,1))}


def static_resources(variant, raw):
    keys = expected_keys(variant)
    other = set()
    for line in raw.splitlines():
        heading = v9.RESOURCE_HEADER.match(line) or v9.SASS_HEADER.match(line)
        if heading:
            key = v9.key_from_symbol(heading.group(1))
            if key and key[0] in (3,4) and key not in keys:
                other.add(key)
    if other:
        raise ValueError('Unexpected 3/4-column row specialization: ' + repr(sorted(other)))
    found = v9.parse_resources(raw.splitlines(),keys=keys)
    if any(len(candidates)!=1 for candidates in found.values()):
        raise ValueError('Ambiguous resource records')
    return [{'template':list(k),'variant':v9.label(k),'candidates':found[k]} for k in sorted(found)]


def delta(reference,candidate):
    result = v12.resource_delta(reference,candidate)
    for r in result:
        r['candidate'] = r.pop('rows2')
    return result


def patch_manifest(variant):
    return dict(variant=variant,gate_columns=[3,4] if variant=='gate34' else [4],
                original_blobs={p:build.SOURCE_BLOBS[p] for p in (HEADER,DISPATCH)},
                patched_blobs=PATCHED[variant], expected_templates=[list(k) for k in sorted(expected_keys(variant))])


def plan(variant='gate34', jobs=2, runs=4, build_only=False, candidate_session=None):
    if variant not in VARIANTS:
        raise ValueError('Unknown hybrid variant')
    p=v12.plan(jobs,runs,2,build_only,candidate_session)
    meta=dict(schema=14,variant=variant,patch=patch_manifest(variant),evidence_session=EVIDENCE,
              evidence_commit=EVIDENCE_COMMIT,expected_driver=DRIVER)
    p.update(meta,kind='cuda-hybrid-experiment-v14')
    if p['comparison']:
        c=p['comparison']
        c.update(meta,kind='cuda-hybrid-comparison-v14',candidate_runtime=variant)
        for e in c['schedule']:
            if e['runtime']=='rows2': e['runtime']=variant
    return p


def verify_evidence(root):
    directory=root/'LocalData'/'Tuning'/EVIDENCE
    v12.require_local(directory)
    for filename,digest in EVIDENCE_FILES.items():
        v12.pinned_file(directory/filename,digest)
    summary=v12.read_json(directory/'PerformanceSummary.json')
    complete=v12.read_json(directory/'Completed.json')
    manifest=v12.read_json(directory/'RunManifest.json')
    if (summary.get('kind')!='cuda-rows2-counters-v13' or complete.get('captures')!=24 or
        complete.get('complete') is not True or manifest.get('gpu',{}).get('driver')!=DRIVER or
        manifest.get('gpu',{}).get('power_limit_w')!=100 or len(summary['data'])!=24 or
        len(summary['pairs'])!=12 or not all(p['compatible_geometry'] for p in summary['pairs'])):
        raise ValueError('V13 complete counter evidence required')


def build_metadata(variant):
    return dict(schema=14,kind='cuda-hybrid-build-v14',variant=variant,patch=patch_manifest(variant),
                evidence_session=EVIDENCE,evidence_commit=EVIDENCE_COMMIT)


def render_build(summary):
    lines=['# V14 — '+summary['variant']+' isolated build','',
           'No GPU execution or deployment. Gate-specific row tile, same compiler commands and V11 runtime.',
           '', '| Columns | Fusion | Gate | Registers before / after | Stack bytes before / after |',
           '|---:|---|---|---:|---:|']
    for r in summary['resource_delta']:
        a,c=r['reference'],r['candidate']
        lines.append(f"| {r['columns']} | {r['fusion']} | {r['gate']} | {a['REG']} / {c['REG']} | {a['STACK']} / {c['STACK']} |")
    lines+=['','The exact six template variants were audited. Static counters are not dynamic dispatch or throughput proof.','']
    return '\n'.join(lines)


def build_variant(a,settings,reference):
    variant=a.variant
    config=dict(manifest=build_metadata(variant),patch_files=[HEADER,DISPATCH],
                patch_file=lambda filename,data:patch_file(variant,filename,data),
                verify_patch=lambda src,git,env:verify_patch(variant,src,git,env),
                static_resources=lambda raw:static_resources(variant,raw),
                render_build=render_build,resource_delta=delta)
    return v12.build_candidate(a,settings,reference,variant=config)


def validate_candidate(root,session,variant):
    if not v9.V7.SESSION.fullmatch(session):
        raise ValueError('Invalid candidate session')
    out=root/'LocalData'/'Tuning'/session
    directory=root/'LocalData'/'BuildPrivate'/session/'runtime'
    v12.require_local(out); v12.require_local(directory)
    summary=v12.read_json(out/'PerformanceSummary.json')
    completed=v12.read_json(out/'Completed.json')
    expected=dict(build_metadata(variant),revision=build.REVISION,reference_session=v12.REFERENCE_SESSION,
                  options=build.OPTIONS,build_status='PASS',compiler_versions=v12.REFERENCE_COMPILERS,
                  cuda_compile_commands=v12.REFERENCE_CUDA_COMMAND_COUNT,compile_commands_match=True,
                  production_changes=False,deploy=False)
    if any(summary.get(k)!=value for k,value in expected.items()) or completed!={'schema':14,'complete':True,
                'kind':'cuda-hybrid-build-v14','executed_binaries':False}:
        raise ValueError('Expected matching completed V14 build')
    inventory=b.inventory(directory)
    v12.verify_dll_only(inventory)
    if summary.get('runtime_artifacts')!=inventory or summary.get('reference_runtime')!=v12.REFERENCE_RUNTIME:
        raise ValueError('Candidate runtime artifact hashes differ')
    # Re-read audited resource log and validate exact template list on resume.
    resources=static_resources(variant,(directory.parent/'resources.txt').read_text(encoding='utf-8'))
    if summary.get('variants')!=resources:
        raise ValueError('Static resource evidence changed')
    ref=v12.verify_reference(root)
    ref_resources=v12.static_resources((ref.parent.parent/'resources.txt').read_text(encoding='utf-8'),4)
    import hashlib
    digest=hashlib.sha256(json.dumps(ref_resources,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if digest!=v12.REFERENCE_RESOURCES_SHA or summary.get('resource_delta')!=delta(ref_resources,resources):
        raise ValueError('Reference/candidate resource comparison changed')
    return directory,summary


def main(a):
    settings=plan(a.variant,a.jobs,a.runs,a.build_only,a.candidate_session)
    if a.plan_only:
        print(json.dumps(settings,indent=2)); return
    if os.name!='nt':
        raise RuntimeError('Windows reference workstation required')
    for p in (ROOT/'LocalData',ROOT/'LocalData'/'Tuning',ROOT/'LocalData'/'BuildPrivate',ROOT/'LocalData'/'RuntimePrivate'):
        v12.require_local(p)
    v4.require_free_port(); verify_evidence(ROOT)
    if not a.build_only:
        if v4.gpu_guard()['driver']!=DRIVER:
            raise RuntimeError('GPU driver differs from V13')
        b.temperature()
    reference=v12.verify_reference(ROOT)
    session=a.candidate_session or build_variant(a,settings,reference)
    candidate,summary=validate_candidate(ROOT,session,a.variant)
    if a.build_only:
        print(f"Build-only finished; resume with -Variant {a.variant} -CandidateSession '{session}'",flush=True)
        return
    settings['comparison']['candidate_session']=session
    v12.run_comparison(a,settings['comparison'],reference,candidate,summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--install-root',default=str(v4.DEFAULT_ROOT)); p.add_argument('--variant',choices=VARIANTS,default='gate34')
    p.add_argument('--jobs',type=int,default=2); p.add_argument('--runs',type=int,default=4)
    p.add_argument('--build-only',action='store_true'); p.add_argument('--candidate-session')
    p.add_argument('--plan-only',action='store_true'); p.add_argument('--no-publish',action='store_true')
    main(p.parse_args())
