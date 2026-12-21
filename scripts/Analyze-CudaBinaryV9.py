"""Read-only PTQ1_0 SM_86 binary audit. Never loads or runs the audited DLL."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess

SPEC = importlib.util.spec_from_file_location("v7", Path(__file__).with_name("Compare-CudaTracesV7.py"))
V7 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(V7)
ROOT = V7.ROOT
ARCH = "sm_86"
NAME = "mul_mat_vec_ptq1_0_pt"
EXPECTED_DLL = {"bytes": 226528768, "sha256": "bc6b31d699e502f404803c1e8efa5e94745985bbe0524fc5d5ff8cc95c9d2828"}
REVISION = "ba8becbe83fc7026ead9775f9f9696b576f64417"
SOURCE = {"repository": "https://github.com/PrismML-Eng/llama.cpp",
          "commit": REVISION, "path": "ggml/src/ggml-cuda/mmvq-ptq1_0.cuh",
          "blob_sha": "577ac774bef1fba836c064c764314bcc477d0d72",
          "template_parameters": ["ncols", "ROWS", "has_fusion", "has_gate"],
          "verification": "reported runtime commit resolved in PrismML fork; not a reproducible-build proof"}
KEYS = {(n, 4, f, g) for n in (3, 4) for f, g in ((0, 0), (1, 0), (1, 1))}
ARCH_LINE = re.compile(r"^\s*(?:arch\s*=\s*|code for\s+)(sm_\d+[a-z]?)\s*$")
FATBIN = re.compile(r"^\s*Fatbin\s+\w+\s+code\s*:", re.I)
# CUDA device symbols use Itanium encoding (including static function _ZL prefix).
# This matches the exact four template arguments, not the complete C++ parameter ABI.
MANGLED = re.compile(r"^_ZL?" + str(len(NAME)) + NAME + r"ILi(\d+)ELi(\d+)ELb([01])ELb([01])EE.+$")
DEMANGLED = re.compile(NAME + r"<\(int\)(\d+),\s*\(int\)(\d+),\s*\(bool\)([01]),\s*\(bool\)([01])>")
RESOURCE_HEADER = re.compile(r"^\s*Function\s+(.+?)\s*:\s*$")
SASS_HEADER = re.compile(r"^\s*Function\s*:\s*(\S+)\s*$")
RESOURCE_PAIR = re.compile(r"\b([A-Z][A-Z0-9]*(?:\[\d+\])?)\s*:\s*(\d+)\b")
ADDRESS = re.compile(r"^\s*/\*([0-9a-fA-F]{4,})\*/\s*(.*)$")
INSTRUCTION = re.compile(r"^(?:(@!?[A-Z][A-Z0-9]*)\s+)?([A-Z][A-Z0-9]*(?:\.[A-Z0-9_]+)*)\b")


def label(key):
    return f"ptq{key[0]}-{key[1]}-{str(bool(key[2])).lower()}-{str(bool(key[3])).lower()}"


def key_from_symbol(symbol):
    match = MANGLED.fullmatch(symbol)
    return tuple(map(int, match.groups())) if match else None


def provenance(root, session):
    if not V7.SESSION.fullmatch(session):
        raise ValueError("Invalid V8 session timestamp")
    tuning = root / "LocalData" / "Tuning"
    base = tuning / session
    m8 = V7.read_json(base / "RunManifest.json")
    c8 = V7.read_json(base / "Completed.json")
    s8 = V7.read_json(base / "PerformanceSummary.json")
    if (m8.get("schema") != 8 or c8.get("complete") is not True or c8.get("profiled") is not False
            or c8.get("tool") != "offline-sqlite" or s8.get("kind") != "cuda-offline-v8"):
        raise ValueError("Expected completed V8 offline session")
    if not V7.SESSION.fullmatch(m8["v7_session"]):
        raise ValueError("Invalid V7 source session")
    v7dir = tuning / m8["v7_session"]
    m7 = V7.read_json(v7dir / "RunManifest.json")
    c7 = V7.read_json(v7dir / "Completed.json")
    s7 = V7.read_json(v7dir / "PerformanceSummary.json")
    if (m7.get("schema") != 7 or c7.get("complete") is not True or c7.get("profiled") is not False
            or c7.get("tool") != "offline-sqlite" or s7.get("kind") != "cuda-offline-v7"
            or V7.sha(v7dir / "PerformanceSummary.json") != m8["v7_summary_sha256"]):
        raise ValueError("V7 evidence does not match completed V8")
    fast, slow = m7["fast_session"], m7["slow_session"]
    if (fast == slow or (fast, slow) != (m8["fast_session"], m8["slow_session"])
            or m7["sources"] != m8["sources"] or [s["session"] for s in m7["sources"]] != [fast,slow]):
        raise ValueError("V7/V8 trace provenance mismatch")
    mf,_ = V7.read_source(root, fast)
    ms,_ = V7.read_source(root, slow)
    V7.validate_pair(mf, ms)
    if (mf["artifacts"] != m7["artifact_hashes"] or mf["flags"] != m7["source_flags"]
            or mf["prompt_sha256"] != m7["prompt_sha256"]
            or m7["completion_evidence"] != {"fast": mf["completion_evidence"], "slow": ms["completion_evidence"]}):
        raise ValueError("V6/V7 evidence mismatch")
    if mf["artifacts"].get("ggml-cuda.dll") != EXPECTED_DLL:
        raise ValueError("This V9 study is pinned to the analyzed runtime DLL")
    build = re.search(r"\bcommit\s+([0-9a-f]{7,40})\b", mf["runtime_version"])
    if not build or not REVISION.startswith(build.group(1)):
        raise ValueError("Runtime version does not match the inspected source revision")
    # Match the six 3/4-column variants, retaining all launch shapes from V7.
    variants = {k: [] for k in KEYS}
    for row in s7["data"]["launch_groups"]:
        match = DEMANGLED.search(row["name"])
        if match:
            key = tuple(map(int, match.groups()))
            if key in variants:
                variants[key].append(row)
    for key, rows in variants.items():
        if not rows or len({r["name"] for r in rows}) != 1:
            raise ValueError("Missing/ambiguous V7 variant " + label(key))
        for r in rows:
            a, b = r.get("fast"), r.get("slow")
            if not a or not b or a["timing"]["calls"] != b["timing"]["calls"]:
                raise ValueError("V7 variant counts differ")
    return {"schema": 9, "mode": "offline-sm86-binary-audit", "v8_session": session,
            "v7_session": m8["v7_session"], "source_trace_sessions": [fast, slow],
            "v7_summary_sha256": m8["v7_summary_sha256"], "runtime_version": mf["runtime_version"],
            "expected_dll": EXPECTED_DLL, "source": SOURCE, "architecture": ARCH}, variants


def check_dll(dll):
    if not dll.is_file() or dll.stat().st_size != EXPECTED_DLL["bytes"] or V7.sha(dll) != EXPECTED_DLL["sha256"]:
        raise ValueError("DLL size/SHA-256 differs from V7/V8 baseline. Nothing was changed.")


def add_candidate(rows, candidate):
    """Aggregate identical observed records, preserving distinct alternatives."""
    for row in rows:
        if all(row.get(k) == v for k, v in candidate.items()):
            row["occurrences"] += 1
            return
    rows.append({**candidate, "occurrences": 1})


def parse_resources(lines, keys=None):
    keys = KEYS if keys is None else frozenset(keys)
    arch, active, selected = None, None, {}
    def finish():
        if active is None:
            return
        symbol, key, resources = active
        if not {"REG", "STACK", "SHARED", "LOCAL"} <= resources.keys():
            raise ValueError("Missing static resources for " + label(key))
        add_candidate(selected.setdefault(key, []), {"symbol": symbol, "resources": resources})
    for line in lines:
        if FATBIN.match(line) or ARCH_LINE.match(line):
            finish()
            active = None
            match = ARCH_LINE.match(line)
            arch = match.group(1) if match else None
            continue
        heading = RESOURCE_HEADER.match(line) or SASS_HEADER.match(line)
        if heading:
            finish()
            active = None
            symbol = heading.group(1).strip()
            key = key_from_symbol(symbol)
            if arch == ARCH and key in keys:
                active = (symbol, key, {})
            continue
        if active is not None:
            for field, value in RESOURCE_PAIR.findall(line):
                if field in active[2]:
                    raise ValueError("Duplicate resource field")
                active[2][field] = int(value)
    finish()
    if set(selected) != keys:
        raise ValueError("SM_86 resource scan lacks exact variants: " +
                         ", ".join(label(k) for k in sorted(keys - selected.keys())))
    return selected


def selected_symbols(selected):
    return sorted({row["symbol"] for rows in selected.values() for row in rows})


def parse_sass(lines, selected):
    symbols = {row["symbol"]: key for key, rows in selected.items() for row in rows}
    arch, active, result = None, None, {}
    def finish():
        if active is None:
            return
        symbol, opcodes, slots, predicates, digest, body = active
        key = symbols[symbol]
        if not slots:
            raise ValueError("Empty SM_86 disassembly: " + label(key))
        bases = Counter()
        for code, count in opcodes.items():
            bases[code.split(".")[0]] += count
        add_candidate(result.setdefault(key, []), {
            "symbol": symbol, "static_instruction_slots": sum(opcodes.values()),
            "predicated_slots": predicates[0],
            "opcode_counts": dict(sorted(opcodes.items())),
            "base_opcode_counts": dict(sorted(bases.items())),
            "opcode_sequence_sha256": digest.hexdigest(),
            "disassembly_text_sha256": body.hexdigest()})
    for line in lines:
        if FATBIN.match(line) or ARCH_LINE.match(line):
            finish()
            active = None
            match = ARCH_LINE.match(line)
            arch = match.group(1) if match else None
            continue
        heading = SASS_HEADER.match(line)
        if heading:
            finish()
            active = None
            if arch == ARCH and heading.group(1) in symbols:
                active = (heading.group(1), Counter(), set(), [0], hashlib.sha256(), hashlib.sha256())
            continue
        if active is None:
            continue
        # Keep the hash of the *entire* nonblank function body, including
        # predicates, operands, offsets, inline and continuation encoding
        # words. Opcode histograms alone cannot establish identical SASS.
        normalized = " ".join(line.split())
        if normalized:
            active[5].update((normalized + "\n").encode("utf-8"))
        address = ADDRESS.match(line)
        if not address:
            continue
        offset, code = address.groups()
        instruction = INSTRUCTION.match(code)
        if not instruction or int(offset,16) in active[2] or ";" not in code:
            raise ValueError("Unrecognized/duplicate SASS instruction slot in " + label(symbols[active[0]]))
        predicate, opcode = instruction.groups()
        active[2].add(int(offset,16))
        active[1][opcode] += 1
        active[3][0] += int(predicate is not None)
        active[4].update((str(bool(predicate)) + ":" + opcode + "\n").encode("ascii"))
    finish()
    if set(result) != KEYS:
        raise ValueError("Missing SM_86 SASS variants: " +
                         ", ".join(label(k) for k in sorted(KEYS - result.keys())))
    return result


def run_tool(tool, options, output, private):
    # Fixed cuobjdump options, no shell, no loading the DLL as an executable.
    with output.open("wb") as stdout, output.with_suffix(".stderr.log").open("wb") as stderr:
        subprocess.run([tool, *map(str, options)], cwd=private, stdout=stdout, stderr=stderr,
                       check=True, timeout=900)


def symbol_hash(symbol):
    return hashlib.sha256(symbol.encode("utf-8")).hexdigest()


def public_candidate(row):
    return {**{k: v for k, v in row.items() if k != "symbol"},
            "binary_symbol_sha256": symbol_hash(row["symbol"])}


def combine(variants, selected, sass):
    result = []
    for key in sorted(KEYS):
        rows = variants[key]
        traced_registers = {r["launch"]["registersPerThread"] for r in rows}
        traced_static = {r["launch"]["staticSharedMemory"] for r in rows}
        resource_candidates = []
        for row in selected[key]:
            res = row["resources"]
            compatible = traced_registers == {res["REG"]} and traced_static == {res["SHARED"]}
            resource_candidates.append({**public_candidate(row), "trace_resources_match": compatible})
        if not any(r["trace_resources_match"] for r in resource_candidates):
            raise ValueError("Static register/shared resource mismatch: " + label(key))
        sass_candidates = [public_candidate(row) for row in sass[key]]
        resource_count = sum(r["occurrences"] for r in resource_candidates)
        sass_count = sum(r["occurrences"] for r in sass_candidates)
        # No per-cubin linkage is available from these independently filtered
        # dumps. Only a single matching resource+body record with equal
        # occurrence counts gets unambiguous summary columns. Different
        # bodies/resources/symbols or missing copies stay explicit candidates.
        missing_symbols = sorted({r["binary_symbol_sha256"] for r in resource_candidates}
                                 - {r["binary_symbol_sha256"] for r in sass_candidates})
        consistent = (not missing_symbols and len(resource_candidates) == len(sass_candidates) == 1
                      and resource_candidates[0]["binary_symbol_sha256"] == sass_candidates[0]["binary_symbol_sha256"]
                      and resource_count == sass_count)
        status = ("SINGLE_OBSERVED_RECORD" if consistent and resource_count == 1 else
                  "REPEATED_SAME_OBSERVED_RECORDS" if consistent else "AMBIGUOUS_CANDIDATES")
        common = (sass_candidates[0] if consistent else {})
        calls = sum(r["fast"]["timing"]["calls"] for r in rows)
        fast = sum(r["fast"]["timing"]["total_ns"] for r in rows)
        slow = sum(r["slow"]["timing"]["total_ns"] for r in rows)
        result.append({"variant": label(key), "template": list(key),
                       "role": "hotspot" if key[2:] == (1,1) else "comparison",
                       "trace_calls_each": calls, "fast_sum_ns": fast, "slow_sum_ns": slow,
                       "slow_fast_ratio": slow/fast if fast else None,
                       "trace_dynamic_shared_memory_bytes": sorted({r["launch"]["dynamicSharedMemory"] for r in rows}),
                       "trace_registers_per_thread": sorted(traced_registers),
                       "trace_static_shared_memory_bytes": sorted(traced_static),
                       "resource_records": resource_count, "sass_records": sass_count,
                       "candidate_status": status,
                       "missing_sass_symbol_sha256": missing_symbols,
                       "resource_candidates": resource_candidates, "sass_candidates": sass_candidates,
                       "static_resources": resource_candidates[0]["resources"] if consistent else None,
                       "static_instruction_slots": common.get("static_instruction_slots"),
                       "predicated_slots": common.get("predicated_slots"),
                       "opcode_counts": common.get("opcode_counts"),
                       "base_opcode_counts": common.get("base_opcode_counts"),
                       "opcode_sequence_sha256": common.get("opcode_sequence_sha256"),
                       "disassembly_text_sha256": common.get("disassembly_text_sha256")})
    return result


def markdown(meta, rows):
    lines = ["# V9 — static SM_86 PTQ1_0 binary audit", "",
             f"Source V8: {meta['v8_session']}; matched SM_86 DLL SHA-256: {meta['expected_dll']['sha256']}.",
             "Source revision identified from reported build; no runtime was started.", "",
             "| Variant | Trace REG | Resource records / alternatives | SASS records / alternatives | Static slots | Status | Slow/fast |",
             "|---|---:|---:|---:|---:|---|---:|"]
    for row in rows:
        slots = row["static_instruction_slots"]
        lines.append(f"| {row['variant']} | {row['trace_registers_per_thread']} | "
                     f"{row['resource_records']} / {len(row['resource_candidates'])} | "
                     f"{row['sass_records']} / {len(row['sass_candidates'])} | "
                     f"{slots if slots is not None else 'ambiguous'} | "
                     f"{row['candidate_status']} | {row['slow_fast_ratio']:.3f} |")
    lines += ["", "Matching uses four encoded template arguments and at least one static register/shared "
              "memory resource match per variant. Full parameter ABI was not demangled.",
              "Repeated identical observed resource records and full normalized disassembly text are "
              "counted, not discarded. Distinct candidate bodies/resources, different symbols, or "
              "mismatching counts/missing symbol bodies remain ambiguous. No per-cubin or loaded-module identity is inferred.",
              "The source identifies ncols, ROWS, has_fusion and has_gate. A gate adds a second dot-product "
              "path and shared partials. The binary includes static paths even when not taken at runtime.",
              "Opcode histograms count static slots, including predicated instructions and padding/NOPs. "
              "They are not dynamic execution counts, memory traffic, stalls or occupancy measurements.",
              "Static stack/local resource metadata alone does not prove runtime spilling. "
              "Raw SASS and resource tool output remain private. No causal conclusion about fast/slow behavior."]
    return "\n".join(lines)+"\n"


def main(args, root=ROOT):
    meta, variants = provenance(root, args.v8_session)
    dll = Path(args.dll).resolve()
    check_dll(dll)
    tool = shutil.which("cuobjdump")
    if not tool:
        raise ValueError("cuobjdump not found in PATH; use the installed CUDA Toolkit command environment")
    tool = str(Path(tool).resolve())
    name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    private = root / "LocalData" / "BinaryPrivate" / name
    private.mkdir(parents=True, exist_ok=False)
    print(f"Private binary-analysis logs: {private}", flush=True)
    version = private/"cuobjdump-version.txt"
    resources = private/"sm86-resources.txt"
    sass = private/"sm86-ptq-sass.txt"
    run_tool(tool, ["--version"], version, private)
    print("Auditing SM_86 resources (read-only)...", flush=True)
    run_tool(tool, ["--gpu-architecture", ARCH, "--dump-resource-usage", dll], resources, private)
    with resources.open(encoding="utf-8-sig", errors="strict") as file:
        selected = parse_resources(file)
    symbols = selected_symbols(selected)
    print(f"Disassembling {len(symbols)} selected PTQ1_0 symbols across six variants...", flush=True)
    run_tool(tool, ["--gpu-architecture", ARCH, "--dump-sass", "--function",
                    ",".join(symbols), dll], sass, private)
    with sass.open(encoding="utf-8-sig", errors="strict") as file:
        assembly = parse_sass(file, selected)
    check_dll(dll)
    result = combine(variants, selected, assembly)
    meta["parser_revision"] = "v9.1-multicandidate"
    meta["raw_output_sha256"] = {p.name: V7.sha(p) for p in (version,resources,sass)}
    meta["cuobjdump_version"] = version.read_text(encoding="utf-8-sig").strip()[:1000]
    out = root / "LocalData" / "Tuning" / name
    out.mkdir(parents=True, exist_ok=False)
    def save(filename, value):
        (out / filename).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    save("RunManifest.json", meta)
    save("PerformanceSummary.json", {"kind": "cuda-offline-v9", "data": {"variants": result}})
    report = markdown(meta, result)
    (out/"PerformanceSummary.md").write_text(report, encoding="utf-8")
    save("Completed.json", {"complete": True, "tool": "offline-cuobjdump", "profiled": False})
    print(report, flush=True)
    print(f"Completed: {out}", flush=True)
    if not args.no_publish:
        subprocess.run(["pwsh", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        str(root/"scripts"/"Publish-Experiment.ps1"), "-SessionPath", str(out)],
                       cwd=root, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v8-session", required=True)
    parser.add_argument("--dll", default=r"C:\LocalAI\Bonsai27B\Runtime\ggml-cuda.dll")
    parser.add_argument("--no-publish", action="store_true")
    main(parser.parse_args())
