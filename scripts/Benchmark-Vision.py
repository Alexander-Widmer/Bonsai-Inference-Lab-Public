"""Controlled multimodal benchmark, using only the Python standard library."""
import argparse
import base64
import csv
import hashlib
import json
import math
import os
import shutil
import socket
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "vision"
PLAIN = "Bonsai-2.5-27B-Vision"
MTP = "Bonsai-2.5-27B-MTP-Vision"
PORT = 8081
URL = f"http://127.0.0.1:{PORT}"
GPU_QUERY = ("timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,"
             "temperature.gpu,power.draw,clocks.gr,clocks.mem,power.limit,pstate,"
             "pcie.link.gen.current,pcie.link.width.current")
FIELDS = ["Model", "Run", "StartedUtc", "EndedUtc", "PromptTokens",
          "CompletionTokens", "DurationSeconds", "EndToEndTokensPerSecond",
          "GenerationTokensPerSecond", "PromptTokensPerSecond", "FinishReason",
          "CorrectFields", "TotalFields", "QualityPercent", "QualityStatus",
          "GpuSamples", "GpuActiveSamples", "GpuMode", "GpuStatus", "GpuMaxGapSeconds",
          "GpuError", "Status", "Error"]


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_fixture(folder=FIXTURE):
    reference = json.loads((folder / "TechnicalDashboard-v1.expected.json").read_text(encoding="utf-8-sig"))
    image = (folder / reference["fixture"]).read_bytes()
    prompt = (folder / "TechnicalDashboard-v1.prompt.txt").read_text(encoding="utf-8-sig")
    if digest(image) != reference["sha256"]:
        raise ValueError("Fixture SHA-256 mismatch")
    if reference["mime_type"] != "image/png" or not image.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Expected a PNG fixture")
    if len(reference["expected"]) != 17:
        raise ValueError("Expected exactly 17 reference fields")
    return reference, image, prompt


def plan(root, selection, runs, maximum, sampler):
    profiles = [PLAIN, MTP] if selection == "Both" else [MTP if selection == "MTP" else PLAIN]
    result = []
    for model in profiles:
        suffix = "-mtp" if model == MTP else ""
        args = [
            "--host", "127.0.0.1", "--port", str(PORT),
            "--model", str(root / "Models" / f"Ternary-Bonsai-2.5-27B-PTQ1_0{suffix}.gguf"),
            "--mmproj", str(root / "Models" / "Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf"),
            "--alias", model, "--ctx-size", "16384", "--n-gpu-layers", "99",
            "--parallel", "1", "--flash-attn", "on", "--jinja",
            "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
        ]
        if model == MTP:
            args += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1",
                     "--spec-draft-type-k", "q4_0", "--spec-draft-type-v", "q4_0",
                     "--spec-draft-window", "2048"]
        result.append({"model": model, "arguments": args, "context": 16384,
                       "draft": int(model == MTP), "chained": False,
                       "runs": runs, "max_tokens": maximum, "gpu_sampler": sampler})
    return result


def request_body(model, image, prompt, maximum):
    return {"model": model, "messages": [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(image).decode("ascii")}},
    ]}], "max_tokens": maximum, "temperature": 0.0, "top_p": 0.95, "top_k": 20,
        "min_p": 0, "seed": 42, "stream": False, "cache_prompt": False}


def strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def equal(actual, expected):
    if type(expected) in (int, float):
        try:
            return (type(actual) in (int, float) and
                    math.isclose(actual, expected, rel_tol=0, abs_tol=1e-6))
        except OverflowError:
            return False
    return type(actual) is type(expected) and actual == expected


def score_response(response, expected):
    choice = (response.get("choices") or [{}])[0]
    content = (choice.get("message") or {}).get("content")
    finish = choice.get("finish_reason")
    parsed, error = {}, ""
    try:
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Empty final answer")
        parsed = json.loads(content, object_pairs_hook=strict_object,
                            parse_constant=reject_constant, parse_float=finite_float)
        if not isinstance(parsed, dict):
            raise ValueError("Final answer is not a JSON object")
    except (ValueError, TypeError, RecursionError) as exc:
        parsed, error = {}, str(exc)
    fields = {key: {"expected": value, "actual": parsed.get(key),
                    "present": key in parsed,
                    "correct": key in parsed and equal(parsed[key], value)}
              for key, value in expected.items()}
    correct = sum(item["correct"] for item in fields.values())
    extras = sorted(set(parsed) - set(expected))
    if finish != "stop" or not isinstance(content, str) or not content.strip():
        status = "INCOMPLETE"
    elif error or extras or correct != len(expected):
        status = "FAIL"
    else:
        status = "PASS"
    return {"status": status, "finish_reason": finish, "json_valid": not error,
            "parse_error": error, "extra_fields": extras, "correct": correct,
            "total": len(expected), "percent": round(100 * correct / len(expected), 2),
            "fields": fields}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# Explicitly avoid system HTTP proxy settings and all redirects.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def http_json(path, body=None, timeout=900):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(URL + path, data=data,
                                     headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=timeout) as response:
        return json.loads(response.read())


def stop_process(process):
    if process is not None and process.poll() is None:
        try:
            process.terminate()
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def server_ready(process):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited ({process.returncode}); see stderr.log")
        try:
            if http_json("/health", timeout=2).get("status") == "ok":
                return
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise TimeoutError("llama-server health timeout")


def sample_count(path):
    if not path.is_file():
        return 0
    try:
        with path.open(encoding="utf-8-sig", errors="replace", newline="") as source:
            rows = list(csv.reader(source))
    except OSError:
        return 0
    return sum(len(row) == len(rows[0]) and bool(row[0].strip())
               for row in rows[1:]) if rows and rows[0] else 0


class GpuSampler:
    """Stream CSV to disk; fall back to bounded polling if stdout never flushes.

    Arrival times use the local monotonic clock. GPU timestamps remain in the
    original CSV and are not inferred from subprocess arrival times.
    """
    def __init__(self, path, command=None, startup_timeout=3, interval=2):
        self.path = path
        self.stderr_path = path.with_suffix(".stderr.log")
        self.command = command
        self.startup_timeout = startup_timeout
        self.interval = interval
        self.mode = "NONE"
        self.notes = []
        self.arrivals = []
        self.ready = threading.Event()
        self.halt = threading.Event()
        self.process = None
        self.thread = None
        self.header = None
        self.started = None
        self.ended = None
        self.finished = False
        self.stopped = True

    def _args(self):
        return [*self.command, f"--query-gpu={GPU_QUERY}", "--format=csv"]

    def _consume(self, lines):
        # The worker is the sole writer. No polling of a partially written file.
        with self.path.open("a", encoding="utf-8", newline="") as target:
            writer = csv.writer(target)
            for line in lines:
                if self.halt.is_set():
                    break
                row = next(csv.reader([line]), [])
                if len(row) != len(GPU_QUERY.split(",")):
                    continue
                if row[0].strip().lower() == "timestamp":
                    if self.header is None:
                        self.header = row
                        writer.writerow([*row, "sample_received_utc"])
                        target.flush()
                    continue
                if self.header is None or not row[0].strip():
                    continue
                received = time.monotonic()
                writer.writerow([*row, utc()])
                target.flush()
                self.arrivals.append(received)
                self.ready.set()

    def _stream(self):
        try:
            self._consume(self.process.stdout)
        except (OSError, ValueError) as exc:
            self.notes.append(f"Stream error: {exc}")

    def _poll(self):
        while not self.halt.is_set():
            try:
                with self.stderr_path.open("ab") as stderr:
                    result = subprocess.run(
                        self._args(), stdout=subprocess.PIPE, stderr=stderr,
                        encoding="utf-8", errors="replace", timeout=4,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if result.returncode:
                    self.notes.append(f"Single query exited {result.returncode}")
                else:
                    self._consume(result.stdout.splitlines())
            except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
                self.notes.append(f"Single query error: {exc}")
            self.halt.wait(self.interval)

    def _stop_worker(self):
        self.halt.set()
        stop_process(self.process)
        if self.thread is not None:
            self.thread.join(timeout=6)
            if self.thread.is_alive():
                self.notes.append("GPU sampler worker did not stop within timeout")
                return False
        if self.process is not None and self.process.stdout is not None:
            self.process.stdout.close()
        self.process = None
        self.thread = None
        return True

    def start(self):
        if self.command is None:
            exe = shutil.which("nvidia-smi")
            if exe is None:
                self.notes.append("nvidia-smi not found")
                return
            self.command = [exe]
        self.mode = "STREAM"
        try:
            with self.stderr_path.open("ab") as stderr:
                # No -f: Python owns the file and flushes every complete sample.
                self.process = subprocess.Popen(
                    [*self._args(), "-l", "1"], stdout=subprocess.PIPE,
                    stderr=stderr, encoding="utf-8", errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.thread = threading.Thread(target=self._stream, daemon=True)
            self.thread.start()
            if self.ready.wait(self.startup_timeout) and self.process.poll() is None:
                return
            self.notes.append(f"No live streaming sampler at startup (exit={self.process.poll()})")
        except OSError as exc:
            self.notes.append(f"Cannot start streaming sampler: {exc}")
        if not self._stop_worker():
            return
        # Discard the unsuccessful preflight capture; never mix sampler modes.
        self.path.unlink(missing_ok=True)
        self.arrivals.clear()
        self.header = None
        self.ready.clear()
        self.halt.clear()
        self.mode = "POLL"
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()
        if not self.ready.wait(5):
            self.notes.append("No valid initial polling sample within 5 seconds")

    def begin(self):
        self.started = time.monotonic()

    def end(self):
        self.ended = time.monotonic()

    def finish(self):
        if not self.finished:
            self.finished = True
            self.stopped = self._stop_worker()
        active = [t for t in self.arrivals if self.started is not None
                  and self.ended is not None and self.started <= t <= self.ended]
        max_gap = None
        if self.started is not None and self.ended is not None:
            points = [self.started, *active, self.ended]
            max_gap = max(b - a for a, b in zip(points, points[1:]))
        if not active:
            status = "NO_ACTIVE_SAMPLES"
        elif not self.stopped or max_gap > (4 if self.mode == "STREAM" else 7):
            status = "PARTIAL"
        else:
            status = "OK"
        return {"GpuSamples": len(self.arrivals), "GpuActiveSamples": len(active),
                "GpuMode": self.mode, "GpuStatus": status, "GpuMaxGapSeconds": round(max_gap, 3) if max_gap is not None else None,
                "GpuError": "; ".join(self.notes)}


def start_sampler(path):
    sampler = GpuSampler(path)
    try:
        sampler.start()
    except BaseException:
        sampler.finish()
        raise
    return sampler


def new_row(model, run, total):
    row = dict.fromkeys(FIELDS)
    row.update(Model=model, Run=run, TotalFields=total, Status="FAILED",
               QualityStatus="NOT_RUN", GpuSamples=0, GpuActiveSamples=0,
               GpuMode="NONE", GpuStatus="NOT_RUN", GpuError="", Error="")
    return row


def measured_run(profile, run, body, expected, out):
    model = profile["model"]
    tag = f"{model}-run{run}"
    row = new_row(model, run, len(expected))
    gpu_path = out / (tag + "-gpu.csv")
    gpu = None
    row["GpuStatus"] = "DISABLED" if not profile["gpu_sampler"] else "NOT_RUN"
    try:
        if profile["gpu_sampler"]:
            try:
                gpu = start_sampler(gpu_path)
                print(f"  GPU sampler: {gpu.mode}", flush=True)
            except (OSError, RuntimeError) as exc:
                row.update(GpuStatus="UNAVAILABLE", GpuError=str(exc))
                print(f"  WARNING: GPU sampler unavailable: {exc}", flush=True)
        row["StartedUtc"] = utc()
        if gpu:
            gpu.begin()
        start = time.perf_counter()
        try:
            response = http_json("/v1/chat/completions", body)
        finally:
            elapsed = time.perf_counter() - start
            row["EndedUtc"] = utc()
            row["DurationSeconds"] = round(elapsed, 3)
            if gpu:
                gpu.end()
                # Stop outside the measured wall time, before scoring or saving.
                row.update(gpu.finish())
        write_json(out / (tag + ".json"), response)
        score = score_response(response, expected)
        write_json(out / (tag + "-score.json"), score)
        usage, timing = response.get("usage") or {}, response.get("timings") or {}
        row.update(PromptTokens=usage.get("prompt_tokens"),
                   CompletionTokens=usage.get("completion_tokens"),
                   GenerationTokensPerSecond=timing.get("predicted_per_second"),
                   PromptTokensPerSecond=timing.get("prompt_per_second"),
                   FinishReason=score["finish_reason"], CorrectFields=score["correct"],
                   QualityPercent=score["percent"], QualityStatus=score["status"])
        tokens = row["CompletionTokens"]
        speed = row["GenerationTokensPerSecond"]
        if type(tokens) is int and tokens > 0 and elapsed > 0:
            row["EndToEndTokensPerSecond"] = round(tokens / elapsed, 2)
        if type(tokens) is int and tokens > 0 and type(speed) in (int, float) and math.isfinite(speed) and speed > 0:
            row["Status"] = "OK"
        else:
            row["Error"] = "Missing or invalid generation timing/token count"
    except Exception as exc:
        row["Error"] = str(exc)
    finally:
        if gpu:
            row.update(gpu.finish())
        if profile["gpu_sampler"] and row["GpuStatus"] != "OK":
            print(f"  WARNING: GPU telemetry {row['GpuStatus']} | "
                  f"{row['GpuActiveSamples']} active samples | {row['GpuError']}", flush=True)
    return row


def save_results(out, rows):
    with (out / "Results.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "Results.json", rows)


def summarize(out, rows):
    lines = ["# Multimodal benchmark — TechnicalDashboard-v1", "",
             "| Profile | Performance OK | Quality PASS | Mean fields correct | Mean decode t/s | GPU coverage OK |",
             "|---|---:|---:|---:|---:|---:|"]
    for profile in dict.fromkeys(row["Model"] for row in rows):
        group = [row for row in rows if row["Model"] == profile]
        valid = [row["GenerationTokensPerSecond"] for row in group if row["Status"] == "OK"]
        scored = [row["CorrectFields"] for row in group if row["CorrectFields"] is not None]
        passed = sum(row["QualityStatus"] == "PASS" for row in group)
        avg = f"{statistics.mean(scored):.2f}/17 ({len(scored)} scored)" if scored else "n/a"
        tps = f"{statistics.mean(valid):.2f}" if valid else "n/a"
        coverage = sum(row["GpuStatus"] == "OK" for row in group)
        lines.append(f"| {profile} | {len(valid)}/{len(group)} | {passed}/{len(group)} | {avg} | {tps} | {coverage}/{len(group)} |")
    lines += ["", "Performance OK is independent of quality. PASS requires stop, strict JSON, "
              "all 17 fields correct, and no extra fields. INCOMPLETE never passes. "
              "Mean field score includes any parsed partial answers but excludes unscored transport failures.",
              "Decode rates measure all output tokens, including reasoning. GPU coverage OK means active sample arrival gaps met the sampler threshold; not proof of continuous measurement.",
              "Text warm-up precedes each profile; first image request can be cold. "
              "Prompt-cache reuse is disabled by request; internal image caching is not assumed absent."]
    (out / "VisionSummary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[:3 + 1 + len(dict.fromkeys(row["Model"] for row in rows))]), flush=True)


def run_benchmark(root, out, profiles, reference, image, prompt):
    exe = root / "Runtime" / "llama-server.exe"
    required = {exe}
    for profile in profiles:
        args = profile["arguments"]
        required.update(Path(args[args.index(flag) + 1]) for flag in ("--model", "--mmproj"))
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required file missing: {path}")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", PORT))
    out.mkdir(parents=True, exist_ok=False)
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith("LLAMA_ARG_") and key.upper() != "LLAMA_MTP_CHAIN"}
    metadata = {"schema": 2, "gpu_sampler_policy": "stream-stdout-1s-or-poll-2s", "fixture": reference["fixture"], "image_sha256": digest(image),
                "image_bytes": len(image), "width": reference["width"], "height": reference["height"],
                "prompt_sha256_utf8": digest(prompt.encode("utf-8")),
                "reference": reference, "profiles": profiles,
                "runtime": str(exe), "runtime_bytes": exe.stat().st_size,
                "runtime_sha256": digest(exe.read_bytes()),
                "sampling": {"temperature": 0.0, "top_p": 0.95, "top_k": 20,
                             "min_p": 0, "seed": 42, "cache_prompt": False},
                "started_utc": utc(), "model_files": [{"file": str(p), "bytes": p.stat().st_size}
                                                       for p in sorted(required - {exe})]}
    write_json(out / "VisionConfig.json", metadata)
    (out / "VisionPrompt.txt").write_text(prompt, encoding="utf-8")
    rows = []
    for profile in profiles:
        model, args = profile["model"], profile["arguments"]
        print(f"\n{model} | 16K | draft={profile['draft']}", flush=True)
        server = None
        try:
            with (out / f"{model}-stdout.log").open("wb") as stdout, (out / f"{model}-stderr.log").open("wb") as stderr:
                try:
                    server = subprocess.Popen([str(exe), *args], cwd=exe.parent, env=env,
                                              stdout=stdout, stderr=stderr,
                                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    server_ready(server)
                    http_json("/v1/chat/completions", {"model": model,
                              "messages": [{"role": "user", "content": "Antworte kurz mit OK."}],
                              "max_tokens": 32, "temperature": 0, "stream": False}, timeout=180)
                    body = request_body(model, image, prompt, profile["max_tokens"])
                    for run in range(1, profile["runs"] + 1):
                        print(f"  Run {run}/{profile['runs']} ...", flush=True)
                        row = measured_run(profile, run, body, reference["expected"], out)
                        rows.append(row)
                        save_results(out, rows)
                        print(f"  {row['GenerationTokensPerSecond']} t/s | "
                              f"{row['CorrectFields']}/17 | {row['QualityStatus']} | "
                              f"{row['Status']} | GPU {row['GpuStatus']} ({row['GpuMode']}, "
                              f"{row['GpuActiveSamples']} active samples)", flush=True)
                        if row["Error"]:
                            print(f"  {row['Error']}", flush=True)
                        time.sleep(5)
                finally:
                    stop_process(server)
        except Exception as exc:
            print(f"  Profile error: {exc}", flush=True)
            completed = {r["Run"] for r in rows if r["Model"] == model}
            for run in range(1, profile["runs"] + 1):
                if run not in completed:
                    row = new_row(model, run, len(reference["expected"]))
                    row["Error"] = str(exc)
                    rows.append(row)
            save_results(out, rows)
    summarize(out, rows)
    print(f"Results: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", choices=("Both", "Plain", "MTP"), default="Both")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--no-gpu-sampler", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.runs <= 10 or not 256 <= args.max_tokens <= 8192:
        parser.error("runs must be 1..10 and max-tokens 256..8192")
    reference, image, prompt = load_fixture()
    profiles = plan(args.root, args.model, args.runs, args.max_tokens, not args.no_gpu_sampler)
    if args.plan_only:
        print(json.dumps({"fixture": reference["fixture"], "sha256": digest(image),
                          "image_bytes": len(image), "reference_fields": len(reference["expected"]),
                          "profiles": profiles}, indent=2))
        return
    if args.output is None:
        parser.error("--output is required for a real run")
    run_benchmark(args.root, args.output, profiles, reference, image, prompt)


if __name__ == "__main__":
    main()
