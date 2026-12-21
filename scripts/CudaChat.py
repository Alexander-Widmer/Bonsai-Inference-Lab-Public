"""LocalAI CUDA chat for the PrismML llama-server. Python 3.10+, stdlib only."""
import csv
import datetime as dt
import json
import pathlib
import queue
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
import urllib.error
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = ROOT / 'Models' / 'Ternary-Bonsai-2-27B-PTQ1_0.gguf'
SERVER = ROOT / 'Runtime' / 'llama-server.exe'
BENCH = ROOT / 'Benchmarks'
CONTEXT = 4096
MAX_TOKENS = 3072
REASONING_BUDGET = 1024
GPU_LAYERS = '99'
NAME = 'Ternary Bonsai 2 27B'


def request(base, path, payload=None, timeout=10):
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(base + path, data=data, headers={'Content-Type': 'application/json'})
    return urllib.request.urlopen(req, timeout=timeout)


def start_server():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    base = f'http://127.0.0.1:{port}'
    log = BENCH / 'server.log'
    args = [str(SERVER), '-m', str(MODEL), '-ngl', GPU_LAYERS, '-c', str(CONTEXT), '-t', '8', '-np', '1', '--host', '127.0.0.1', '--port', str(port), '--no-ui', '--no-cache-prompt', '--reasoning', 'auto', '--reasoning-format', 'deepseek', '--reasoning-budget', str(REASONING_BUDGET), '--perf']
    started = time.perf_counter()
    with log.open('w', encoding='utf-8') as out:
        proc = subprocess.Popen(args, cwd=SERVER.parent, stdout=out, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    try:
        while time.perf_counter() - started < 300:
            if proc.poll() is not None:
                raise RuntimeError(f'Server exited ({proc.returncode}). See {log}')
            try:
                with request(base, '/health', timeout=2) as response:
                    if json.load(response).get('status') == 'ok':
                        return proc, base, time.perf_counter() - started
            except (OSError, ValueError):
                pass
            time.sleep(.3)
        raise RuntimeError(f'Server startup timeout. See {log}')
    except BaseException:
        stop_server(proc)
        raise


def stop_server(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def gpu_monitor(stop, samples):
    exe = shutil.which('nvidia-smi')
    if not exe:
        return
    while not stop.is_set():
        try:
            result = subprocess.run([exe, '-i', '0', '--query-gpu=temperature.gpu,power.draw,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=3, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), check=True)
            vals = [float(x.strip()) for x in result.stdout.strip().split(',')]
            if len(vals) == 3:
                samples.append((time.perf_counter(), *vals))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        stop.wait(1)


def stream_worker(base, payload, events):
    try:
        with request(base, '/v1/chat/completions', payload, timeout=600) as response:
            for line in response:
                line = line.decode('utf-8').strip()
                if not line.startswith('data:'):
                    continue
                data = line[5:].strip()
                if data == '[DONE]':
                    break
                events.put(('data', json.loads(data), time.perf_counter()))
        events.put(('end', None, time.perf_counter()))
    except Exception as exc:
        events.put(('error', str(exc), time.perf_counter()))


def escaped():
    if sys.platform != 'win32':
        return False
    import msvcrt
    if msvcrt.kbhit():
        return msvcrt.getwch() == '\x1b'
    return False


def fmt(value, suffix='', decimals=2):
    return 'N/A' if value is None else f'{value:.{decimals}f}{suffix}'


def generate(base, history, prompt, thinking):
    events = queue.Queue()
    stop = threading.Event()
    samples = []
    payload = {'model': NAME, 'messages': history + [{'role': 'user', 'content': prompt}], 'stream': True, 'stream_options': {'include_usage': True}, 'timings_per_token': True, 'cache_prompt': False, 'max_tokens': MAX_TOKENS, 'chat_template_kwargs': {'enable_thinking': thinking}, 'temperature': 0.8}
    start = time.perf_counter()
    monitor = threading.Thread(target=gpu_monitor, args=(stop, samples), daemon=True)
    monitor.start()
    threading.Thread(target=stream_worker, args=(base, payload, events), daemon=True).start()
    first = None
    timings = {}
    usage = {}
    answer = []
    reasoning = False
    finish = None
    status = 'Incomplete'
    restart = False
    print(f'Thinking requested: {thinking}\n[ESC = Abbrechen]\n')
    try:
        while True:
            if escaped():
                status, restart = 'Aborted', True
                break
            try:
                kind, data, stamp = events.get(timeout=.05)
            except queue.Empty:
                continue
            if kind == 'error':
                print(f'\nAPI error: {data}')
                status, restart = 'Error', True
                break
            if kind == 'end':
                status = {'stop': 'Finished', 'length': 'Token limit'}.get(finish, finish or 'Incomplete')
                break
            if data.get('error'):
                print(f"\nAPI error: {data['error']}")
                status, restart = 'Error', True
                break
            timings.update(data.get('timings') or {})
            usage.update(data.get('usage') or {})
            for choice in data.get('choices', []):
                delta = choice.get('delta') or {}
                thought = delta.get('reasoning_content') or ''
                content = delta.get('content') or ''
                if (thought or content) and first is None:
                    first = stamp
                if thought:
                    if not reasoning:
                        print('<think>', flush=True)
                        reasoning = True
                    print(thought, end='', flush=True)
                if content:
                    if reasoning:
                        print('\n</think>\n', flush=True)
                        reasoning = False
                    print(content, end='', flush=True)
                    answer.append(content)
                finish = choice.get('finish_reason') or finish
    except KeyboardInterrupt:
        status, restart = 'Aborted', True
    finally:
        end = time.perf_counter()
        stop.set()
        monitor.join(timeout=4)
    if reasoning:
        print('\n</think>')
    valid = [s for s in samples if start <= s[0] <= end]
    energy = sum((b[0]-a[0])*(a[2]+b[2])/2 for a,b in zip(valid, valid[1:])) if len(valid)>1 else None
    coverage = (valid[-1][0]-valid[0][0])/(end-start) if len(valid)>1 else 0
    count = usage.get('completion_tokens', timings.get('predicted_n'))
    rate = timings.get('predicted_per_second')
    input_count = usage.get('prompt_tokens', timings.get('prompt_n'))
    efficiency = count/energy if count is not None and energy and coverage >= .9 and status == 'Finished' else None
    row = {'Timestamp': dt.datetime.now().isoformat(timespec='seconds'), 'Model': NAME, 'Backend': 'CUDA requested', 'Quantization': 'PTQ1_0 (1.75 bpw)', 'Thinking requested': thinking, 'Status': status, 'Total duration (s)': end-start, 'Input tokens': input_count, 'Generated tokens': count, 'Tokens/s': rate, 'Prompt eval (t/s)': timings.get('prompt_per_second'), 'TTFT (ms)': (first-start)*1000 if first else None, 'GPU peak (C)': max((s[1] for s in valid), default=None), 'GPU average (W)': sum(s[2] for s in valid)/len(valid) if valid else None, 'VRAM peak (MiB)': max((s[3] for s in valid), default=None), 'GPU sampled energy (J)': energy, 'GPU sample coverage': coverage, 'Tokens/GPU sampled joule': efficiency, 'Context': CONTEXT}
    print('\n\n' + '='*50 + '\nPerformance\n' + '='*50)
    for key, val in row.items():
        if key == 'Timestamp':
            continue
        print(f'{key + ":":27} {fmt(val) if isinstance(val, float) else val if val is not None else "N/A"}')
    print('='*50)
    path = BENCH / 'CudaChat.csv'
    new = not path.exists() or path.stat().st_size == 0
    with path.open('a', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(row), delimiter=';')
        if new:
            writer.writeheader()
        writer.writerow(row)
    if status == 'Finished' and answer:
        history.extend([{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': ''.join(answer)}])
    return restart


def main():
    if not MODEL.is_file() or not SERVER.is_file():
        raise FileNotFoundError(f'Expected {MODEL} and {SERVER}')
    BENCH.mkdir(exist_ok=True)
    print('='*50 + '\nLocalAI - ' + NAME + '\nBackend: NVIDIA CUDA (requested)\n' + '='*50)
    thinking = input('Thinking deaktivieren? [j/N]: ').strip().lower() not in ('j', 'ja', 'y', 'yes')
    proc = None
    history = []
    try:
        print('Initializing model...')
        proc, base, duration = start_server()
        print(f'Model initialized in {duration:.2f} seconds')
        print('/think | /nothink | /clear | /bye | ESC = Abbrechen')
        while True:
            prompt = input('\n>>> ').strip()
            if prompt in ('/bye', '/exit'):
                break
            if prompt in ('/think', '/nothink'):
                thinking = prompt == '/think'
                print(f'Thinking requested: {thinking}')
                continue
            if prompt == '/clear':
                history.clear()
                print('Chat history cleared.')
                continue
            if not prompt:
                continue
            mode = thinking
            for suffix, value in ((' /nothink', False), (' /think', True)):
                if prompt.endswith(suffix):
                    prompt, mode = prompt[:-len(suffix)].rstrip(), value
                    break
            if generate(base, history, prompt, mode):
                # Restart our own process to guarantee cancellation of the active request.
                stop_server(proc)
                print('Reinitializing model...')
                proc, base, duration = start_server()
                print(f'Model initialized in {duration:.2f} seconds')
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        if proc is not None:
            stop_server(proc)


if __name__ == '__main__':
    main()
