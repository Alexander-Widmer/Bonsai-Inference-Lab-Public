"""Exercise real MCP stdio discovery and calls with synthetic data or a local runtime."""
import argparse
import asyncio
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import threading
import time

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@contextmanager
def fixture():
    key = secrets.token_hex(24)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if (self.path != "/v1/chat/completions" or data["model"] != "offline"
                    or self.headers["Authorization"] != "Bearer " + key):
                self.send_error(401)
                return
            text = data["messages"][0]["content"]
            if text == "delay":
                time.sleep(0.3)
            self.send_response(302 if text == "redirect" else 200)
            if text == "redirect":
                self.send_header("Location", "/forbidden")
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{
                "message": {"content": "OK" if text != "empty" else "",
                            "reasoning_content": "hidden"},
                "finish_reason": "length" if text == "cut" else "stop"}]}).encode())

    with tempfile.TemporaryDirectory() as folder, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
        path = Path(folder) / "key"
        path.touch(mode=0o600)
        path.write_text(key)
        threading.Thread(target=http.serve_forever, daemon=True).start()
        try:
            yield dict(BO_PORT=str(http.server_port), BO_MODEL="offline", BO_KEY_FILE=str(path))
        finally:
            http.shutdown()


async def check(env, offline):
    params = StdioServerParameters(command=sys.executable,
        args=["-I", str(Path(__file__).with_name("server.py").resolve())], env=env)
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        await session.initialize()
        names = {tool.name for tool in (await session.list_tools()).tools}
        assert names == {"ask_bonsai", "start_bonsai_reasoning", "get_bonsai_result"}

        async def call(name="ask_bonsai", **args):
            result = await session.call_tool(name, args)
            assert not result.isError
            return json.loads(result.content[0].text)

        answer = await call(prompt="Reply with OK.")
        if answer.get("status") != "done":
            raise SystemExit(answer.get("error", "Runtime unavailable"))
        if not offline:
            print("PASS: three MCP tools and a nonempty local response")
            return
        assert answer == {"status": "done", "answer": "OK", "truncated": False}
        assert (await call(prompt="cut"))["truncated"]
        assert (await call(prompt="empty"))["status"] == "error"
        assert (await call(prompt="redirect"))["error"] == "Runtime HTTP 302"
        for args in (dict(prompt="x", max_tokens=4097), dict(prompt="x"*12001)):
            assert (await session.call_tool("ask_bonsai", args)).isError
        result = await call("start_bonsai_reasoning", prompt="delay")
        ticket = result["ticket"]
        assert (await call(prompt="second"))["status"] == "busy"
        assert (await call("get_bonsai_result", ticket="0"*48))["status"] == "unknown"
        for _ in range(50):
            result = await call("get_bonsai_result", ticket=ticket)
            if result["status"] != "running":
                break
            await asyncio.sleep(0.05)
        assert result == answer
        Path(env["BO_KEY_FILE"]).chmod(0o644)
        assert (await call(prompt="bad permissions"))["status"] == "error"
        print("PASS: stdio, auth, limits, privacy, redirect, busy, job polling, key permissions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    if parser.parse_args().offline:
        with fixture() as config:
            asyncio.run(check(config, True))
    else:
        asyncio.run(check({k: os.environ[k] for k in ("BO_PORT", "BO_MODEL", "BO_KEY_FILE")
                           if k in os.environ}, False))
