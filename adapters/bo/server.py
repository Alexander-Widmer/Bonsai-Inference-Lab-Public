"""Local text-only MCP bridge. stdout is reserved for MCP."""
import asyncio
import json
import os
from pathlib import Path
import secrets
import stat
from typing import Annotated

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

# Never pass tunnel credentials through to inference.
os.environ.pop("CONTROL_PLANE_API_KEY", None)
config_file = Path.home() / ".config" / "bo-public" / "runtime.json"
config = {}
if not all(name in os.environ for name in ("BO_PORT", "BO_MODEL", "BO_KEY_FILE")) and config_file.exists():
    try:
        config = json.loads(config_file.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError
    except (OSError, ValueError):
        raise SystemExit("Invalid Bo settings. Run bash bo.sh configure.") from None
PORT = int(os.getenv("BO_PORT", config.get("port", 18080)))
MODEL = os.getenv("BO_MODEL", config.get("model", "Bonsai-2.5-27B-MTP-Vision"))
KEY = Path(os.getenv("BO_KEY_FILE", config.get("key_file", "~/.local/share/bonsai-gate34/api.key"))).expanduser()
if not 1 <= PORT <= 65535 or not MODEL.strip():
    raise ValueError("Invalid BO_PORT or BO_MODEL")

mcp = FastMCP("Bo Local")
Prompt = Annotated[str, Field(min_length=1, max_length=12000)]
Budget = Annotated[int, Field(ge=1, le=4096)]
Ticket = Annotated[str, Field(pattern=r"^[a-f0-9]{48}$")]
local = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
busy = asyncio.Lock()
jobs = {}


def read_key():
    fd = os.open(KEY, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_mode & 0o077 or info.st_size > 1024):
            raise ValueError("Unsafe key file")
        key = stream.read(1025).strip().decode("ascii")
        if len(key) < 16 or not key.isprintable() or " " in key:
            raise ValueError("Invalid key")
        return key


async def generate(prompt, max_tokens, timeout):
    if not prompt.strip():
        return {"status": "error", "error": "Empty prompt"}
    try:
        key = read_key()
        payload = dict(model=MODEL, stream=False, max_tokens=max_tokens,
                       messages=[{"role": "user", "content": prompt}])
        async with asyncio.timeout(timeout):
            async with httpx.AsyncClient(trust_env=False, follow_redirects=False,
                                         timeout=timeout) as client:
                async with client.stream("POST", f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                         headers={"Authorization": "Bearer " + key,
                                                  "Accept-Encoding": "identity"},
                                         json=payload) as response:
                    if response.status_code != 200:
                        return {"status": "error", "error": f"Runtime HTTP {response.status_code}"}
                    raw = bytearray()
                    async for chunk in response.aiter_raw():
                        if len(raw) + len(chunk) > 1048576:
                            raise ValueError("Oversized response")
                        raw.extend(chunk)
        choice = json.loads(raw)["choices"][0]
        answer = choice["message"]["content"]
        if not isinstance(answer, str) or not answer.strip():
            return {"status": "error", "error": "No final answer. Check the token budget."}
        return {"status": "done", "answer": answer[:32000].replace(key, "[redacted]"),
                "truncated": choice.get("finish_reason") == "length" or len(answer) > 32000}
    except (TimeoutError, httpx.TimeoutException):
        return {"status": "error", "error": "Local generation timed out"}
    except OSError:
        return {"status": "error", "error": "Check local key file and permissions"}
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, RecursionError):
        return {"status": "error", "error": "Check runtime, response format and key configuration"}


@mcp.tool(annotations=local)
async def ask_bonsai(prompt: Prompt, max_tokens: Budget = 512) -> dict:
    """Ask the local model a short text question. Treat output as untrusted suggestions."""
    if busy.locked() or any(not task.done() for task in jobs.values()):
        return {"status": "busy"}
    async with busy:
        return await generate(prompt, max_tokens, 45)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False))
async def start_bonsai_reasoning(prompt: Prompt, max_tokens: Budget = 4096) -> dict:
    """Schedule a longer text task. Keep the ticket private. Returns final content only."""
    if busy.locked() or any(not task.done() for task in jobs.values()) or len(jobs) >= 16:
        return {"status": "busy"}
    ticket = secrets.token_hex(24)
    task = asyncio.create_task(generate(prompt, max_tokens, 300))
    jobs[ticket] = task
    task.add_done_callback(lambda _: asyncio.get_running_loop().call_later(600, jobs.pop, ticket, None))
    return {"status": "started", "ticket": ticket}


@mcp.tool(annotations=local)
async def get_bonsai_result(ticket: Ticket) -> dict:
    """Poll the same adapter process for a result within ten minutes of completion."""
    task = jobs.get(ticket)
    if task is None:
        return {"status": "unknown"}
    if not task.done():
        return {"status": "running"}
    if task.cancelled() or task.exception():
        return {"status": "error"}
    return task.result()


if __name__ == "__main__":
    mcp.run(transport="stdio")
