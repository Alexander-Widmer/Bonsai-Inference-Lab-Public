"""Bounded, opt-in Microsoft Learn MCP retrieval for coding repairs.

No model-generated search strings, source, test data or raw compiler messages
leave the workstation. The model never receives a network execution capability.
"""
import asyncio
import hashlib
import json
import re
import time
from importlib.metadata import version

ENDPOINT = "https://learn.microsoft.com/api/mcp"
TOOL = "microsoft_docs_search"
# Fixed public vocabulary, not arbitrary identifiers from a candidate.
TYPES = (
    "LinkedList", "LinkedListNode", "Dictionary", "HashSet", "List", "Queue",
    "Stack", "Task", "TaskCompletionSource", "SemaphoreSlim", "CancellationToken",
    "CancellationTokenSource", "IEnumerable", "String", "StringBuilder", "Math",
    "Array", "Enumerable", "ConcurrentDictionary", "TimeSpan", "DateTime",
    "ArgumentException", "ArgumentOutOfRangeException", "InvalidOperationException",
    "Decimal", "ValueTask", "IReadOnlyList", "IReadOnlyDictionary", "KeyValuePair",
)
ERROR_CODES = {
    "CS0029", "CS0030", "CS0117", "CS0120", "CS0122", "CS0165", "CS0173",
    "CS0246", "CS0305", "CS0411", "CS0535", "CS1061", "CS1501", "CS1503",
    "CS1662", "CS1729", "CS7036", "CS8130", "CS8600", "CS8602", "CS8604",
}
MAX_CONTEXT = 4000

def build_query(diagnostics):
    """Only static allowlisted BCL names and compiler codes can be transmitted."""
    codes = sorted(set(re.findall(r"\bCS\d{4}\b", " ".join(diagnostics))) & ERROR_CODES)
    if not codes:
        return None
    types = [name for name in TYPES if any(
        re.search(r"\b" + re.escape(name) + r"\b", line) for line in diagnostics
    )][:4]
    return ".NET 10 C# " + " ".join(codes) + (" " + " ".join(types) if types else "") + " API reference compiler error"

def require_sdk():
    installed = version("mcp")
    match = re.match(r"^(\d+)\.(\d+)(?:\.|$)", installed)
    if not match or tuple(map(int, match.groups())) < (1, 30) or int(match[1]) != 1:
        raise RuntimeError("Install a supported MCP SDK: mcp>=1.30,<2")
    return installed

async def _search(query):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    import httpx
    async with asyncio.timeout(25):
        async with httpx.AsyncClient(follow_redirects=False, trust_env=False, timeout=10) as client:
            async with streamable_http_client(ENDPOINT, http_client=client) as streams:
                async with ClientSession(streams[0], streams[1]) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    tool = next((item for item in tools.tools if item.name == TOOL), None)
                    if tool is None or "query" not in tool.inputSchema.get("properties", {}):
                        raise RuntimeError("Microsoft Learn search tool missing or changed")
                    result = await session.call_tool(TOOL, {"query": query})
                    if result.isError:
                        raise RuntimeError("Microsoft Learn tool returned an error")
                    parts = [item.text for item in result.content if item.type == "text"]
                    return "\n".join(parts)[:MAX_CONTEXT]

def lookup(query, search=None):
    """Returns context and publish-safe metadata; failures are explicit, not fatal."""
    started = time.monotonic()
    meta = dict(status="NOT_APPLICABLE", calls=0, seconds=0, query=query,
                sha256=None, urls=[])
    if not query:
        return "", meta
    meta.update(calls=1)
    try:
        if search is None:
            require_sdk()
            search = lambda q: asyncio.run(_search(q))
        context = search(query)[:MAX_CONTEXT]
        # Only Microsoft Learn URLs in metadata; omit arbitrary returned text.
        urls = re.findall(r"https://learn\.microsoft\.com/[a-zA-Z0-9_./%~-]+", context)
        meta.update(status="OK" if context.strip() else "EMPTY",
                    sha256=hashlib.sha256(context.encode()).hexdigest(),
                    urls=list(dict.fromkeys(urls))[:5])
        return context, meta
    except Exception:
        meta["status"] = "UNAVAILABLE"
        return "", meta
    finally:
        meta["seconds"] = round(time.monotonic()-started, 3)
