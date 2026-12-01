"""LFM3 with the board tools: an MCP client for the board server, and the agent loop.

    client = BoardClient()              # starts hybrid-circuit-model\\hil\\board_server.py (add sim=True: no hardware)
    reply = run_turn(lm, history, client)

The server owns the serial port and the 1 kHz loop; this side only sends goals (draw a circle, move line 1 up).
LFM3 writes tool calls in its native format, which parse_tool_calls() reads (as in the model card).
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
CIRCUIT = HERE.parent / "hybrid-circuit-model" / "hybrid-circuit-model"
SERVER = CIRCUIT / "hil" / "board_server.py"

SYSTEM = ("You are a helpful assistant running locally on this PC, connected to a small circuit board with two lines. "
          "Use the board tools when the user asks you to draw something, to change a line, to check the lines, or to "
          "switch them off. Every such request needs its own tool call, even if you did something similar earlier "
          "in the conversation. Only say something happened on the board when a tool result for this request says "
          "so. Otherwise just answer. Keep answers brief.")

# Result fields LFM3 doesn't need (paths and addresses); dropped from what it reads and from the chat history.
_NOISE = ("page", "session", "picture", "board", "measured_through", "drawn", "limit")


def compact(result):
    if isinstance(result, dict):
        return {k: compact(v) for k, v in result.items() if k not in _NOISE}
    return result


def trim_history(history: list[dict], max_messages: int) -> list[dict]:
    """The last messages, cut only where a user turn starts (a tool result never loses its call)."""
    if len(history) <= max_messages:
        return list(history)
    starts = [i for i, m in enumerate(history) if m.get("role") == "user"]
    cut = next((i for i in starts if len(history) - i <= max_messages), starts[-1] if starts else 0)
    return list(history[cut:])

CALL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.DOTALL)
PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def parse_tool_calls(text: str) -> list[dict]:
    calls = []
    for name, body in CALL_RE.findall(text):
        args = {}
        for key, value in PARAM_RE.findall(body):
            try:
                args[key.strip()] = json.loads(value)
            except json.JSONDecodeError:
                args[key.strip()] = value.strip()
        calls.append({"type": "function", "function": {"name": name.strip(), "arguments": args}})
    return calls


def strip_tool_calls(text: str) -> str:
    return re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL).strip()


class BoardClient:
    """Runs the board server as a subprocess and calls its tools from ordinary (synchronous) code."""

    def __init__(self, sim: bool = False, open_page: bool = True, timeout: float = 60.0):
        from mcp import StdioServerParameters
        python = Path(sys.executable).with_name("python.exe")       # console python; MCP hides its window
        args = [str(SERVER)] + (["--sim"] if sim else []) + ([] if open_page else ["--no-page"])
        self.params = StdioServerParameters(command=str(python if python.exists() else sys.executable),
                                            args=args, cwd=str(CIRCUIT), env={"PYTHONIOENCODING": "utf-8"})
        self.sim = sim
        self.tools: list[dict] = []
        self.client = None
        self._error = None
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, name="mcp-client", daemon=True).start()
        asyncio.run_coroutine_threadsafe(self._start(), self.loop).result(timeout)
        if self._error:
            raise RuntimeError(f"board server didn't start: {self._error}")

    async def _start(self):
        self._ready, self._closing = asyncio.Event(), asyncio.Event()
        self._task = asyncio.create_task(self._hold())
        await self._ready.wait()

    async def _hold(self):
        from mcp import Client
        try:
            async with Client(self.params) as c:
                self.client = c
                listed = await c.list_tools()
                self.tools = [{"type": "function", "function": {
                    "name": t.name, "description": t.description or "",
                    "parameters": getattr(t, "inputSchema", None) or getattr(t, "input_schema", None) or {}}}
                    for t in listed.tools]
                self._ready.set()
                await self._closing.wait()
        except Exception as e:  # noqa: BLE001
            self._error = f"{type(e).__name__}: {e}"
            self._ready.set()

    def call(self, name: str, arguments: dict, timeout: float = 200.0) -> dict:
        """Runs one tool; returns its JSON result, or {"error": ...}."""
        fut = asyncio.run_coroutine_threadsafe(
            self.client.call_tool(name, arguments, read_timeout_seconds=timeout), self.loop)
        r = fut.result(timeout + 10)
        text = "".join(getattr(b, "text", "") for b in r.content)
        if getattr(r, "is_error", False):
            return {"error": text}
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"result": text}

    def close(self):
        if self.loop.is_running():
            self.loop.call_soon_threadsafe(self._closing.set)
            try:
                asyncio.run_coroutine_threadsafe(asyncio.wait_for(self._task, 10), self.loop).result(12)
            except Exception:  # noqa: BLE001
                pass
            self.loop.call_soon_threadsafe(self.loop.stop)


@dataclass
class TurnResult:
    text: str
    calls: list = field(default_factory=list)       # [(name, arguments, result)]
    seconds: float = 0.0
    messages: list = field(default_factory=list)    # this turn's tool calls, tool results and answer, for history


def first_calls(lm, conversation: list[dict], client: BoardClient, max_new_tokens: int = 256):
    """One generation with the tools offered: (raw text, parsed calls). Used by the tests."""
    r = lm.generate(conversation, mode="text", tools=client.tools, max_new_tokens=max_new_tokens)
    return r.text, parse_tool_calls(r.text)


def run_turn(lm, history: list[dict], client: BoardClient, on_call=None, max_rounds: int = 3) -> TurnResult:
    """LFM3 answers the latest user turn, calling board tools as it decides.

    on_call(name, arguments) is told before each tool runs (for a status line). The caller should add
    result.messages to its history: the tool calls and results must stay in the conversation, or on the
    next turn LFM3 copies an earlier answer without calling the tool (found 26 Nov in the app).
    """
    import time
    t0 = time.perf_counter()
    conv = [{"role": "system", "content": SYSTEM}] + list(history)
    start = len(conv)
    done = []
    text = ""
    for _ in range(max_rounds):
        raw, calls = first_calls(lm, conv, client)
        text = strip_tool_calls(raw)
        if not calls:
            break
        results = []
        for c in calls:
            name, args = c["function"]["name"], c["function"]["arguments"]
            if on_call:
                on_call(name, args)
            try:
                res = client.call(name, args)
            except Exception as e:  # noqa: BLE001
                res = {"error": f"{type(e).__name__}: {e}"}
            results.append(compact(res))
            done.append((name, args, res))
        conv += [{"role": "assistant", "tool_calls": calls},           # as in the model card
                 {"role": "tool", "content": json.dumps(results if len(results) > 1 else results[0])}]
    else:
        raw, _ = first_calls(lm, conv, client)     # out of rounds: one last answer
        text = strip_tool_calls(raw)
    messages = conv[start:] + [{"role": "assistant", "content": text}]
    return TurnResult(text=text, calls=done, seconds=time.perf_counter() - t0, messages=messages)
