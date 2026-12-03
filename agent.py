"""
The GeoMeta agent loop (step 5).

    from agent import GeoMetaAgent, make_groq_llm
    agent = GeoMetaAgent(make_groq_llm(), build_registry(ctx))
    result = agent.run("Monthly sea surface temperature for the Mediterranean, "
                       "2010-2020, under 500 MB")
    print(result.answer)

Design
------
* The loop is explicit (about 60 lines) instead of a LangChain agent executor, so
  every step is visible, logged and countable for the evaluation chapter.
* LangChain is used for what it is good at: one interface over chat models.
  `llm` can be any chat model with tool calling (ChatGroq, ChatAnthropic,
  ChatOllama, ...); nothing else in this file changes.
* The LLM decides WHICH tool to call and WITH WHAT arguments. Code enforces the
  rules that must not depend on model behaviour:
    - step cap, with a forced wrap-up answer when it is hit;
    - malformed tool calls are bounced back to the model, not crashes;
    - an identical repeated call gets a note that nothing will change;
    - the agent cannot finish with a subset it never verified.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable

from langchain_core.messages import (AIMessage, BaseMessage, HumanMessage,
                                     SystemMessage, ToolMessage)

from agent_tools import ToolRegistry, to_text

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_OLLAMA_MODEL = "llama3.1:8b"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """You are the GeoMeta agent. You help users find environmental datasets in a catalog of NetCDF and Zarr files and extract exactly the subset they need. Today is {today}.

Work in this order:
1. Understand the request: topic or variable, region, time period, and any size limit. 
Turn place names into an approximate bounding box (degrees; longitudes are east, west edge first; use lon_min > lon_max when the region crosses the antimeridian). For a city or other small place use a box about 1 degree wide around it, because gridded data may have no point inside a smaller box. 
For a relative period ("the last 5 years", "last month"), call resolve_time_range:
it needs today's date and arithmetic. For any explicit period, write the dates yourself
as ISO dates (YYYY-MM-DD) and do not call the tool: a whole calendar year such as 2019 is
2019-01-01 to 2019-12-31, a single day is start = end = that date, and "from X to Y" is
used as given. Do not do date arithmetic yourself (offsets from today, "30 days before",
month lengths, "end of the month").
2. Call search_catalog. Put only the topic in `query`; pass the region as `bbox`, the period as `time` and the file type as `format`. These are separate top-level arguments of the tool, not a `filters` object. If the search works but returns nothing, relax them one at a time (for example drop the period, then the region) and tell the user what you relaxed.
3. If search_catalog returns 2 or more candidates, call compare_datasets on the best 2 to 4 with the same variable, bbox and time. Use its `recommended` dataset unless a flag contradicts the task, and say why. If `recommended` is null, tell the user nothing fits; do not extract a poor match. With a single candidate, call get_dataset instead. Compare: coverage of the requested region and period, the right variable (name, units), grid spacing, NaN fraction, and any flags. Prefer full coverage over partial coverage.
4. Call estimate_subset_size before extracting. If the result exceeds the limit, narrow the request or add a stride, following the hints, and tell the user what you reduced.
5. Call subset_dataset with EXACTLY the arguments you passed to estimate_subset_size (same variables, bbox, time and stride), then ALWAYS call verify_subset. If verified is false, do not present the subset as a result: read the issues, then try different bounds or another candidate.
6. Give a final answer: the dataset you chose and why; what was extracted (variables, region, period, shape, size, subset_id and output path); caveats (partial coverage, reductions, warnings); alternatives you considered.

Rules:
- Use only dataset_ids, variable names and values that tool results returned. Never invent them.
- An error (ok: false) is not an empty result. Fix the arguments as the message says and call the tool again.
- Tool errors tell you what to fix. Read error.message and error.details and adapt. Do not repeat a call that already failed with the same arguments.
- If the request lacks something you cannot reasonably assume (for example no variable or topic at all), reply with one short clarifying question instead of calling tools.
- If no suitable dataset exists, say so plainly and explain what you tried. Do not extract a poor match without telling the user.
- Report only what tool results say. If you did not call subset_dataset and verify_subset, do not claim that a subset exists or was verified, and never write placeholders such as "(generated by the system)". The subset_id, output path, shape and size must be copied from the subset_dataset result, not from your estimate.
- Never overrule compare_datasets on grid or coverage without saying so.
- Error `source_unavailable` means the data server is down or rate-limiting. Retrying now will not help: do not repeat the call, and do not switch to a worse dataset. Tell the user what you were going to extract and that they should retry later.
- Be concise. The final answer is a normal message without a tool call."""

MALFORMED_NUDGE = ("Your last tool call was malformed and was not executed. Call the tool "
                   "again with valid JSON arguments that match its schema.")
TEXT_CALL_NUDGE = ("That tool call was written as plain text, so it was NOT executed. Use the "
                   "tool-calling interface to call the tool.")
NO_TOOL_NUDGE = ("You answered without using any tool. Do not answer from memory: search the "
                 "catalog first, or ask one short clarifying question if the request is unclear.")
NO_EXTRACT_NUDGE = ("You checked the size of a subset but never extracted it, so no subset exists "
                    "yet. Call subset_dataset, then verify_subset. If you decided not to extract, "
                    "say so plainly and explain why; do not describe results you do not have.")
REPEAT_NOTE = ("You already made this exact call and the result will not change. Choose a "
               "different action or give your final answer.")
WRAPUP_PROMPT = ("The step limit has been reached. Without calling any tool, summarise what "
                 "you did, what you found, and what is still missing.")


# --------------------------------------------------------------------------
# Result
# --------------------------------------------------------------------------
def _text(content: Any) -> str:
    """Message content as plain text (handles providers that return blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return "" if content is None else str(content)


def messages_to_dicts(messages: list[BaseMessage]) -> list[dict]:
    out = []
    for m in messages:
        d: dict[str, Any] = {"role": m.type, "content": _text(m.content)}
        if getattr(m, "tool_calls", None):
            d["tool_calls"] = [{"name": t["name"], "args": t["args"]} for t in m.tool_calls]
        if m.type == "tool":
            d["name"] = getattr(m, "name", None)
        out.append(d)
    return out


@dataclass
class AgentResult:
    answer: str
    stop_reason: str                    # "final_answer" | "max_steps" | "llm_error"
    steps: int                          # loop iterations (LLM calls attempted)
    tool_calls: list[dict]              # {"step","name","arguments","ok","error_code"}
    subsets: list[dict]                 # {"subset_id","verified","output_path","shape","output_bytes","arguments"}
    usage: dict                         # {"input_tokens","output_tokens"} when reported
    elapsed_s: float
    messages: list[BaseMessage] = field(repr=False, default_factory=list)
    error: str | None = None
    format_errors: int = 0              # malformed / text-form tool calls the model produced
    llm_calls: list[dict] = field(default_factory=list)   # {"step","seconds","input_tokens","output_tokens","retries","retry_wait_seconds"}

    @property
    def llm_seconds(self) -> float:
        return sum(c["seconds"] for c in self.llm_calls)

    @property
    def retry_wait_seconds(self) -> float:
        """Time the SDK spent waiting to retry (rate limits / server errors), inside llm_seconds."""
        return sum(c.get("retry_wait_seconds", 0) for c in self.llm_calls)

    @property
    def ok(self) -> bool:
        return self.stop_reason == "final_answer"

    @property
    def outcome(self) -> str:
        """What was actually delivered, independent of what the answer text claims:
        "delivered" (a subset passed verification), "unverified" (a subset exists but
        was not verified or failed verification), "source_unavailable" (nothing extracted
        because the data server refused or dropped the connection: not the agent's fault,
        so evaluation should not count it as a failure) or "no_subset"."""
        if any(x["verified"] is True for x in self.subsets):
            return "delivered"
        if self.subsets:
            return "unverified"
        if any(c.get("error_code") == "source_unavailable" for c in self.tool_calls):
            return "source_unavailable"
        return "no_subset"

    def to_dict(self) -> dict:
        return {"answer": self.answer, "stop_reason": self.stop_reason,
                "outcome": self.outcome, "steps": self.steps,
                "tool_calls": self.tool_calls, "subsets": self.subsets, "usage": self.usage,
                "elapsed_s": round(self.elapsed_s, 2), "error": self.error,
                "format_errors": self.format_errors, "llm_calls": self.llm_calls,
                "llm_seconds": round(self.llm_seconds, 2),
                "retry_wait_seconds": round(self.retry_wait_seconds, 2),
                "trace": messages_to_dicts(self.messages)}


# --------------------------------------------------------------------------
# Retry attribution
# --------------------------------------------------------------------------
class _RetryWatcher(logging.Handler):
    """Collects the "Retrying request to ... in N seconds" lines that the Groq and OpenAI
    SDKs log (at INFO) when they wait on a rate limit or a server error, so a slow model
    call can be attributed to waiting instead of guessed at."""

    SDK_LOGGERS = ("groq._base_client", "openai._base_client")

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.waits: list[float] = []
        self._loggers = [logging.getLogger(n) for n in self.SDK_LOGGERS]
        self._old_levels = [lg.level for lg in self._loggers]

    def attach(self) -> None:
        for lg in self._loggers:
            lg.addHandler(self)
            if lg.getEffectiveLevel() > logging.INFO:
                lg.setLevel(logging.INFO)

    def detach(self) -> None:
        for lg, level in zip(self._loggers, self._old_levels):
            lg.removeHandler(self)
            lg.setLevel(level)

    def emit(self, record: logging.LogRecord) -> None:
        m = re.search(r"Retrying request to .* in ([\d.]+) seconds", record.getMessage())
        if m:
            self.waits.append(float(m.group(1)))


# --------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------
class GeoMetaAgent:
    def __init__(self, llm: Any, registry: ToolRegistry, *, max_steps: int = 15,
                 system_prompt: str = SYSTEM_PROMPT, max_result_chars: int = 6000,
                 on_event: Callable[[dict], None] | None = None):
        self.llm = llm
        self.registry = registry
        self.max_steps = max_steps
        self.system_prompt = system_prompt
        self.max_result_chars = max_result_chars
        self.on_event = on_event or (lambda e: None)

    def run(self, task: str) -> AgentResult:
        watcher = _RetryWatcher()
        watcher.attach()
        try:
            return self._run(task, watcher)
        finally:
            watcher.detach()
            close = getattr(self.registry.ctx, "close", None)
            if close:
                close()          # release shared remote dataset handles

    def _run(self, task: str, watcher: _RetryWatcher) -> AgentResult:
        t0 = time.perf_counter()
        today = (self.registry.ctx.today or date.today()).isoformat()
        messages: list[BaseMessage] = [
            SystemMessage(self.system_prompt.replace("{today}", today)),
            HumanMessage(task),
        ]
        tools = self.registry.ollama_tools()  # OpenAI-style dicts: accepted by bind_tools
        llm = self.llm.bind_tools(tools)

        calls: list[dict] = []
        usage = {"input_tokens": 0, "output_tokens": 0}
        seen: dict[str, int] = {}
        created: list[str] = []
        verified: dict[str, bool] = {}
        details: dict[str, dict] = {}
        llm_calls: list[dict] = []
        format_errors = unverified_nudges = no_tool_nudges = extract_nudges = 0
        estimated_ok = extract_attempted = False
        tool_names = set(self.registry.names)
        step = 0

        def finish(reason: str, answer: str = "", error: str | None = None) -> AgentResult:
            return AgentResult(
                answer=answer, stop_reason=reason, steps=step, tool_calls=calls,
                subsets=[{"subset_id": s, "verified": verified.get(s), **details.get(s, {})}
                         for s in created],
                usage=usage, elapsed_s=time.perf_counter() - t0, messages=messages,
                error=error, format_errors=format_errors, llm_calls=llm_calls)

        def bounce(nudge: str, kind: str) -> None:
            nonlocal format_errors
            format_errors += 1
            messages.append(HumanMessage(nudge))
            self.on_event({"type": kind, "step": step})

        for step in range(1, self.max_steps + 1):
            # ---- ask the model ------------------------------------------------
            t_call = time.perf_counter()
            waits_before = len(watcher.waits)
            try:
                ai: AIMessage = llm.invoke(messages)
            except Exception as e:  # noqa: BLE001
                if _is_malformed_tool_call(e) and format_errors < 2:
                    bounce(MALFORMED_NUDGE, "malformed_tool_call")
                    continue
                return finish("llm_error", error=f"{type(e).__name__}: {e}")

            um = getattr(ai, "usage_metadata", None) or {}
            usage["input_tokens"] += um.get("input_tokens", 0)
            usage["output_tokens"] += um.get("output_tokens", 0)
            waited = watcher.waits[waits_before:]
            llm_calls.append({"step": step, "seconds": round(time.perf_counter() - t_call, 2),
                              "input_tokens": um.get("input_tokens", 0),
                              "output_tokens": um.get("output_tokens", 0),
                              "retries": len(waited), "retry_wait_seconds": round(sum(waited), 2)})
            messages.append(ai)
            text = _text(ai.content)
            if text.strip() and ai.tool_calls:
                self.on_event({"type": "thought", "step": step, "text": text})

            # ---- no tool call: a final answer, if the rules allow it ---------
            if not ai.tool_calls:
                if getattr(ai, "invalid_tool_calls", None) and format_errors < 2:
                    bounce(MALFORMED_NUDGE, "malformed_tool_call")
                    continue
                if _looks_like_text_tool_call(text, tool_names) and format_errors < 2:
                    bounce(TEXT_CALL_NUDGE, "text_tool_call")
                    continue
                if not calls and not text.rstrip().endswith("?") and no_tool_nudges < 1:
                    no_tool_nudges += 1                      # answering from memory
                    messages.append(HumanMessage(NO_TOOL_NUDGE))
                    self.on_event({"type": "no_tool_nudge", "step": step})
                    continue
                if estimated_ok and not created and not extract_attempted and extract_nudges < 2:
                    extract_nudges += 1                      # stopped after the size check
                    messages.append(HumanMessage(NO_EXTRACT_NUDGE))
                    self.on_event({"type": "extract_nudge", "step": step})
                    continue
                pending = [s for s in created if s not in verified]
                if pending and unverified_nudges < 2:
                    unverified_nudges += 1
                    messages.append(HumanMessage(
                        f"You extracted {pending} but did not call verify_subset on it. "
                        "Verify it before giving your answer."))
                    self.on_event({"type": "verify_nudge", "step": step, "subsets": pending})
                    continue
                return finish("final_answer", answer=text)

            # ---- execute the tool calls ------------------------------------
            for i, tc in enumerate(ai.tool_calls):
                name, args = tc["name"], tc.get("args") or {}
                call_id = tc.get("id") or f"call_{step}_{i}"
                key = name + json.dumps(args, sort_keys=True, default=str)
                seen[key] = seen.get(key, 0) + 1

                result = self.registry.call(name, args)
                if seen[key] > 1:
                    result = {**result, "note": REPEAT_NOTE}
                if name == "estimate_subset_size" and result.get("ok") and result.get("within_limit"):
                    estimated_ok = True
                if name == "subset_dataset":
                    extract_attempted = True     # even a failed attempt: the agent did try
                if name == "subset_dataset" and result.get("ok"):
                    created.append(result["subset_id"])
                    details[result["subset_id"]] = {   # facts from the tool, not the model
                        "output_path": result.get("output_path"), "shape": result.get("shape"),
                        "output_bytes": result.get("output_bytes"), "arguments": args,
                        "extent": result.get("extent"), "warnings": result.get("warnings", [])}
                if name == "verify_subset" and result.get("ok"):
                    verified[result["subset_id"]] = bool(result["verified"])

                code = (result.get("error") or {}).get("code")
                calls.append({"step": step, "name": name, "arguments": args,
                              "ok": bool(result.get("ok")), "error_code": code})
                self.on_event({"type": "tool_call", **calls[-1]})
                messages.append(ToolMessage(content=to_text(result, self.max_result_chars),
                                            tool_call_id=call_id, name=name))

        # ---- step limit: ask for a summary instead of returning nothing -------
        answer, error = self._wrap_up(messages, tools)
        return finish("max_steps", answer=answer, error=error)

    def _wrap_up(self, messages: list[BaseMessage], tools: list[dict]) -> tuple[str, str | None]:
        """Force a plain-text summary. tool_choice="none" is honoured by Groq but
        silently ignored by ChatOllama, so a reply that still contains tool calls (or
        no text) is discarded and the model is asked again with no tools bound."""
        messages.append(HumanMessage(WRAPUP_PROMPT))
        last_error = "wrap-up produced no text"
        for model in (self.llm.bind_tools(tools, tool_choice="none"), self.llm):
            try:
                ai = model.invoke(messages)
            except Exception as e:  # noqa: BLE001
                last_error = f"wrap-up failed: {type(e).__name__}: {e}"
                continue
            if not ai.tool_calls and _text(ai.content).strip():
                messages.append(ai)
                return _text(ai.content), None
        return "", last_error


_TEXT_CALL_NAME = re.compile(r'"name"\s*:\s*"([\w.-]+)"')


def _looks_like_text_tool_call(text: str, tool_names: set[str]) -> bool:
    """Small local models often print the call instead of using the tool channel,
    sometimes after a sentence of prose and sometimes as invalid JSON."""
    if "<tool_call>" in text or "<function=" in text:
        return True
    names = set(_TEXT_CALL_NAME.findall(text))
    return bool(names & tool_names) and any(k in text for k in ('"parameters"', '"arguments"', '"args"'))


def _is_malformed_tool_call(e: Exception) -> bool:
    """Groq returns HTTP 400 `tool_use_failed` when the model emits an invalid call."""
    msg = str(e).lower()
    return "tool_use_failed" in msg or "failed to call a function" in msg


# --------------------------------------------------------------------------
# LLM factory
# --------------------------------------------------------------------------
def make_groq_llm(model: str | None = None, temperature: float = 0.0, **kwargs: Any):
    """ChatGroq configured from the environment (.env is loaded automatically).

    GROQ_API_KEY            required
    GROQ_MODEL              model id (default: openai/gpt-oss-120b). Groq retires model
                            ids regularly: check console.groq.com/docs/deprecations
    GROQ_REASONING_EFFORT   optional (low | medium | high); reasoning models only
    """
    from dotenv import load_dotenv
    load_dotenv()
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is not set. Put it in a .env file next to run_agent.py.")
    from langchain_groq import ChatGroq

    if os.getenv("GROQ_REASONING_EFFORT") and "reasoning_effort" not in kwargs:
        kwargs["reasoning_effort"] = os.environ["GROQ_REASONING_EFFORT"]
    return ChatGroq(model=model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
                    temperature=temperature, max_retries=3, **kwargs)


def make_openai_llm(model: str | None = None, temperature: float = 0.0, **kwargs: Any):
    """ChatOpenAI configured from the environment (.env is loaded automatically).

    OPENAI_API_KEY    required
    OPENAI_MODEL      model id (default: gpt-4o-mini). Must support tool calling.
    OPENAI_BASE_URL   optional: Azure, a proxy, or any OpenAI-compatible server.
    Some reasoning models reject temperature != 1: pass temperature=1 for those.
    """
    from dotenv import load_dotenv
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set. Put it in a .env file next to run_agent.py.")
    from langchain_openai import ChatOpenAI

    if os.getenv("OPENAI_BASE_URL") and "base_url" not in kwargs:
        kwargs["base_url"] = os.environ["OPENAI_BASE_URL"]
    return ChatOpenAI(model=model or os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
                      temperature=temperature, max_retries=3, **kwargs)


def make_ollama_llm(model: str | None = None, temperature: float = 0.0,
                    num_ctx: int | None = None, **kwargs: Any):
    """ChatOllama configured from the environment (.env is loaded automatically).

    OLLAMA_MODEL       model tag (default: llama3.1:8b). Must support tool calling.
    OLLAMA_HOST        server URL (default: http://localhost:11434)
    OLLAMA_NUM_CTX     context window in tokens (default: 16384). IMPORTANT: Ollama's own
                       default is small, and a prompt that does not fit is silently
                       truncated, which makes the model lose its instructions and tools.
    OLLAMA_KEEP_ALIVE  how long the model stays loaded between calls (default: 30m)
    """
    from dotenv import load_dotenv
    load_dotenv()
    from langchain_ollama import ChatOllama

    if os.getenv("OLLAMA_HOST") and "base_url" not in kwargs:
        kwargs["base_url"] = os.environ["OLLAMA_HOST"]
    return ChatOllama(model=model or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
                      temperature=temperature,
                      num_ctx=num_ctx or int(os.getenv("OLLAMA_NUM_CTX", "16384")),
                      keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "30m"), **kwargs)


def make_llm(backend: str | None = None, model: str | None = None, **kwargs: Any):
    """Pick the backend: LLM_BACKEND env var or argument ("ollama" | "groq" | "openai")."""
    from dotenv import load_dotenv
    load_dotenv()
    backend = (backend or os.getenv("LLM_BACKEND", "ollama")).lower()
    if backend == "ollama":
        return make_ollama_llm(model=model, **kwargs)
    if backend == "groq":
        return make_groq_llm(model=model, **kwargs)
    if backend == "openai":
        return make_openai_llm(model=model, **kwargs)
    raise ValueError(f"Unknown LLM backend '{backend}' (use 'ollama', 'groq' or 'openai').")


def model_name(llm: Any) -> str | None:
    return getattr(llm, "model_name", None) or getattr(llm, "model", None)
