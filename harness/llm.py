"""Model adapters behind one tiny interface:  complete(system, messages, tools) -> LLMResponse

Three implementations (build them from environment/.env with harness.config.make_llm()):
- MockLLM: deterministic, rule-based "policy" so the whole harness (loop, context, memory,
  skills, orchestration) is testable offline and evals are reproducible. It is NOT a model:
  it exercises the harness, it does not measure model quality. Run the same eval suite against
  AnthropicLLM to measure the real thing.
- OpenAICompatLLM: any OpenAI chat-completions server (vLLM, Ollama /v1, LM Studio, OpenAI...).
  Pure stdlib (urllib), so no SDK dependency.
- AnthropicLLM: thin adapter for the Anthropic Messages API (requires `uv sync --extra anthropic`;
  untested here).
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Protocol

from .tokens import count_tokens
from .tools import ToolSpec
from .core import LLMResponse, Message, SystemPrompt, ToolCall


class LLM(Protocol):
    """The only thing the harness knows about a model. Implement this one method to add a provider.

    complete(system, messages, tools) -> LLMResponse(text, tool_calls, input_tokens, output_tokens)
    force_text=True means "the step budget is spent: answer in text, do not call tools".
    """

    def complete(self, system: SystemPrompt, messages: list[Message], tools: list[ToolSpec], force_text: bool = False) -> LLMResponse: ...


# ============================================================================ Anthropic
class AnthropicLLM:
    """Adapter for the Anthropic Messages API (via the `anthropic` SDK, imported lazily)."""

    def __init__(self, model: str | None = None, max_tokens: int = 1024, api_key: str | None = None, base_url: str | None = None):
        import anthropic  # imported lazily so the harness works without the SDK

        # client: SDK handle (built from the non-empty api_key/base_url only, else the SDK reads ANTHROPIC_API_KEY).
        self.client = anthropic.Anthropic(**{k: v for k, v in (("api_key", api_key), ("base_url", base_url)) if v})
        # model: e.g. "claude-sonnet-5-5";  max_tokens: generation cap per call, e.g. 1024.
        self.model = model or "claude-sonnet-5-5"
        self.max_tokens = max_tokens

    @staticmethod
    def _convert(messages: list[Message]) -> list[dict]:
        """Harness messages -> Anthropic format. Notable differences from OpenAI:
        tool calls are `tool_use` content blocks on the assistant message, and tool RESULTS are
        `tool_result` blocks inside a USER message. All results answering one assistant turn must
        share a single user message, hence the merge below.
        """
        out: list[dict] = []
        for m in messages:
            if m.role == "user":
                out.append({"role": "user", "content": m.content})
            elif m.role == "assistant":
                blocks = ([{"type": "text", "text": m.content}] if m.content else []) + [
                    {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.args} for tc in m.tool_calls]
                out.append({"role": "assistant", "content": blocks or m.content})
            else:  # role == "tool"; consecutive tool results must be merged into ONE user message
                block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
        return out

    def complete(self, system, messages, tools, force_text=False):
        """One Messages API call. The stable prompt gets `cache_control` so it is cached across turns;
        the dynamic part follows it uncached (see SystemPrompt)."""
        # cache_control marks the end of the stable prefix -> cached across turns.
        sys_blocks = [{"type": "text", "text": system.stable, "cache_control": {"type": "ephemeral"}}]
        if system.dynamic:
            sys_blocks.append({"type": "text", "text": system.dynamic})
        kwargs = dict(model=self.model, max_tokens=self.max_tokens, system=sys_blocks, messages=self._convert(messages))
        if tools:
            kwargs["tools"] = [t.schema() for t in tools]
            if force_text:  # step budget exhausted: demand a final answer, no more tool calls
                kwargs["tool_choice"] = {"type": "none"}
        r = self.client.messages.create(**kwargs)
        text = "".join(b.text for b in r.content if b.type == "text")
        calls = [ToolCall(b.name, dict(b.input), b.id) for b in r.content if b.type == "tool_use"]
        return LLMResponse(text, calls, r.usage.input_tokens, r.usage.output_tokens)


# ============================================================================ OpenAI-compatible
class LLMError(RuntimeError):
    """Transport/protocol failure talking to the model server (message includes the server's reply)."""


# Matches Gemma-style "<|channel>thought ... <channel|>" and DeepSeek/Qwen-style "<think>...</think>" blocks.
# re.S lets "." span newlines because reasoning is multi-line; non-greedy stops at the FIRST closing marker.
_REASONING = re.compile(r"<\|channel\|?>.*?<channel\|>|<think>.*?</think>", re.S)


def strip_reasoning(text: str) -> str:
    """Drop chain-of-thought markers some models (Gemma, Qwen, DeepSeek) emit inline in `content`.

    strip_reasoning("<|channel>thought\nuser wants X<channel|>The answer is 4.") -> "The answer is 4."
    """
    return _REASONING.sub("", text).strip()


class OpenAICompatLLM:
    """POST {endpoint}/chat/completions with function-calling tools. Stdlib only.

    Server requirements: for tool use, vLLM must be started with --enable-auto-tool-choice and a
    --tool-call-parser matching the model; Ollama needs a tool-capable model. Without that the
    model answers in plain text and the agent simply never calls tools.
    """

    # HTTP statuses worth retrying (class attribute, shared by all instances). 408 timeout, 429 rate limited,
    # 5xx server trouble. Everything else (400 bad request, 401 key, 404 model) is our bug, so fail fast.
    RETRY_STATUS = {408, 429, 500, 502, 503, 504}

    def __init__(self, endpoint: str, model: str, api_key: str = "dummy", max_tokens: int = 1024,
                 temperature: float = 0.0, timeout: float = 120.0, retries: int = 2):
        """endpoint: base URL INCLUDING /v1, e.g. "http://host:8000/v1". `timeout` is per HTTP request."""
        # url: full request URL; rstrip avoids "//" when the endpoint ends in "/".
        # e.g. "http://10.159.195.28:8000/v1/" -> "http://10.159.195.28:8000/v1/chat/completions"
        self.url = endpoint.rstrip("/") + "/chat/completions"
        # model: name sent in every request, e.g. "gemma-4-31B-it";  api_key: sent as "Authorization: Bearer <key>";
        # max_tokens: generation cap per call, e.g. 1024.
        self.model, self.api_key, self.max_tokens = model, api_key, max_tokens
        # temperature: e.g. 0.0;  timeout: seconds per HTTP request, e.g. 120;  retries: EXTRA attempts after the first, e.g. 2 = 3 tries total.
        self.temperature, self.timeout, self.retries = temperature, timeout, retries

    @staticmethod
    def _convert(system: SystemPrompt, messages: list[Message]) -> list[dict]:
        """Harness messages -> OpenAI chat format.

          Message("assistant", "", tool_calls=[ToolCall("calculator", {"expression": "1+1"}, id="a1")])
            -> {"role": "assistant", "content": None, "tool_calls": [{"id": "a1", "type": "function",
                "function": {"name": "calculator", "arguments": "{\"expression\": \"1+1\"}"}}]}
          Message("tool", "2", tool_call_id="a1")  -> {"role": "tool", "tool_call_id": "a1", "content": "2"}

        `arguments` is a JSON STRING here (Anthropic uses an object). The system prompt is one message:
        there is no cache-control in this protocol (vLLM's prefix caching is automatic server-side).
        """
        out: list[dict] = [{"role": "system", "content": system.text}]
        for m in messages:
            if m.role == "assistant" and m.tool_calls:
                out.append({"role": "assistant", "content": m.content or None, "tool_calls": [
                    {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": json.dumps(tc.args)}}
                    for tc in m.tool_calls]})
            elif m.role == "tool":
                out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
            else:
                out.append({"role": m.role, "content": m.content})
        return out

    def _post(self, payload: dict) -> dict:
        """POST the payload and return parsed JSON. Retries 408/429/5xx and network errors with
        exponential backoff (1.5s, 3s); other HTTP errors raise LLMError immediately, including the
        server's message, which usually says exactly what is wrong (e.g. tool calling not enabled)."""
        req = urllib.request.Request(self.url, json.dumps(payload).encode(), {
            "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")[:500]
                if e.code in self.RETRY_STATUS and attempt < self.retries:
                    # Exponential backoff: wait 1.5 * 2**attempt seconds -> 1.5 s after the 1st failure, 3 s after
                    # the 2nd. Doubling gives an overloaded server room to recover instead of hammering it.
                    time.sleep(1.5 * 2 ** attempt)
                    continue
                raise LLMError(f"HTTP {e.code} from {self.url}: {body}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < self.retries:
                    time.sleep(1.5 * 2 ** attempt)  # same backoff schedule as above
                    continue
                raise LLMError(f"cannot reach {self.url}: {getattr(e, 'reason', e)}") from None
        raise AssertionError("unreachable")

    def complete(self, system, messages, tools, force_text=False):
        """One chat-completions call. Tool schemas are sent as {"type":"function","function":{...}}.
        With force_text the tools are omitted entirely (the portable way to forbid tool calls), and any
        tool calls in the reply are ignored."""
        payload = {"model": self.model, "messages": self._convert(system, messages), "max_tokens": self.max_tokens,
                   "temperature": self.temperature}
        if tools and not force_text:  # step budget exhausted -> omit tools to demand a final answer
            payload["tools"] = [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
                                for t in tools]
        data = self._post(payload)
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError):
            raise LLMError(f"unexpected response: {str(data)[:300]}") from None
        calls = []
        for tc in (msg.get("tool_calls") or []) if not force_text else []:
            fn = tc.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
                if not isinstance(args, dict):  # valid JSON but not an object, e.g. "[1,2]"
                    raise ValueError
            except ValueError:  # surfaces to the model as "missing required argument", which it can fix
                args = {"_invalid_json": str(fn.get("arguments"))[:200]}
            # Some servers omit the call id; generate one so the tool result can still be paired with it.
            calls.append(ToolCall(fn.get("name", ""), args, tc.get("id") or ToolCall("", {}).id))
        text = msg.get("content") or ""
        if isinstance(text, list):  # some servers return content parts
            text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
        u = data.get("usage") or {}  # usage can be absent; fall back to the heuristic so reports stay populated
        tin = u.get("prompt_tokens") or sum(count_tokens(m.get("content") or "") for m in payload["messages"])
        return LLMResponse(strip_reasoning(text), calls, tin, u.get("completion_tokens") or count_tokens(text))


# ================================================================================ Mock
# A run of characters that can appear in an arithmetic expression: digits, dot, parentheses, whitespace and + - * / % ^.
# findall() returns every such run; _math_expr keeps those containing a digit AND an operator, then takes the longest.
_MATH = re.compile(r"[\d\.\(\)\s\+\-\*/%\^]+")


def _math_expr(text: str) -> str | None:
    """Longest arithmetic-looking span in free text, or None.
    _math_expr("What is (12.5 * 8) + 20?") -> "(12.5 * 8) + 20";  _math_expr("hello 2024") -> None
    (a candidate needs a digit AND an operator, so a bare year or phone number is ignored)."""
    cands = [c.strip() for c in _MATH.findall(text) if re.search(r"\d", c) and re.search(r"[\+\-\*/\^]", c)]
    return max(cands, key=len) if cands else None


class MockLLM:
    """Deterministic policy: derive an intent from the latest user message, execute its plan one
    wave of tool calls at a time, then compose a final answer from the tool results."""

    def complete(self, system: SystemPrompt, messages: list[Message], tools: list[ToolSpec], force_text: bool = False) -> LLMResponse:
        """Stateless: re-derives its position from the messages each call (like a real model must).

        Latest user message -> plan (waves of tool calls) -> if a wave hasn't been executed yet, request
        it; otherwise write the final answer from the tool results. Token counts are heuristic estimates.
        """
        names = {t.name for t in tools}
        # Find the latest user message; everything after it belongs to THIS turn (tool calls and results so far).
        idx = max(i for i, m in enumerate(messages) if m.role == "user")
        user, since = messages[idx].content, messages[idx + 1 :]
        # `done` = (tool, args) pairs already requested this turn, used to decide which wave is next.
        done = [(tc.name, tuple(sorted(tc.args.items()))) for m in since if m.role == "assistant" for tc in m.tool_calls]
        results = [m for m in since if m.role == "tool"]
        sys = system.text
        waves = self._plan(user, sys, names) if tools and not force_text else []
        # A plan is a list of "waves" (parallel tool-call batches). Emit the first wave not yet executed;
        # when all are done, fall through and compose the final answer from the results.
        for wave in waves:
            if not all((n, tuple(sorted(a.items()))) in done for n, a in wave):
                calls = [ToolCall(n, a) for n, a in wave]
                return LLMResponse("", calls, count_tokens(sys + user), 20)
        text = self._final(user, sys, results)
        return LLMResponse(text, [], count_tokens(sys + user), count_tokens(text))

    # ---- planning -----------------------------------------------------------------------
    def _plan(self, u: str, sys: str, names: set[str]) -> list[list[tuple[str, dict]]]:
        """Intent -> plan, by regex. Returns waves of (tool, args).

        "What is the refund window?"        -> [[("search_kb", {"query": ...})]]
        "Compare refunds and rate limits"   -> [[("delegate", researcher/refunds), ("delegate", researcher/rate limits)]]
        "grew from 120 to 150, percent?"    -> [[load_skill], [percent_change]]   (skill first: the tool is gated)
        "Remember that my city is Paris"    -> [[("remember", {...})]]
        Order of the rules matters: more specific intents are tested before the generic question rule.
        """
        low = u.lower().strip()
        if "ROLE: researcher" in sys:  # we ARE a subagent: the role prompt tells us what to do
            return [[("search_kb", {"query": re.sub(r"^(find facts about|research)\s*", "", low)})]]
        if m := re.match(r"(?i)remember (?:that )?(.+)", u.strip()):
            return [[("remember", {"text": m.group(1).strip().rstrip(".")})]]
        if re.match(r"(what|which|who)(?:'s| is| are)\s+my\b", low):
            return []  # answered from <memory> if present
        if m := re.search(r"compare (.+?) and (.+?)[\?\.]?$", low):
            return [[("delegate", {"role": "researcher", "task": f"find facts about {x}"}) for x in m.groups()]]
        if (m := re.search(r"from (\d+(?:\.\d+)?) to (\d+(?:\.\d+)?)", low)) and re.search(r"growth|percent|change|%", low):
            old, new = float(m.group(1)), float(m.group(2))
            plan = []
            # Skill gating in action: only load the skill if the tool isn't visible yet and the skill isn't already in the prompt.
            if "load_skill" in names and "## Skill: data-analysis" not in sys:
                plan.append([("load_skill", {"name": "data-analysis"})])
            plan.append([("percent_change", {"old": old, "new": new})] if "percent_change" in names or plan
                        else [("calculator", {"expression": f"({new}-{old})/{old}*100"})])
            return plan
        if (expr := _math_expr(u)) and re.search(r"calculat|what is|compute|\d\s*[\+\-\*/]", low):
            return [[("calculator", {"expression": expr})]]
        if re.match(r"(what|how|when|which|who|does|do|is|are|can)\b", low):
            return [[("search_kb", {"query": u})]]
        return []

    # ---- answer composition -------------------------------------------------------------
    def _final(self, u: str, sys: str, results: list[Message]) -> str:
        """Compose the answer from tool results (or from <memory> when no tool was needed).
        Faithful on purpose: it only repeats what a tool returned, and says so when nothing was found."""
        if "ROLE: researcher" in sys:
            body = results[-1].content if results else "No relevant results found."
            return body.splitlines()[0] if body.strip() else "No relevant results found."
        if results:
            by = {r.name: r for r in results}
            if "delegate" in by:
                return "Here is the comparison:\n" + "\n".join(f"- {r.content}" for r in results if r.name == "delegate")
            if "remember" in by:
                return "Got it - I've saved that. " + by["remember"].content
            if "percent_change" in by:
                return f"The change is {by['percent_change'].content}."
            if "calculator" in by:
                r = by["calculator"]
                return f"The result is {r.content}." if not r.content.startswith("Error") else f"I couldn't compute that: {r.content}"
            if "search_kb" in by:
                c = by["search_kb"].content
                if c.startswith("No relevant"):
                    return "I couldn't find that in the knowledge base, so I won't guess."
                return "According to the knowledge base: " + c.splitlines()[0]
        # No tool results: maybe a question answerable from prefetched memory. Match only the REAL memory
        # block ("Known about..."): the rules text also mentions "<memory>", so a bare tag search would misfire.
        block = re.search(r"<memory>\nKnown about.*?</memory>", sys, re.S)  # the rules text also mentions "<memory>"
        mem = re.findall(r"^- (.+)$", block.group(0), re.M) if block else []
        from .retrieval import tokenize
        q = set(tokenize(u))
        mem = [m for m in mem if q & set(tokenize(m))]
        if re.match(r"(?i)(what|which|who)(?:'s| is| are)\s+my\b", u.strip()):
            return ("Based on what I remember: " + max(mem, key=lambda m: len(q & set(tokenize(m))))) if mem else "I don't have that saved yet."
        return "Noted."
