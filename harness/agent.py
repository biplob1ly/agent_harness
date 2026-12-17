"""The agent loop: build context -> call model -> run tools -> repeat until a final answer.

Engineering decisions (and the alternatives rejected)
- A plain while-loop over model/tool turns, not a graph framework. The model is the planner;
  the harness only enforces limits. Add explicit state machines later only where the workflow is
  genuinely fixed (e.g. approval flows).
- Hard limits everywhere: max_steps, per-tool timeout, duplicate-call detection. An agent without
  them is an unbounded cost/latency function. When the step budget runs out we still return an
  answer (force_text) instead of an error: partial progress beats a stack trace.
- Read-only tool calls in the same step run in parallel; anything with side effects runs
  sequentially, in order.
- Everything is traced (events list): you cannot improve or eval what you cannot see.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout
from dataclasses import dataclass, field

from .context import ContextBuilder
from .llm import LLM
from .memory import MemoryStore
from .tools import ToolRegistry, ToolResult
from .core import Message, Session, ToolCall, group_turns


@dataclass
class TurnResult:
    """Outcome of one user turn.

    stopped_reason: "final"      the model answered (also used after the step budget forced an answer)
                    "max_steps"  the model still wanted tools when the forced last call returned
                    "loop"       the duplicate-call guard fired
    events: the trace, a list of dicts with type "context" | "llm" | "tool"
            e.g. {"type": "tool", "name": "search_kb", "args": {...}, "is_error": False, "latency": 0.0, ...}
    """

    # Text shown to the user. e.g. "Annual plans can be refunded ... [refunds#1]."
    answer: str
    # Model calls made this turn (the forced-answer call counts). e.g. 2 = one tool round + the answer
    steps: int
    # Why the turn ended: "final" | "max_steps" | "loop" (see class docstring).
    stopped_reason: str
    # Trace: one dict per context build / model call / tool call, in order (see class docstring).
    events: list[dict] = field(default_factory=list)
    # Prompt tokens summed over every model call this turn (cost). e.g. 1465
    input_tokens: int = 0
    # Completion tokens summed over every model call this turn. e.g. 73
    output_tokens: int = 0

    @property
    def tool_names(self) -> list[str]:
        """Tools called this turn in order, e.g. ["load_skill", "percent_change"]; handy in evals."""
        return [e["name"] for e in self.events if e["type"] == "tool"]


class Agent:
    """One agent = a model + a tool registry + a context policy + limits. The lead agent and every
    subagent are instances of this same class, differing only in prompt, allowlist and budgets.

    allow      tool-name allowlist (None = all tools the session may see)
    max_steps  model calls allowed before an answer is forced
    approver   callable(ToolCall) -> bool for tools with needs_approval
    memory     if set, end_session() consolidates into it (subagents get None: no memory writes)
    """

    def __init__(self, llm: LLM, registry: ToolRegistry, context: ContextBuilder, name: str = "lead",
                 allow: set[str] | None = None, max_steps: int = 8, approver=None, memory: MemoryStore | None = None):
        # llm: model adapter, e.g. OpenAICompatLLM(...);  registry: all tools, e.g. build_default_tools(...);
        # context: prompt builder for this agent (lead and subagents each have their own).
        self.llm, self.registry, self.context = llm, registry, context
        # name: label in trace events, e.g. "lead" or "sub:researcher";  allow: tool allowlist, e.g. {"search_kb"} (None = all);
        # max_steps: model calls before an answer is forced, e.g. 8;  approver: callable(ToolCall)->bool for needs_approval tools;
        # memory: store written by end_session (None for subagents).
        self.name, self.allow, self.max_steps, self.approver, self.memory = name, allow, max_steps, approver, memory

    # ---------------------------------------------------------------- tool execution
    def _run_calls(self, calls: list[ToolCall], session: Session, visible) -> list[ToolResult]:
        """Execute one step's tool calls and return results in the SAME ORDER as `calls`.
        Parallel only if there are several calls and every one is read-only; otherwise sequential."""
        by_name = {t.name: t for t in visible}

        def run(c: ToolCall) -> ToolResult:  # runs inside a worker thread so a hung tool can be abandoned
            return self.registry.execute(c, session, visible, self.approver)

        def timeout_of(c: ToolCall) -> float:
            """Per-tool limit; unknown/hidden tools return instantly with an error, so any value works."""
            return by_name[c.name].timeout_s if c.name in by_name else 5.0

        parallel = len(calls) > 1 and all(c.name in by_name and by_name[c.name].read_only for c in calls)
        ex = ThreadPoolExecutor(max_workers=len(calls) if parallel else 1)
        try:
            if parallel:  # fan out, collect in ORIGINAL order (tool_results must match tool_calls)
                futs = [ex.submit(run, c) for c in calls]
                out = []
                for c, f in zip(calls, futs):
                    try:
                        out.append(f.result(timeout=timeout_of(c)))
                    except FutTimeout:
                        out.append(ToolResult(f"Error: tool '{c.name}' timed out", True))
                return out
            out = []
            for c in calls:
                try:
                    out.append(ex.submit(run, c).result(timeout=timeout_of(c)))
                except FutTimeout:
                    out.append(ToolResult(f"Error: tool '{c.name}' timed out", True))
            return out
        finally:
            # Python threads can't be killed: a timed-out tool keeps running in the background.
            # Real deployments run risky tools in a subprocess/container so they CAN be killed.
            ex.shutdown(wait=False)

    # ------------------------------------------------------------------------ the loop
    def run_turn(self, session: Session, user_text: str) -> TurnResult:
        """Handle one user message: loop model -> tools -> model until a final answer or a limit.

        Example (trace of "What is the refund window?"):
          step 1: model returns tool_call search_kb -> result appended
          step 2: model returns text "30 days [refunds#1]" -> TurnResult(steps=2, stopped_reason="final")
        Steps run 1..max_steps normally; step max_steps+1 is the forced-answer call (tools withheld).
        """
        session.add(Message("user", user_text))
        events: list[dict] = []
        seen: dict[str, str] = {}  # "name{sorted-json-args}" -> result: repeated identical calls are wasted money
        dupes = tin = tout = 0
        for step in range(1, self.max_steps + 2):
            last = step > self.max_steps  # the extra, forced-answer step
            # Recomputed EVERY step: a skill loaded in step N makes its tools visible in step N+1.
            visible = self.registry.visible(session, self.allow)
            ctx = self.context.build(session, visible, user_text)
            events.append({"type": "context", "step": step, "agent": self.name, **ctx.report})
            t0 = time.time()
            resp = self.llm.complete(ctx.system, ctx.messages, ctx.tools, force_text=last)
            tin, tout = tin + resp.input_tokens, tout + resp.output_tokens
            events.append({"type": "llm", "step": step, "agent": self.name, "latency": time.time() - t0,
                           "n_tool_calls": len(resp.tool_calls)})

            if not resp.tool_calls or last:  # done; on the forced step any tool calls are ignored
                session.add(Message("assistant", resp.text))
                return TurnResult(resp.text, step, "max_steps" if last and resp.tool_calls else "final", events, tin, tout)

            session.add(Message("assistant", resp.text, tool_calls=resp.tool_calls))
            # Split calls into duplicates (answered from `seen`, not re-run) and fresh ones.
            fresh: list[ToolCall] = []
            results: dict[str, ToolResult] = {}
            for c in resp.tool_calls:
                key = c.name + json.dumps(c.args, sort_keys=True)
                if key in seen:
                    dupes += 1
                    results[c.id] = ToolResult(f"(duplicate call; same result as before) {seen[key]}")
                else:
                    fresh.append(c)
            for c, r in zip(fresh, self._run_calls(fresh, session, visible)):
                results[c.id] = r
                seen[c.name + json.dumps(c.args, sort_keys=True)] = r.content
            # Providers require exactly one tool message per call, in call order, even for duplicates.
            for c in resp.tool_calls:  # one tool message per call, same order as the calls
                r = results[c.id]
                session.add(Message("tool", r.content, tool_call_id=c.id, name=c.name))
                events.append({"type": "tool", "step": step, "agent": self.name, "name": c.name, "args": c.args,
                               "is_error": r.is_error, "latency": r.latency, "preview": r.content[:80]})
            # `dupes` accumulates over the whole turn: two repeats = the model is going in circles.
            if dupes >= 2:  # model is spinning; stop paying for it
                session.add(Message("assistant", "I'm not making progress with these tools; here is what I have so far."))
                return TurnResult(session.messages[-1].content, step, "loop", events, tin, tout)
        raise AssertionError("unreachable")  # range covers max_steps+1, and the last step always returns

    # -------------------------------------------------------------------- session end
    def end_session(self, session: Session) -> None:
        """Consolidate: persist durable facts and a short episodic note. Runs after the user
        leaves, never on the hot path (no latency cost, and extraction sees the whole session)."""
        if not self.memory:
            return
        # Use the TRANSCRIPT, not messages: compaction may already have dropped early turns from the live window.
        users = [m.content for m in session.transcript if m.role == "user"]
        self.memory.extract_and_store(session.user_id, users)
        if len(users) >= 2:  # a single exchange is not worth an episodic note
            lines = [self.context.summarizer(g) for g in group_turns(session.transcript)[-5:]]
            self.memory.add(session.user_id, "Past session: " + " ".join(lines)[:400], kind="episodic", importance=0.3)
