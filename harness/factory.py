"""Wiring + orchestration (lead agent delegating to isolated subagents).

Orchestration rationale
- Default to ONE agent. Multi-agent costs more tokens and adds failure modes (lost context at
  handoffs, compounding errors). Delegate only when it pays for itself:
    * a subtask would flood the lead's context with raw material (research -> lots of chunks)
    * subtasks are independent and can run in parallel (compare A vs B)
    * a subtask needs different permissions/prompt (least privilege)
- Subagents get a FRESH session (context isolation), a restricted tool allowlist, a small step
  budget, no memory writes, and NO delegate tool (no recursion). The lead sees only their
  final text: a compressed result, not their working.
- Delegation is just a tool (`delegate`), so the model decides when, the loop already knows how to
  run tools in parallel, and the same tracing/limits apply.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .agent import Agent
from .context import Budget, ContextBuilder
from .llm import LLM, MockLLM
from .memory import MemoryStore
from .retrieval import HybridRetriever, chunk_markdown
from .skills import SkillRegistry
from .tools import ToolRegistry, ToolSpec, build_default_tools
from .core import Session

ROOT = Path(__file__).resolve().parent.parent
default_llm = MockLLM  # zero-arg factory used when Harness(llm=None); evals swap it to test a real model


@dataclass
class Role:
    """A subagent profile: its system prompt, the ONLY tools it may use, and its step budget."""

    # System prompt of the subagent; the "ROLE: researcher" marker is also what MockLLM keys on.
    prompt: str
    # The ONLY tool names it may call (all must be read_only). e.g. {"search_kb"}
    tools: set[str]
    # Model-call limit for the subagent; small because subtasks are narrow. e.g. 3
    max_steps: int = 3


ROLES = {
    "researcher": Role("ROLE: researcher. Find facts in the knowledge base with search_kb. Reply in 1-2 sentences "
                       "and cite [doc#n]. If nothing is found say so.", {"search_kb"}),
    "analyst": Role("ROLE: analyst. Do arithmetic with the calculator tool. Reply with the number only.", {"calculator"}),
}


def load_kb(path: Path = ROOT / "data" / "kb") -> HybridRetriever:
    """Index every data/kb/*.md (chunk ids look like "refunds#1"). Runs at startup; re-run after editing docs."""
    chunks = []
    for p in sorted(path.glob("*.md")):
        chunks += chunk_markdown(p.stem, p.read_text())
    return HybridRetriever(chunks)


class Harness:
    """The assembled system: one lead Agent plus everything it shares (tools, memory, KB, skills).

        h = Harness(llm=make_llm())
        s = h.new_session("alice")
        h.lead.run_turn(s, "What is the refund window for annual plans?").answer
    """

    def __init__(self, llm: LLM | None = None, budget: Budget | None = None, memory_path: str = ":memory:",
                 kb: HybridRetriever | None = None, max_steps: int = 8, delegate_timeout: float | None = None):
        """llm: model adapter (default: default_llm(), the MockLLM unless an eval swapped it).
        budget: context limits for the lead. memory_path: SQLite file, ":memory:" = forgotten on exit.
        kb: pre-built retriever (default: index data/kb). max_steps: lead's model-call limit per turn.
        delegate_timeout: seconds one `delegate` call may take (None = 30 for mock, 240 for real models).
        """
        # llm: model adapter shared by the lead and every subagent.
        self.llm = llm or default_llm()
        # A subagent makes several sequential model calls inside ONE tool call, so the tool timeout must
        # be sized to model latency: seconds for the mock, minutes for a remote 30B model (6-16 s per call).
        self.delegate_timeout = delegate_timeout or (30.0 if isinstance(self.llm, MockLLM) else 240.0)
        # kb: knowledge-base retriever (search_kb);  memory: long-term store shared by all users, scoped by user_id in SQL;
        # skills: catalog of SKILL.md files;  (registry, context and lead are created below).
        self.kb = kb or load_kb()
        self.memory = MemoryStore(memory_path)
        self.skills = SkillRegistry().load_dir(ROOT / "skills")
        self.registry: ToolRegistry = build_default_tools(self.kb, self.memory, self.skills)
        self.registry.register(ToolSpec(
            "delegate",
            "Hand an independent, self-contained subtask to a specialist subagent and get back only its final answer. "
            "Use for research that would otherwise flood your context, or to run several lookups in parallel. "
            "Do NOT use for simple questions you can answer with one tool call.",
            {"type": "object", "properties": {"role": {"type": "string", "enum": list(ROLES)}, "task": {"type": "string"}},
             "required": ["role", "task"]},
            self._delegate, timeout_s=self.delegate_timeout))  # read_only=True -> several delegate calls run in parallel
        self.context = ContextBuilder(skills=self.skills, memory=self.memory, budget=budget)
        self.lead = Agent(self.llm, self.registry, self.context, "lead", max_steps=max_steps, memory=self.memory)

    def new_session(self, user_id: str) -> Session:
        """Start a conversation for `user_id` (the key for memory isolation)."""
        return Session(user_id=user_id)

    def _delegate(self, args: dict, parent: Session) -> str:
        """Implementation of the `delegate` tool: run a subagent to completion, return only its answer.
        {"role": "researcher", "task": "find facts about refunds"} -> "Annual plans ... 30 days [refunds#1]"
        """
        role = ROLES.get(args["role"])
        if role is None:
            return f"Error: unknown role '{args['role']}'. Roles: {', '.join(ROLES)}"
        # Invariant, checked at runtime so a future edit to ROLES can't silently hand a subagent a
        # side-effecting tool: subagents run unattended and in parallel threads.
        for t in role.tools:  # subagents may only hold read-only tools (they can run unattended and in parallel)
            assert self.registry.tools[t].read_only, f"{t} is not read-only"
        # Isolation: own ContextBuilder (no memory, no skills), small budget, allowlist, and no `memory=`
        # argument, so it cannot write memories. `delegate` is not in any role's tools, so no recursion.
        sub = Agent(self.llm, self.registry, ContextBuilder(base_prompt=role.prompt, budget=Budget(max_input=2500)),
                    name=f"sub:{args['role']}", allow=role.tools, max_steps=role.max_steps)
        session = Session(user_id=parent.user_id)  # fresh context; parent history is NOT shared
        res = sub.run_turn(session, args["task"])
        # Keep the subagent's full trace on the PARENT session: the lead only sees `res.answer`, but evals
        # and debugging need the working.
        parent.meta.setdefault("subagent_results", []).append(res)  # keep traces for observability/evals
        return res.answer
