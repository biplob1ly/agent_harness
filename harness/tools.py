"""Tool registry + built-in tools.

Principles
- A tool is a contract: name, description (the model reads this - it's prompt engineering),
  JSON schema, and a function. Descriptions say WHEN to use the tool, not just what it does.
- Errors are RETURNED to the model as text (not raised): the model can self-correct (bad
  args, unknown skill). Only harness bugs should crash the loop.
- Results are size-capped and sanitised *before* entering context. An uncapped tool result is
  the #1 way agents blow their context budget.
- Visibility is per-session: skill-gated tools stay hidden until their skill is loaded, and
  subagents get an explicit allowlist (least privilege).
- Side-effecting tools declare `read_only=False` (never run in parallel) and may require approval.
"""
from __future__ import annotations

import ast
import math
import operator
import re
import time
from dataclasses import dataclass
from typing import Callable

from .memory import MemoryStore
from .retrieval import HybridRetriever
from .skills import SkillRegistry
from .tokens import count_tokens
from .core import Session, ToolCall

_SPOOF = re.compile(r"</(memory|skill|tool_result|system)>", re.I)


def neutralize(text: str) -> str:
    """Stop untrusted text from closing/forging our delimiter tags (prompt-injection hygiene).
    This is ONE layer; it doesn't make injection impossible - see DESIGN notes on trust boundaries."""
    return _SPOOF.sub(lambda m: f"<\\/{m.group(1)}>", text)


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict  # JSON schema
    fn: Callable[[dict, Session], str]
    read_only: bool = True
    needs_approval: bool = False
    requires_skill: str | None = None
    max_result_tokens: int = 400
    timeout_s: float = 10.0

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.parameters}


@dataclass
class ToolResult:
    content: str
    is_error: bool = False
    latency: float = 0.0


class ToolRegistry:
    def __init__(self):
        self.tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self.tools[spec.name] = spec

    def visible(self, session: Session, allow: set[str] | None = None) -> list[ToolSpec]:
        out = []
        for t in self.tools.values():
            if allow is not None and t.name not in allow:
                continue
            if t.requires_skill and t.requires_skill not in session.loaded_skills:
                continue
            out.append(t)
        return out

    def execute(self, call: ToolCall, session: Session, visible: list[ToolSpec], approver=None) -> ToolResult:
        t0 = time.time()
        spec = next((t for t in visible if t.name == call.name), None)
        if spec is None:  # hidden or nonexistent - same answer, no information leak
            names = ", ".join(t.name for t in visible)
            return ToolResult(f"Error: tool '{call.name}' is not available. Available tools: {names}", True)
        missing = [r for r in spec.parameters.get("required", []) if r not in call.args]
        if missing:
            return ToolResult(f"Error: missing required argument(s): {', '.join(missing)}", True)
        if spec.needs_approval and not (approver and approver(call)):
            return ToolResult("Error: action was not approved by the user.", True)
        try:
            out = str(spec.fn(call.args, session))
            err = False
        except Exception as e:  # noqa: BLE001 - tool errors are model-visible by design
            out, err = f"Error: {type(e).__name__}: {e}", True
        out = neutralize(out)
        if count_tokens(out) > spec.max_result_tokens:  # keep head+tail, tell the model it was cut
            keep = spec.max_result_tokens * 2
            out = out[:keep] + f"\n...[truncated {count_tokens(out) - spec.max_result_tokens} tokens; narrow your request]...\n" + out[-keep:]
        return ToolResult(out, err, time.time() - t0)


# --------------------------------------------------------------------------- safe calculator
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_eval(expr: str) -> float:
    """Evaluate arithmetic via the AST - never `eval()` model-provided strings."""
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported expression")
    return ev(ast.parse(expr.replace("^", "**"), mode="eval").body)


def _fmt(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:.4f}".rstrip("0").rstrip(".")


# --------------------------------------------------------------------------- built-in tools
def build_default_tools(kb: HybridRetriever, memory: MemoryStore, skills: SkillRegistry) -> ToolRegistry:
    reg = ToolRegistry()

    def search_kb(a, s):
        hits = [h for h in kb.search(a["query"], k=int(a.get("k", 3))) if h.bm25 >= 0.5 or h.cosine >= 0.5]
        if not hits:
            return "No relevant results found."  # explicit empty result -> model should say "not found"
        return "\n".join(f"[{h.chunk.id}] {h.chunk.text}" for h in hits)

    def remember(a, s):
        key = " ".join(str(a["key"]).lower().split()) if a.get("key") else None
        text = a["text"] if not key or key in a["text"].lower() else f"user's {key} is {a['text']}"  # keep the label searchable
        m = memory.add(s.user_id, text, importance=float(a.get("importance", 0.6)), key=key)
        return f"Saved memory #{m.id}: {m.text}"

    def recall(a, s):
        res = memory.search(s.user_id, a["query"], k=5)
        return "\n".join(f"(#{m.id}) {m.text}" for m, _ in res) or "No matching memories."

    def load_skill(a, s):
        sk = skills.get(a["name"])
        if not sk:
            return f"Error: unknown skill '{a['name']}'. Known: {', '.join(skills.skills)}"
        if sk.name not in s.loaded_skills:
            s.loaded_skills.append(sk.name)  # body is injected into the SYSTEM prompt next step
        extra = f" New tools available: {', '.join(sk.tools)}." if sk.tools else ""
        return f"Skill '{sk.name}' loaded; its instructions are now in your system prompt.{extra}"

    reg.register(ToolSpec("search_kb", "Search the product knowledge base. Use for any factual question about the product, "
        "policies, limits or procedures. Cite results by their [id].",
        {"type": "object", "properties": {"query": {"type": "string"}, "k": {"type": "integer"}}, "required": ["query"]}, search_kb))
    reg.register(ToolSpec("calculator", "Evaluate an arithmetic expression exactly. Use instead of mental math.",
        {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
        lambda a, s: _fmt(safe_eval(a["expression"]))))
    reg.register(ToolSpec("percent_change", "Percent change from an old value to a new value.",
        {"type": "object", "properties": {"old": {"type": "number"}, "new": {"type": "number"}}, "required": ["old", "new"]},
        lambda a, s: "undefined (old value is 0)" if float(a["old"]) == 0 else f"{(float(a['new']) - float(a['old'])) / float(a['old']) * 100:+.1f}%",
        requires_skill="data-analysis"))
    reg.register(ToolSpec("remember", "Save a durable fact or preference about the user for future sessions. Only for things "
        "worth remembering later; not for chit-chat. For a single-valued fact (city, job title, favorite X) also pass a short "
        "`key` (e.g. 'city') so a newer value replaces the older one.",
        {"type": "object", "properties": {"text": {"type": "string"}, "key": {"type": "string"}, "importance": {"type": "number"}},
         "required": ["text"]},
        remember, read_only=False))
    reg.register(ToolSpec("recall", "Search long-term memory about the user when the answer isn't already in <memory>.",
        {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}, recall))
    reg.register(ToolSpec("load_skill", "Load a skill's detailed instructions. Call when the task matches a skill in the catalog.",
        {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}, load_skill, read_only=False))
    return reg
