"""Core data types shared by every module. Kept dependency-free on purpose."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    """One tool invocation the model asked for, e.g. ToolCall("calculator", {"expression": "1+1"}).

    `id` pairs this call with its result: the matching tool Message carries the same id, and
    providers reject a result whose id matches no call.
    """

    # Tool to run; must match a registered ToolSpec.name. e.g. "search_kb"
    name: str
    # Arguments the model supplied, already parsed. e.g. {"query": "refund window"}
    args: dict
    # Correlation id: the result message echoes it. Providers usually supply one ("call_abc123");
    # otherwise we generate 8 hex chars. e.g. "3f9a1c2e"
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])


@dataclass
class Message:
    """One entry in the conversation, in a provider-neutral shape (adapters convert it).

    Three shapes:
      Message("user", "What is the SLA?")
      Message("assistant", "", tool_calls=[ToolCall("search_kb", {"query": "SLA"})])   # asks for tools
      Message("tool", "[sla#1] ...", tool_call_id=<that call's id>, name="search_kb")  # the result
    """

    # Who produced it: "user" | "assistant" | "tool".
    role: str
    # The text. user: the question; assistant: reasoning/answer (may be "" when only calling tools);
    # tool: the tool's output. e.g. "What is the SLA uptime?"
    content: str = ""
    # assistant only: tools it asked to run this step. e.g. [ToolCall("calculator", {"expression": "1+1"})]
    tool_calls: list[ToolCall] = field(default_factory=list)
    # tool only: the ToolCall.id this result answers. e.g. "3f9a1c2e"
    tool_call_id: str | None = None
    # tool only: which tool produced it (used for stubs like "[result of search_kb cleared]"). e.g. "search_kb"
    name: str | None = None


@dataclass
class SystemPrompt:
    """System prompt split at the prompt-cache boundary.

    `stable` is byte-identical across turns (identity, rules, skill catalog), so
    providers can cache it. `dynamic` changes per turn (memories, loaded skills,
    summary). Anything that changes goes AFTER the boundary - one changed byte
    before it invalidates the cache for everything after it.
    """

    # Cacheable prefix: base rules + skill catalog. e.g. "You are a helpful assistant ...\nAvailable skills: ..."
    stable: str
    # Per-turn suffix: loaded skills, <memory>, <summary>. e.g. "<memory>\nKnown about this user ...</memory>"
    dynamic: str = ""

    @property
    def text(self) -> str:
        """Both parts joined; for providers/mocks that take one system string and don't cache."""
        return (self.stable + "\n\n" + self.dynamic).strip()


@dataclass
class LLMResponse:
    """What an adapter returns for one model call: text and/or tool calls, plus token usage.

    Empty `tool_calls` means the model is done and `text` is the final answer.
    """

    # The model's prose. Final answer when tool_calls is empty. e.g. "Annual plans ... 30 days [refunds#1]."
    text: str = ""
    # Tools the model wants run next; empty list = done. e.g. [ToolCall("search_kb", {"query": "SLA"})]
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Prompt tokens billed for this call (server-reported, else estimated). e.g. 1371
    input_tokens: int = 0
    # Completion tokens billed. e.g. 73
    output_tokens: int = 0


@dataclass
class Session:
    """One conversation. `messages` is the LIVE window sent to the model and may be
    compacted; `transcript` is the append-only audit log and is never rewritten."""

    # Owner; the key for long-term memory isolation. e.g. "alice"
    user_id: str
    # Short conversation id for logs. e.g. "a1b2c3d4"
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    # LIVE window sent to the model; compaction removes old turns from it.
    messages: list[Message] = field(default_factory=list)
    # Append-only full history for audit/consolidation; never compacted.
    transcript: list[Message] = field(default_factory=list)
    # Rolling summary of turns compacted out of `messages`, one line each.
    # e.g. "- User: What is the SLA? | Assistant: 99.9% uptime [tools: search_kb]"
    summary: str = ""
    # Skills the model loaded this session (their bodies go in the system prompt, their tools unhide).
    # e.g. ["data-analysis"]
    loaded_skills: list[str] = field(default_factory=list)
    # How many turns have been compacted so far; evals use it to prove compaction happened. e.g. 3
    compactions: int = 0
    # Scratch space for the harness/evals. e.g. {"subagent_results": [TurnResult, TurnResult]}
    meta: dict[str, Any] = field(default_factory=dict)

    def add(self, msg: Message) -> None:
        """Record a message in both the live window and the audit transcript."""
        self.messages.append(msg)
        self.transcript.append(msg)


def group_turns(messages: list[Message]) -> list[list[Message]]:
    """Split into turn groups: each starts at a user message and runs until the next.
    Compaction/truncation always operates on whole groups so an assistant tool_call
    is never separated from its tool results (providers reject orphaned results).

    Example: [user, assistant(tool_call), tool, assistant, user, assistant]
          -> [[user, assistant(tool_call), tool, assistant], [user, assistant]]
    """
    groups: list[list[Message]] = []
    for m in messages:
        if m.role == "user" or not groups:  # `not groups` also covers a window that starts mid-turn
            groups.append([m])
        else:
            groups[-1].append(m)
    return groups
