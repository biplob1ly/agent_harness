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

    name: str
    args: dict
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])


@dataclass
class Message:
    """One entry in the conversation, in a provider-neutral shape (adapters convert it).

    Three shapes:
      Message("user", "What is the SLA?")
      Message("assistant", "", tool_calls=[ToolCall("search_kb", {"query": "SLA"})])   # asks for tools
      Message("tool", "[sla#1] ...", tool_call_id=<that call's id>, name="search_kb")  # the result
    """

    role: str  # "user" | "assistant" | "tool"
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)  # assistant only
    tool_call_id: str | None = None  # tool only
    name: str | None = None  # tool only (tool name)


@dataclass
class SystemPrompt:
    """System prompt split at the prompt-cache boundary.

    `stable` is byte-identical across turns (identity, rules, skill catalog), so
    providers can cache it. `dynamic` changes per turn (memories, loaded skills,
    summary). Anything that changes goes AFTER the boundary - one changed byte
    before it invalidates the cache for everything after it.
    """

    stable: str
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

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class Session:
    """One conversation. `messages` is the LIVE window sent to the model and may be
    compacted; `transcript` is the append-only audit log and is never rewritten."""

    user_id: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    messages: list[Message] = field(default_factory=list)
    transcript: list[Message] = field(default_factory=list)
    summary: str = ""  # rolling summary of compacted turns
    loaded_skills: list[str] = field(default_factory=list)
    compactions: int = 0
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
