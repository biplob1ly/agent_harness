"""Core data types shared by every module. Kept dependency-free on purpose."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    name: str
    args: dict
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])


@dataclass
class Message:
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
        return (self.stable + "\n\n" + self.dynamic).strip()


@dataclass
class LLMResponse:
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
        self.messages.append(msg)
        self.transcript.append(msg)


def group_turns(messages: list[Message]) -> list[list[Message]]:
    """Split into turn groups: each starts at a user message and runs until the next.
    Compaction/truncation always operates on whole groups so an assistant tool_call
    is never separated from its tool results (providers reject orphaned results)."""
    groups: list[list[Message]] = []
    for m in messages:
        if m.role == "user" or not groups:
            groups.append([m])
        else:
            groups[-1].append(m)
    return groups
