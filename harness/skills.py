"""Skills = packaged instructions loaded on demand ("progressive disclosure").

Layers, cheapest first:
  1. catalog   - one line per skill (name + description) always in the stable prompt prefix
  2. body      - full SKILL.md instructions, injected only after the model calls `load_skill`
  3. tools     - tools a skill needs are HIDDEN until the skill is loaded (smaller tool schema,
                 fewer wrong tool choices, least privilege)

Why not put every skill in the system prompt? 20 skills x 800 tokens = 16k tokens of mostly
irrelevant text on every turn: cost, latency, and attention dilution. Why not auto-route by
keyword? Brittle. We let the model choose from a short catalog (it understands intent), and
fall back to retrieval-shortlisting when the catalog itself gets big (> `max_catalog`).

SKILL.md format:  ---\nname: x\ndescription: when to use\ntools: tool_a, tool_b\n---\n<body>
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .retrieval import Chunk, HybridRetriever


@dataclass
class Skill:
    """A loaded SKILL.md. `description` is the catalog line (write it as "use when ..."); `body` is the
    full instructions; `tools` names tools that stay hidden until the skill is loaded."""

    # Unique id used by load_skill. e.g. "data-analysis"
    name: str
    # One line shown in the catalog; say WHEN to use it. e.g. "Use for percentage change, growth rates, ..."
    description: str
    # Full instructions injected into the system prompt after load_skill. e.g. "1. Identify the OLD and NEW values ..."
    body: str
    # Tools hidden until the skill is loaded. e.g. ["percent_change"]
    tools: list[str]


def parse_skill(text: str) -> Skill:
    """Parse "---\nname: x\ndescription: y\ntools: a, b\n---\nbody" into a Skill.

    Deliberately not YAML: one "key: value" per line is all we need and it avoids a dependency.
    Raises KeyError if name/description is missing, so a broken skill fails loudly at startup.
    """
    _, front, body = text.split("---", 2)
    # split on the FIRST colon only: descriptions may contain colons
    meta = dict(line.split(":", 1) for line in front.strip().splitlines() if ":" in line)
    meta = {k.strip(): v.strip() for k, v in meta.items()}
    tools = [t.strip() for t in meta.get("tools", "").split(",") if t.strip()]
    return Skill(meta["name"], meta["description"], body.strip(), tools)


class SkillRegistry:
    """All known skills, plus the catalog text that goes in the stable system prompt."""

    def __init__(self, max_catalog: int = 8):
        self.skills: dict[str, Skill] = {}
        # max_catalog: most catalog lines listed before switching to retrieval shortlisting. e.g. 8
        self.max_catalog = max_catalog
        self._index: HybridRetriever | None = None

    def load_dir(self, root: str | Path) -> "SkillRegistry":
        """Load every <root>/*/SKILL.md (sorted, so the catalog order is stable for prompt caching)."""
        for p in sorted(Path(root).glob("*/SKILL.md")):
            s = parse_skill(p.read_text())
            self.skills[s.name] = s
        self._index = None
        return self

    def get(self, name: str) -> Skill | None:
        """Skill by exact name, or None (callers turn None into a model-visible error)."""
        return self.skills.get(name)

    def catalog(self, query: str = "") -> str:
        """Catalog lines for the prompt. Static when small (cache friendly).

        "- data-analysis: Use for percentage change, growth rates, ...\n- incident-triage: Use when ..."
        With more than `max_catalog` skills AND a query, only the best matches are listed. The query
        makes the text vary per turn, which breaks prompt caching, so that mode is opt-in.
        """
        skills = list(self.skills.values())
        if len(skills) > self.max_catalog and query:  # shortlist by retrieval
            if self._index is None:
                self._index = HybridRetriever([Chunk(s.name, s.name, f"{s.name}: {s.description}") for s in skills])
            names = {h.chunk.id for h in self._index.search(query, k=self.max_catalog)}
            skills = [s for s in skills if s.name in names]
        return "\n".join(f"- {s.name}: {s.description}" for s in skills)
