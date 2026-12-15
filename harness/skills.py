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
    name: str
    description: str
    body: str
    tools: list[str]


def parse_skill(text: str) -> Skill:
    _, front, body = text.split("---", 2)
    meta = dict(line.split(":", 1) for line in front.strip().splitlines() if ":" in line)
    meta = {k.strip(): v.strip() for k, v in meta.items()}
    tools = [t.strip() for t in meta.get("tools", "").split(",") if t.strip()]
    return Skill(meta["name"], meta["description"], body.strip(), tools)


class SkillRegistry:
    def __init__(self, max_catalog: int = 8):
        self.skills: dict[str, Skill] = {}
        self.max_catalog = max_catalog
        self._index: HybridRetriever | None = None

    def load_dir(self, root: str | Path) -> "SkillRegistry":
        for p in sorted(Path(root).glob("*/SKILL.md")):
            s = parse_skill(p.read_text())
            self.skills[s.name] = s
        self._index = None
        return self

    def get(self, name: str) -> Skill | None:
        return self.skills.get(name)

    def catalog(self, query: str = "") -> str:
        """Catalog lines for the prompt. Static when small (cache friendly)."""
        skills = list(self.skills.values())
        if len(skills) > self.max_catalog and query:  # shortlist by retrieval
            if self._index is None:
                self._index = HybridRetriever([Chunk(s.name, s.name, f"{s.name}: {s.description}") for s in skills])
            names = {h.chunk.id for h in self._index.search(query, k=self.max_catalog)}
            skills = [s for s in skills if s.name in names]
        return "\n".join(f"- {s.name}: {s.description}" for s in skills)
