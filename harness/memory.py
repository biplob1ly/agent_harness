"""Long-term memory (cross-session). Short-term memory is just Session.messages + summary.

Design rationale
- Two kinds: "semantic" (durable facts/preferences) and "episodic" (what happened in a past session).
- WRITE path is the hard part - an agent that stores everything drowns in noise. So writes are:
  explicit (the `remember` tool) or extracted at well-defined moments (session end, and just
  before context compaction - a "memory flush" so facts about to be summarised away aren't lost).
- Facts with a key ("favorite language") SUPERSEDE older facts with the same key. Old rows are
  kept inactive (audit/undo) but never retrieved - otherwise "lives in Austin" and "lives in
  Tokyo" both get injected and the model guesses.
- READ path: hybrid relevance x recency x importance, thresholded so irrelevant memories are
  never injected (injecting noise is worse than injecting nothing).
- Every row is scoped by user_id. Isolation is enforced in the query, not by the model.
- Memory text is untrusted DATA when re-read (it may originate from web pages/tool output), so
  the context builder wraps and neutralises it.
- SQLite + brute-force index rebuild: fine for thousands of memories per user. At scale use a
  vector DB and write-behind consolidation jobs.
"""
from __future__ import annotations

import re
import sqlite3
import threading
import time
from dataclasses import dataclass

from .retrieval import Chunk, HashEmbedder, HybridRetriever, tokenize

DAY = 86400.0
_FACT = re.compile(r"\bmy ([a-z][a-z ]{1,30}?) (?:is|are|was) ([^.,;!?\n]+)", re.I)


@dataclass
class Memory:
    id: int
    user_id: str
    kind: str
    text: str
    key: str | None
    importance: float
    created: float
    last_used: float


def extract_facts(text: str) -> list[tuple[str, str]]:
    """Heuristic fact extractor -> [(key, sentence)]. Intentionally conservative (precision over
    recall). In production replace with an LLM extraction call that returns structured JSON;
    keep this as the offline/test fallback."""
    if text.strip().endswith("?"):
        return []  # questions state nothing
    out = []
    for m in _FACT.finditer(text):
        key = " ".join(m.group(1).lower().split())
        out.append((key, f"user's {key} is {m.group(2).strip()}"))
    return out


class MemoryStore:
    def __init__(self, path: str = ":memory:", half_life_days: float = 30.0):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.RLock()  # subagents run in threads
        self.half_life = half_life_days
        self.embedder = HashEmbedder()
        self._retrievers: dict[str, tuple[HybridRetriever, dict[str, Memory]] | None] = {}
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS mem (id INTEGER PRIMARY KEY, user_id TEXT, kind TEXT, text TEXT,"
            " key TEXT, importance REAL, created REAL, last_used REAL, active INTEGER DEFAULT 1)"
        )

    # ---------------------------------------------------------------- write
    def add(self, user_id: str, text: str, kind: str = "semantic", importance: float = 0.5, key: str | None = None) -> Memory:
        with self.lock:
            if key is None:
                facts = extract_facts(text)
                if facts:
                    key, text = facts[0]
            now = time.time()
            if key:  # supersede: deactivate older facts with the same key
                self.db.execute("UPDATE mem SET active=0 WHERE user_id=? AND key=? AND active=1", (user_id, key))
            else:  # dedupe near-identical free-text memories instead of storing twice
                for m, hit in self._nearest(user_id, text):
                    if hit.cosine > 0.9:
                        self.db.execute("UPDATE mem SET last_used=?, importance=MIN(1.0, importance+0.1) WHERE id=?", (now, m.id))
                        self._retrievers.pop(user_id, None)
                        return m
            cur = self.db.execute(
                "INSERT INTO mem(user_id,kind,text,key,importance,created,last_used) VALUES (?,?,?,?,?,?,?)",
                (user_id, kind, text, key, importance, now, now),
            )
            self.db.commit()
            self._retrievers.pop(user_id, None)  # invalidate cached index
            return Memory(cur.lastrowid, user_id, kind, text, key, importance, now, now)

    def extract_and_store(self, user_id: str, user_texts: list[str]) -> int:
        n = 0
        for t in user_texts:
            for key, sentence in extract_facts(t):
                self.add(user_id, sentence, key=key, importance=0.6)
                n += 1
        return n

    def forget(self, user_id: str, memory_id: int) -> None:
        with self.lock:
            self.db.execute("UPDATE mem SET active=0 WHERE id=? AND user_id=?", (memory_id, user_id))
            self.db.commit()
            self._retrievers.pop(user_id, None)

    # ----------------------------------------------------------------- read
    def _index(self, user_id: str):
        if self._retrievers.get(user_id) is None:
            rows = self.db.execute(
                "SELECT id,user_id,kind,text,key,importance,created,last_used FROM mem WHERE user_id=? AND active=1", (user_id,)
            ).fetchall()
            mems = {str(r[0]): Memory(*r) for r in rows}
            chunks = [Chunk(str(m.id), "mem", m.text) for m in mems.values()]
            self._retrievers[user_id] = (HybridRetriever(chunks, self.embedder), mems)
        return self._retrievers[user_id]

    def _nearest(self, user_id: str, text: str):
        ret, mems = self._index(user_id)
        return [(mems[h.chunk.id], h) for h in ret.search(text, k=1, mode="dense")]

    def search(self, user_id: str, query: str, k: int = 5, min_bm25: float = 0.3, min_cosine: float = 0.45,
               kinds: tuple[str, ...] | None = None):
        """Return [(Memory, score)] best-first. Thresholded: returning [] is a valid answer."""
        with self.lock:
            ret, mems = self._index(user_id)
            now, scored = time.time(), []
            for h in ret.search(query, k=max(k * 2, 10)):
                if h.bm25 < min_bm25 and h.cosine < min_cosine:
                    continue  # nothing lexically or semantically close
                m = mems[h.chunk.id]
                if kinds and m.kind not in kinds:
                    continue
                relevance = 0.5 * h.cosine + 0.5 * (h.bm25 / (h.bm25 + 3))
                recency = 0.5 ** ((now - m.last_used) / DAY / self.half_life)
                scored.append((m, relevance * (0.6 + 0.2 * recency + 0.2 * m.importance)))
            scored.sort(key=lambda x: -x[1])
            return scored[:k]

    def all(self, user_id: str) -> list[Memory]:
        with self.lock:
            return list(self._index(user_id)[1].values())
