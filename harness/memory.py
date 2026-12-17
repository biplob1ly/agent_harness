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
# Finds "my <slot> is|are|was <value>" in a sentence. Group 1 = slot (1-31 letters/spaces, lazy so it stops at the
# first "is/are/was"); group 2 = value (everything up to punctuation or end of line).
#   "my favorite language is Rust."  -> ("favorite language", "Rust")
#   "My home city was Austin, then..." -> ("home city", "Austin")      "my dog is" -> no match (empty value)
_FACT = re.compile(r"\bmy ([a-z][a-z ]{1,30}?) (?:is|are|was) ([^.,;!?\n]+)", re.I)


@dataclass
class Memory:
    """One stored row. `key` (e.g. "city") is what lets a newer fact replace an older one; free-text
    memories have key=None. `last_used` feeds recency decay and is refreshed when a duplicate is re-added.
    """

    # SQLite primary key. e.g. 7
    id: int
    # Owner; every query filters on it. e.g. "alice"
    user_id: str
    # "semantic" (durable fact, auto-injected) or "episodic" (past-session note, only via `recall`).
    kind: str
    # The remembered sentence. e.g. "user's favorite language is Rust"
    text: str
    # Slot name for supersede; None for free text. e.g. "favorite language"
    key: str | None
    # 0..1 weight in ranking; bumped +0.1 (max 1.0) whenever a duplicate is re-stored. e.g. 0.6
    importance: float
    # Unix time of first write (seconds). e.g. 1765724000.0
    created: float
    # Unix time of last write/re-store; drives recency decay. e.g. 1765724000.0
    last_used: float


def extract_facts(text: str) -> list[tuple[str, str]]:
    """Heuristic fact extractor -> [(key, sentence)]. Intentionally conservative (precision over
    recall). In production replace with an LLM extraction call that returns structured JSON;
    keep this as the offline/test fallback.

    extract_facts("my favorite language is Rust.")  -> [("favorite language", "user's favorite language is Rust")]
    extract_facts("what is my city?")               -> []   (a question states nothing)
    extract_facts("I like tea")                      -> []   (no "my X is Y" shape: missed on purpose)
    """
    if text.strip().endswith("?"):
        return []  # questions state nothing
    out = []
    for m in _FACT.finditer(text):
        key = " ".join(m.group(1).lower().split())
        out.append((key, f"user's {key} is {m.group(2).strip()}"))
    return out


class MemoryStore:
    """Per-user long-term memory in SQLite plus an in-memory hybrid index rebuilt lazily.

    Thread-safe via `lock` (subagents run in threads). Rows are never deleted, only `active=0`.
    """

    def __init__(self, path: str = ":memory:", half_life_days: float = 30.0):
        # db: SQLite connection; path ":memory:" = RAM only, "memory.sqlite" = persists. check_same_thread=False
        # because subagent threads share it (the lock below serialises access).
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.RLock()  # subagents run in threads
        # half_life: days for a memory's recency weight to halve. e.g. 30 -> unused for 30 days = x0.5, 60 days = x0.25.
        self.half_life = half_life_days
        # embedder: shared vectorizer for the per-user indexes (so dedupe and search use the same space).
        self.embedder = HashEmbedder()
        # user_id -> (index, {chunk_id: Memory}); popped on every write so the next read rebuilds it
        self._retrievers: dict[str, tuple[HybridRetriever, dict[str, Memory]] | None] = {}
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS mem (id INTEGER PRIMARY KEY, user_id TEXT, kind TEXT, text TEXT,"
            " key TEXT, importance REAL, created REAL, last_used REAL, active INTEGER DEFAULT 1)"
        )

    # ---------------------------------------------------------------- write
    def add(self, user_id: str, text: str, kind: str = "semantic", importance: float = 0.5, key: str | None = None) -> Memory:
        """Store a memory and return it. Three outcomes:

        - keyed (explicit `key`, or "my X is Y" in `text`): older active rows with that key are
          deactivated and the new row is inserted ("city: Austin" then "city: Tokyo" -> only Tokyo is live);
        - free text nearly identical (cosine > 0.9) to an existing one: no new row; that row's
          importance is nudged up and `last_used` refreshed, and it is returned;
        - otherwise: a new row.
        """
        with self.lock:
            if key is None:  # let "my X is Y" phrasing supply the key and a normalised sentence
                facts = extract_facts(text)
                if facts:
                    key, text = facts[0]
            now = time.time()
            if key:  # supersede: deactivate older facts with the same key
                self.db.execute("UPDATE mem SET active=0 WHERE user_id=? AND key=? AND active=1", (user_id, key))
            else:  # dedupe near-identical free-text memories instead of storing twice
                for m, hit in self._nearest(user_id, text):
                    # cosine of unit vectors = cos(angle): 1.0 identical direction, 0 unrelated. > 0.9 = near-duplicate wording
                    # ("my editor is vim" vs "my editor is vim."), so refresh the old row instead of storing a twin.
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
        """Run extract_facts over user messages and store each hit (keyed, so they supersede).
        Called at session end and just before compaction. Returns how many facts were stored."""
        n = 0
        for t in user_texts:
            for key, sentence in extract_facts(t):
                self.add(user_id, sentence, key=key, importance=0.6)
                n += 1
        return n

    def forget(self, user_id: str, memory_id: int) -> None:
        """Soft-delete one memory. The user_id in the WHERE clause stops one user deleting another's row."""
        with self.lock:
            self.db.execute("UPDATE mem SET active=0 WHERE id=? AND user_id=?", (memory_id, user_id))
            self.db.commit()
            self._retrievers.pop(user_id, None)

    # ----------------------------------------------------------------- read
    def _index(self, user_id: str):
        """(retriever, {id: Memory}) over this user's ACTIVE rows, cached until the next write."""
        if self._retrievers.get(user_id) is None:
            rows = self.db.execute(
                "SELECT id,user_id,kind,text,key,importance,created,last_used FROM mem WHERE user_id=? AND active=1", (user_id,)
            ).fetchall()
            mems = {str(r[0]): Memory(*r) for r in rows}
            chunks = [Chunk(str(m.id), "mem", m.text) for m in mems.values()]
            self._retrievers[user_id] = (HybridRetriever(chunks, self.embedder), mems)
        return self._retrievers[user_id]

    def _nearest(self, user_id: str, text: str):
        """The single most similar existing memory as [(Memory, Hit)], by vectors only (for dedupe)."""
        ret, mems = self._index(user_id)
        return [(mems[h.chunk.id], h) for h in ret.search(text, k=1, mode="dense")]

    def search(self, user_id: str, query: str, k: int = 5, min_bm25: float = 0.3, min_cosine: float = 0.45,
               kinds: tuple[str, ...] | None = None):
        """Return [(Memory, score)] best-first. Thresholded: returning [] is a valid answer.

        score = relevance * (0.6 + 0.2*recency + 0.2*importance), where
          relevance = 0.5*cosine + 0.5*bm25/(bm25+3)   (bm25 squashed into 0..1)
          recency   = 0.5 ** (days_since_last_use / half_life)
        so relevance dominates and recency/importance only re-rank among relevant memories (they can
        never rescue an irrelevant one: those are dropped by the thresholds first).
        Example: search("bob", "what city do I live in") -> [(Memory(text="user's city is Tokyo"), 0.41)]
        """
        with self.lock:
            ret, mems = self._index(user_id)
            now, scored = time.time(), []
            for h in ret.search(query, k=max(k * 2, 10)):  # over-fetch: kind filtering below may drop some
                if h.bm25 < min_bm25 and h.cosine < min_cosine:
                    continue  # nothing lexically or semantically close
                m = mems[h.chunk.id]
                if kinds and m.kind not in kinds:
                    continue
                # relevance: average of two 0..1 signals. bm25/(bm25+3) is a saturating squash: raw BM25 is
                # unbounded, this maps 0->0, 3->0.5, 9->0.75 so it is comparable with cosine.
                relevance = 0.5 * h.cosine + 0.5 * (h.bm25 / (h.bm25 + 3))
                # recency: exponential half-life decay. Age in days = seconds / DAY; each `half_life` days halves it.
                # age 0 -> 1.0, 30 d -> 0.5, 60 d -> 0.25 (with half_life=30).
                recency = 0.5 ** ((now - m.last_used) / DAY / self.half_life)
                # Final score: relevance scaled by a multiplier in [0.6, 1.0]. A stale, unimportant memory still keeps
                # 60% of its relevance; a fresh important one gets 100%. Worked example: cosine 0.8, bm25 3
                # -> relevance 0.65; recency 0.5, importance 0.6 -> multiplier 0.6+0.1+0.12 = 0.82 -> score 0.533.
                scored.append((m, relevance * (0.6 + 0.2 * recency + 0.2 * m.importance)))
            scored.sort(key=lambda x: -x[1])
            return scored[:k]

    def all(self, user_id: str) -> list[Memory]:
        """Every ACTIVE memory for the user (used by tests and a "what do you remember?" view)."""
        with self.lock:
            return list(self._index(user_id)[1].values())
