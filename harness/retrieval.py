"""Retrieval: chunking + BM25 (lexical) + hashed-ngram vectors (semantic-ish) + RRF fusion.

Design rationale
- BM25 is excellent for exact terms (error codes, names, IDs) and needs no model.
- Dense vectors catch paraphrase. Here the "embedder" is feature hashing over words and
  char-trigrams so the harness runs offline. It is a stand-in: implement `embed(text)->list[float]`
  with a real embedding model and everything else is unchanged (the `Embedder` seam).
- Hybrid = Reciprocal Rank Fusion. RRF fuses *ranks*, so no score calibration is needed
  between BM25 scores and cosines. Cost: RRF scores aren't meaningful as confidence, so we also
  surface the raw bm25/cosine for thresholding ("is there any relevant result at all?").
- Everything is in-memory brute force: fine to ~1e5 chunks. Beyond that use an ANN index.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, field

from .tokens import count_tokens

_TOKEN = re.compile(r"[a-z0-9]+")
STOP = set(
    "a an the of to in on for and or is are was were be been it its this that with as at by from "
    "what whats how do does did i me my we you your can will should about which who when".split()
)


def stem(t: str) -> str:
    """Deliberately crude suffix stripping; avoids a dependency, good enough for English.

    stem("refunds") -> "refund"   stem("limiting") -> "limit"   stem("api") -> "api" (too short to strip)
    """
    # the length guard keeps >= 3 chars of stem, so "is"/"bus"/"uses" are not mangled to "i"/"bu"/"us"
    for suf in ("ing", "ed", "es", "s"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)]
    return t


def tokenize(text: str) -> list[str]:
    """Lowercase, split into alphanumeric words, drop stop-words, stem.

    tokenize("What are the Refund limits?") -> ["refund", "limit"]
    """
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOP]


@dataclass
class Chunk:
    """A retrievable passage. `text` already carries its heading path (see chunk_markdown)."""

    id: str  # e.g. "refunds#1" - doubles as the citation key
    doc_id: str
    text: str
    meta: dict = field(default_factory=dict)


def chunk_markdown(doc_id: str, text: str, max_tokens: int = 120) -> list[Chunk]:
    """Split on headings/paragraphs and prefix each chunk with its heading path.

    The heading prefix ("contextual chunking") matters: a chunk saying "30 days" is
    unretrievable alone, but "Refunds > Annual plans: 30 days" is.

    Example: doc "refunds" with "# Refund Policy / ## Annual plans / Annual subscriptions ... 30 days."
      -> [Chunk(id="refunds#1", doc_id="refunds", text="Refund Policy > Annual plans: Annual subscriptions ... 30 days.")]
    Chunk ids are "<doc_id>#<n>" and double as the citation key the model is told to quote.
    """
    # Pass 1: walk lines, remembering the latest "# " title and any "##"+ heading; emit (heading, paragraph) pairs.
    title, heading, blocks = doc_id, "", []
    for line in text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("#"):
            heading = line.lstrip("# ").strip()
        elif line.strip():
            blocks.append((heading, line.strip()))
    # Pass 2: greedily merge consecutive paragraphs under the same heading up to max_tokens.
    chunks: list[Chunk] = []
    buf, buf_head = "", ""

    def flush():
        """Emit the buffered paragraphs as one chunk (id numbered by emission order) and reset."""
        nonlocal buf, buf_head
        if buf:
            prefix = f"{title} > {buf_head}: " if buf_head else f"{title}: "
            chunks.append(Chunk(f"{doc_id}#{len(chunks) + 1}", doc_id, prefix + buf, {"title": title}))
        buf, buf_head = "", ""

    for head, para in blocks:
        if buf and (head != buf_head or  # never merge across headings: the prefix would mislabel the text
                     count_tokens(buf + para) > max_tokens):
            flush()
        buf_head = head
        buf = (buf + " " + para).strip()
    flush()
    return chunks


class BM25:
    """Okapi BM25 lexical scorer over pre-tokenised documents.

    Score(doc) = sum over query terms t of idf(t) * tf*(k1+1) / (tf + k1*(1 - b + b*len/avglen)).
    k1 caps the benefit of repeating a term; b controls length normalisation (0 = none, 1 = full).
    """

    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.tf = [Counter(d) for d in docs]
        self.avgdl = (sum(len(d) for d in docs) / len(docs)) if docs else 0.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        # "+1" inside the log keeps idf positive even for terms in most docs (small corpora).
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        """One score per document, in corpus order; 0.0 means no query term occurs in it."""
        out = []
        for tf, d in zip(self.tf, self.docs):
            s = 0.0
            for t in set(query):  # set(): a repeated query word must not double-count
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / (self.avgdl or 1)))
            out.append(s)
        return out


class HashEmbedder:
    """Offline stand-in for an embedding model (word + char-trigram feature hashing)."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        """Unit-length vector. Each word and each char-trigram is hashed to a bucket and +/-1 is
        added (the sign bit reduces collision bias). Trigrams share buckets between related words
        ("refund"/"refunds"), which is what gives this its paraphrase-ish matching.
        """
        v = [0.0] * self.dim
        for tok in tokenize(text):
            feats = [("w", tok)] + [("c", tok[i : i + 3]) for i in range(max(1, len(tok) - 2))]
            for kind, f in feats:
                h = int.from_bytes(hashlib.blake2b(f"{kind}:{f}".encode(), digest_size=8).digest(), "big")
                v[h % self.dim] += (1.0 if (h >> 63) & 1 else -1.0) * (1.0 if kind == "w" else 0.5)
        n = math.sqrt(sum(x * x for x in v)) or 1.0  # L2-normalise so a dot product IS cosine similarity
        return [x / n for x in v]


def _cos(a: list[float], b: list[float]) -> float:
    """Cosine similarity; a plain dot product because embed() already returns unit vectors."""
    return sum(x * y for x, y in zip(a, b))


@dataclass
class Hit:
    """One search result with the raw signals, so callers can threshold on them."""

    chunk: Chunk
    rrf: float  # fused rank score (for ordering only)
    bm25: float  # raw lexical score
    cosine: float  # raw vector similarity


class HybridRetriever:
    """Index over chunks; search() fuses BM25 and vector rankings with Reciprocal Rank Fusion."""

    def __init__(self, chunks: list[Chunk], embedder: HashEmbedder | None = None):
        self.chunks = chunks
        self.embedder = embedder or HashEmbedder()
        self.bm25 = BM25([tokenize(c.text) for c in chunks])
        self.vecs = [self.embedder.embed(c.text) for c in chunks]

    def search(self, query: str, k: int = 5, mode: str = "hybrid", rrf_k: int = 60) -> list[Hit]:
        """Top-k hits, best first. mode: "hybrid" | "bm25" | "dense" (the latter two exist for evals).

        RRF: each ranking gives a chunk 1/(rrf_k + rank); contributions add. Only ranks matter, so
        BM25 scores and cosines never need calibrating against each other. rrf_k=60 is the
        conventional damping constant. NOTE: `rrf` is for ordering only; use `.bm25` / `.cosine` to
        decide "is anything relevant at all" (see search_kb).
        """
        if not self.chunks:
            return []
        bm = self.bm25.scores(tokenize(query))
        qv = self.embedder.embed(query)
        cs = [_cos(qv, v) for v in self.vecs]
        order_bm = sorted(range(len(bm)), key=lambda i: -bm[i])
        order_cs = sorted(range(len(cs)), key=lambda i: -cs[i])
        rrf = [0.0] * len(self.chunks)
        if mode in ("hybrid", "bm25"):
            for r, i in enumerate(order_bm):
                if bm[i] > 0:  # a zero-score doc has no lexical "vote"
                    rrf[i] += 1 / (rrf_k + r + 1)
        if mode in ("hybrid", "dense"):
            for r, i in enumerate(order_cs):
                rrf[i] += 1 / (rrf_k + r + 1)
        top = sorted(range(len(rrf)), key=lambda i: -rrf[i])[:k]
        return [Hit(self.chunks[i], rrf[i], bm[i], cs[i]) for i in top]
