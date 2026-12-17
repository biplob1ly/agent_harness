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

# A "word" = a maximal run of lowercase letters/digits ("api-key" -> "api", "key"; "30-day" -> "30", "day").
_TOKEN = re.compile(r"[a-z0-9]+")
# Stop-words: very common words that carry no topic signal. Dropping them keeps them from dominating BM25
# and the hashed vectors (e.g. "what is the refund window" -> ["refund", "window"]).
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

    # Unique id, "<doc_id>#<n>"; doubles as the citation key the model quotes. e.g. "refunds#1"
    id: str
    # Source document (file stem). e.g. "refunds"
    doc_id: str
    # Searchable text WITH its heading prefix. e.g. "Refund Policy > Annual plans: Annual subscriptions ... 30 days."
    text: str
    # Free-form extras. e.g. {"title": "Refund Policy"}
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
        # docs: token lists, one per document. k1: term-frequency saturation (higher = repeats matter longer),
        # typical 1.2-2.0;  b: length normalisation, 0..1 (0.75 standard).
        self.docs, self.k1, self.b = docs, k1, b
        # tf[i][term] = how many times `term` occurs in document i. e.g. tf[0]["refund"] == 2
        self.tf = [Counter(d) for d in docs]
        # avgdl: average document length in tokens. e.g. docs of 10, 20 and 30 tokens -> 20.0
        self.avgdl = (sum(len(d) for d in docs) / len(docs)) if docs else 0.0
        # df[term] = number of documents containing the term (set(d) so repeats within one doc count once).
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        # idf (inverse document frequency): rare terms are more informative than common ones.
        #   idf = ln(1 + (n - df + 0.5) / (df + 0.5))        (n = number of documents, df as above; +0.5 smooths zeros)
        # n=3: term in 1 doc -> ln(1 + 2.5/1.5) = 0.98;  in 3 docs -> ln(1 + 0.5/3.5) = 0.13. A word that is in EVERY
        # document still scores slightly > 0 thanks to the leading "1 +" (the classic formula can go negative).
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        """One score per document, in corpus order; 0.0 means no query term occurs in it."""
        out = []
        for tf, d in zip(self.tf, self.docs):
            s = 0.0
            for t in set(query):  # set(): a repeated query word must not double-count
                if t in tf:
                    f = tf[t]  # occurrences of the term in this doc
                    # BM25 term score = idf * f*(k1+1) / (f + k1*(1 - b + b*len/avgdl)):
                    #  - numerator/denominator saturate: the 5th repeat of a word adds far less than the 1st (limit k1+1);
                    #  - the length factor (1 - b + b*len/avgdl) is 1 for an average doc, >1 for a long one (penalised
                    #    because long docs mention words by chance), <1 for a short one (boosted).
                    # Example: idf 0.98, f=2, k1=1.4, average length -> 0.98 * 2*2.4 / (2+1.4) = 1.38.
                    # `or 1` avoids division by zero on an empty corpus.
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / (self.avgdl or 1)))
            out.append(s)
        return out


class HashEmbedder:
    """Offline stand-in for an embedding model (word + char-trigram feature hashing)."""

    def __init__(self, dim: int = 512):
        # dim: number of hash buckets = vector length. More buckets = fewer collisions but bigger vectors. e.g. 512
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
                # h: a stable 64-bit hash of the feature (blake2b, NOT Python's hash(), which changes per process).
                h = int.from_bytes(hashlib.blake2b(f"{kind}:{f}".encode(), digest_size=8).digest(), "big")
                # Feature hashing ("hashing trick"): the low bits pick the bucket (h % dim); the top bit (h >> 63)
                # picks +1 or -1 so unrelated features that collide tend to cancel instead of always adding up.
                # Whole words weigh 1.0, trigrams 0.5, so exact word matches dominate fuzzy trigram overlap.
                # e.g. "refunds" -> features w:refund, c:ref, c:efu, c:fun, c:und (stemmed first, then trigrams).
                v[h % self.dim] += (1.0 if (h >> 63) & 1 else -1.0) * (1.0 if kind == "w" else 0.5)
        n = math.sqrt(sum(x * x for x in v)) or 1.0  # L2-normalise so a dot product IS cosine similarity
        return [x / n for x in v]


def _cos(a: list[float], b: list[float]) -> float:
    """Cosine similarity; a plain dot product because embed() already returns unit vectors."""
    return sum(x * y for x, y in zip(a, b))


@dataclass
class Hit:
    """One search result with the raw signals, so callers can threshold on them."""

    # The matched passage.
    chunk: Chunk
    # Fused rank score: sum of 1/(rrf_k + rank) over rankings. ORDERING ONLY, not a confidence. e.g. 0.0328 (rank 1 in both)
    rrf: float
    # Raw BM25 score: 0 = no shared words; ~1+ = a real match, unbounded above. e.g. 3.41
    bm25: float
    # Raw cosine similarity of unit vectors, -1..1 (here mostly 0..1). e.g. 0.62
    cosine: float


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
        # Three parallel lists indexed by chunk position: bm (lexical score), cs (cosine). `order_*` are chunk indexes
        # sorted best-first; a chunk's RANK is its position in that list (0 = best).
        bm = self.bm25.scores(tokenize(query))
        qv = self.embedder.embed(query)
        cs = [_cos(qv, v) for v in self.vecs]
        order_bm = sorted(range(len(bm)), key=lambda i: -bm[i])
        order_cs = sorted(range(len(cs)), key=lambda i: -cs[i])
        rrf = [0.0] * len(self.chunks)
        if mode in ("hybrid", "bm25"):
            for r, i in enumerate(order_bm):
                if bm[i] > 0:  # a zero-score doc has no lexical "vote"
                    # Reciprocal Rank Fusion: each ranking adds 1/(rrf_k + rank), rank counted from 1 (r + 1).
                    # rrf_k=60 flattens the curve: rank 1 -> 1/61 = 0.0164, rank 2 -> 0.0161, rank 10 -> 0.0143, so a
                    # big agreement across rankings beats one lone top spot.
                    # Example: rank 1 in BOTH lists -> 2/61 = 0.0328; rank 1 in one and rank 10 in the other
                    # -> 1/61 + 1/70 = 0.0307; rank 1 in one and absent from the other -> 0.0164.
                    rrf[i] += 1 / (rrf_k + r + 1)
        if mode in ("hybrid", "dense"):
            for r, i in enumerate(order_cs):
                rrf[i] += 1 / (rrf_k + r + 1)
        top = sorted(range(len(rrf)), key=lambda i: -rrf[i])[:k]
        return [Hit(self.chunks[i], rrf[i], bm[i], cs[i]) for i in top]
