import re
from collections import Counter, defaultdict
from math import log1p

from memory import Memory
from store import MemoryStore


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase searchable tokens."""

    return re.findall(r"[^\W_]+", text.casefold())


def memory_text(m: Memory) -> str:
    """Convert a structured memory into searchable text."""

    conditions = " ".join(
        f"{k} {v}" for k, v in m.conditions.items()
    )

    return (
        f"{m.subject} {m.predicate} {m.value} "
        f"{m.claim} {m.scope} {conditions}"
    )


class BM25Index:

    def __init__(
        self,
        store: MemoryStore,
        t: int,
        scope: str | None = None
    ):
        """Build a lexical index from valid memories."""

        self.postings = defaultdict(dict)
        self.lengths = {}

        for m in store.memories.values():

            # Exclude invalid and retracted memories
            if not m.is_valid_at(t):
                continue

            # Optional scope filtering
            if scope is not None and m.scope not in (
                "global", scope
            ):
                continue

            tokens = tokenize(memory_text(m))

            if not tokens:
                continue

            self.lengths[m.id] = len(tokens)

            # Build inverted index
            for term, count in Counter(tokens).items():
                self.postings[term][m.id] = count

        self.n = len(self.lengths)

        self.avg_len = (
            sum(self.lengths.values()) / max(1, self.n)
        )

    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> list[tuple[str, float]]:
        """Return ranked memory IDs and BM25 scores."""

        if not self.n or top_k <= 0:
            return []

        k1 = 1.5
        b = 0.75

        scores = defaultdict(float)

        for term in dict.fromkeys(tokenize(query)):

            hits = self.postings.get(term, {})

            df = len(hits)

            # Inverse document frequency
            idf = log1p(
                (self.n - df + 0.5) / (df + 0.5)
            )

            for mid, tf in hits.items():

                ratio = self.lengths[mid] / self.avg_len

                norm = k1 * (1 - b + b * ratio)

                scores[mid] += (
                    idf * tf * (k1 + 1) / (tf + norm)
                )

        # Highest score first, memory ID breaks ties
        return sorted(
            scores.items(),
            key=lambda x: (-x[1], x[0])
        )[:top_k]