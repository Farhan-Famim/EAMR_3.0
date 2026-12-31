def rrf(
    lexical: list[tuple[str, float]],
    semantic: list[tuple[str, float]],
    top_k: int = 5,
    k: int = 60
) -> list[tuple[str, float]]:
    """Combine lexical and semantic rankings using RRF."""

    if k < 0:
        raise ValueError("k must be non-negative")

    if top_k <= 0:
        return []

    scores = {}
    semantic_rank = {}

    for source, hits in enumerate((lexical, semantic)):

        seen = set()

        for mid, _ in hits:

            # Prevent duplicate contributions from one source
            if mid in seen:
                continue

            seen.add(mid)

            rank = len(seen)

            scores[mid] = (
                scores.get(mid, 0.0)
                + 1 / (k + rank)
            )

            if source == 1:
                semantic_rank[mid] = rank

    # Rank by RRF score, semantic rank and memory ID
    return sorted(
        scores.items(),
        key=lambda x: (
            -x[1],
            semantic_rank.get(x[0], float("inf")),
            x[0]
        )
    )[:top_k]


class HybridIndex:

    def __init__(self, lexical, semantic):
        """Combine existing lexical and semantic indexes."""

        self.lexical = lexical
        self.semantic = semantic

    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        depth: int = 20,
        k: int = 60
    ) -> list[tuple[str, float]]:
        """Retrieve and fuse candidates from both indexes."""

        if not query.strip() or top_k <= 0:
            return []

        if depth < 1:
            raise ValueError("depth must be positive")

        return rrf(
            self.lexical.search(query, top_k=depth),
            self.semantic.search(query, top_k=depth),
            top_k=top_k,
            k=k
        )