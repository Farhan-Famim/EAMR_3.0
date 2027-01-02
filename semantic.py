import numpy as np

from lexical import memory_text
from store import MemoryStore


def embed_batch(texts, model):
    """Generate and normalize embeddings for a batch of texts."""

    from ollama import embed

    response = embed(
        model=model,
        input=texts,
        truncate=False
    )

    vectors = np.asarray(
        response["embeddings"],
        dtype=np.float32
    )

    # Validate embedding dimensions
    if vectors.ndim != 2 or len(vectors) != len(texts):
        raise ValueError("Unexpected embedding shape")

    # L2 normalization
    norms = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True
    )

    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Invalid embedding")

    return vectors / norms


class SemanticIndex:

    def __init__(
        self,
        store: MemoryStore,
        t: int,
        scope: str | None = None,
        model: str = "all-minilm:22m"
    ):
        """Build a semantic index from valid memories."""

        self.model = model
        self.ids = []
        texts = []

        for m in store.memories.values():

            # Exclude invalid and retracted memories
            if not m.is_valid_at(t):
                continue

            # Optional scope filtering
            if scope is not None and m.scope not in (
                "global", scope
            ):
                continue

            self.ids.append(m.id)

            text = memory_text(m).replace("_", " ")
            texts.append(text)

        # V3.2: Incremental embedding caching
        previous = getattr(store, "_embedding_cache", {})

        # Cache keys include the model and searchable text
        keys = [(model, text) for text in texts]

        # Reuse embeddings for unchanged memories
        cache = {
            key: previous[key]
            for key in keys
            if key in previous
        }

        # Identify new or modified memory texts
        missing = list(dict.fromkeys(
            key for key in keys
            if key not in cache
        ))

        # Generate only missing embeddings
        for i in range(0, len(missing), 32):

            batch = missing[i:i + 32]

            vectors = embed_batch(
                [text for _, text in batch],
                model
            )

            for key, vector in zip(batch, vectors):
                cache[key] = vector.copy()

        # Reconstruct the matrix in memory ID order
        self.matrix = (
            np.vstack([cache[key] for key in keys])
            if keys else None
        )

        # Retain only embeddings used by the current index
        store._embedding_cache = cache

    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> list[tuple[str, float]]:
        """Retrieve memories using cosine similarity."""

        if (
            self.matrix is None
            or not query.strip()
            or top_k <= 0
        ):
            return []

        # Generate query embedding
        vector = embed_batch(
            [query.replace("_", " ")],
            self.model
        )[0]

        # Cosine similarity for normalized vectors
        scores = self.matrix @ vector

        hits = zip(self.ids, scores.tolist())

        return sorted(
            hits,
            key=lambda x: (-x[1], x[0])
        )[:top_k]