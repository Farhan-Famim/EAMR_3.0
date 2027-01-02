import numpy as np
from memory import Memory

from unittest.mock import patch

from semantic import SemanticIndex
from test_lexical import sample_store
from store import MemoryStore


def fake_embed(*, model, input, truncate):
    """Simulate embedding model responses."""

    return {
        "embeddings": [
            [2, 0]
            if "Docker" in text or text == "containers"
            else [0, 8]
            for text in input
        ]
    }


@patch("ollama.embed", side_effect=fake_embed)
def test_semantic_ranking(mock):

    index = SemanticIndex(sample_store(), 6)

    results = index.search("containers", top_k=1)

    assert results == [("m2", 1.0)]

    index.search("another query")

    # One indexing call and two query calls
    assert mock.call_count == 3


@patch("ollama.embed", side_effect=fake_embed)
def test_semantic_history(mock):

    index = SemanticIndex(sample_store(), 4)

    assert set(index.ids) == {"m1", "m3"}


@patch("ollama.embed", side_effect=fake_embed)
def test_semantic_scope(mock):

    index = SemanticIndex(
        sample_store(), 6, "project:beta"
    )

    assert index.ids == ["m2"]


@patch("ollama.embed", side_effect=fake_embed)
def test_semantic_retraction(mock):

    store = sample_store()

    store.get("m2").retracted = True

    index = SemanticIndex(store, 6)

    assert index.ids == ["m3"]


@patch("ollama.embed")
def test_semantic_empty(mock):

    index = SemanticIndex(MemoryStore(), 6)

    assert index.search("test") == []

    mock.assert_not_called()


@patch("ollama.embed", side_effect=fake_embed)
def test_semantic_blank_query(mock):

    index = SemanticIndex(sample_store(), 6)

    assert index.search("   ") == []
    assert index.search("containers", top_k=0) == []

    assert mock.call_count == 1

@patch("ollama.embed", side_effect=fake_embed)
def test_embedding_cache_reuse(mock):

    store = sample_store()

    first = SemanticIndex(store, 6)
    second = SemanticIndex(store, 6)

    assert mock.call_count == 1

    assert np.array_equal(
        first.matrix,
        second.matrix
    )


@patch("ollama.embed", side_effect=fake_embed)
def test_incremental_embedding_add(mock):

    store = sample_store()

    SemanticIndex(store, 6)

    store.add(Memory(
        id="m4",
        subject="user",
        predicate="database",
        value="PostgreSQL",
        claim="I use PostgreSQL.",
        valid_from=7
    ))

    index = SemanticIndex(store, 7)

    assert mock.call_count == 2

    # Only the newly added memory is embedded
    batch = mock.call_args.kwargs["input"]

    assert len(batch) == 1
    assert "PostgreSQL" in batch[0]
    assert "m4" in index.ids


@patch("ollama.embed", side_effect=fake_embed)
def test_cache_modified_memory(mock):

    store = sample_store()

    SemanticIndex(store, 6)

    store.get("m2").scope = "project:beta"

    SemanticIndex(store, 6)

    assert mock.call_count == 2

    batch = mock.call_args.kwargs["input"]

    assert len(batch) == 1
    assert "project:beta" in batch[0]


@patch("ollama.embed", side_effect=fake_embed)
def test_cache_retraction(mock):

    store = sample_store()

    SemanticIndex(store, 6)

    store.get("m2").retracted = True

    index = SemanticIndex(store, 6)

    # Remaining memory already has an embedding
    assert mock.call_count == 1

    assert "m2" not in index.ids
    assert len(store._embedding_cache) == 1


@patch("ollama.embed", side_effect=fake_embed)
def test_cache_model_change(mock):

    store = sample_store()

    SemanticIndex(
        store, 6,
        model="all-minilm:22m"
    )

    SemanticIndex(
        store, 6,
        model="different-model"
    )

    assert mock.call_count == 2

    batch = mock.call_args.kwargs["input"]

    assert len(batch) == 2