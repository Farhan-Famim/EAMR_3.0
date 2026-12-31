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