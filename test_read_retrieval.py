import os
from unittest.mock import patch

from memory import Memory
from store import MemoryStore
from readside import choose_fact


def sample():

    store = MemoryStore()

    for mid, pred in [
        ("a", "drink"),
        ("b", "editor"),
        ("c", "database")
    ]:

        store.add(Memory(
            id=mid,
            subject="user",
            predicate=pred,
            value=pred,
            claim=pred
        ))

    store.add(Memory(
        id="d",
        subject="user",
        predicate="drink",
        value="tea",
        claim="Tea at night",
        conditions={"time": "night"}
    ))

    return store


@patch.dict(os.environ, {"EAMR_READ_TOP_K": "2"})
@patch("readside.SemanticIndex")
@patch("readside.HybridIndex")
@patch("readside.ask_json", return_value={"choice": "1"})
def test_group_retrieval(ask, hybrid, semantic):

    store = sample()

    hybrid.return_value.search.return_value = [
        ("d", 3),
        ("a", 2),
        ("b", 1)
    ]

    selected = choose_fact(
        store, "Evening drink?", 1
    )

    assert selected == ("user", "drink", "global")

    prompt = ask.call_args.args[0]

    # Both default and exception should remain available
    assert "tea" in prompt
    assert "drink; tea" in prompt

    # Only two groups should be presented
    assert "editor" in prompt
    assert "database" not in prompt


@patch.dict(os.environ, {"EAMR_READ_TOP_K": "2"})
@patch("readside.SemanticIndex")
@patch("readside.HybridIndex")
@patch("readside.ask_json", return_value={"choice": "none"})
def test_cache_refresh(ask, hybrid, semantic):

    store = sample()

    hybrid.return_value.search.return_value = []

    choose_fact(store, "A", 1)
    choose_fact(store, "B", 2)

    # Reuse the existing index
    assert semantic.call_count == 1

    store.get("d").retracted = True

    choose_fact(store, "C", 3)

    # Retraction must trigger index rebuilding
    assert semantic.call_count == 2

    assert "tea" not in ask.call_args.args[0]


@patch.dict(os.environ, {"EAMR_READ_TOP_K": "0"})
@patch("readside.SemanticIndex")
@patch("readside.ask_json", return_value={"choice": "none"})
def test_baseline_mode(ask, semantic):

    result = choose_fact(sample(), "test", 1)

    assert result is None

    semantic.assert_not_called()

    assert "database" in ask.call_args.args[0]

@patch.dict(os.environ, {"EAMR_READ_TOP_K": "2"})
@patch("readside.SemanticIndex")
@patch("readside.ask_json", return_value={"choice": "none"})
def test_retrieval_failure_fallback(ask, semantic):

    import pytest

    semantic.side_effect = ConnectionError(
        "Embedding service unavailable"
    )

    with pytest.warns(UserWarning):

        result = choose_fact(sample(), "test", 1)

    assert result is None

    prompt = ask.call_args.args[0]

    assert "database" in prompt
    assert "editor" in prompt
    assert "tea" in prompt


@patch.dict(os.environ, {"EAMR_READ_TOP_K": "5"})
@patch("readside.SemanticIndex")
@patch("readside.ask_json", return_value={"choice": "none"})
def test_small_store_bypass(ask, semantic):

    choose_fact(sample(), "test", 1)

    semantic.assert_not_called()