import os
from unittest.mock import patch

from memory import Memory
from store import MemoryStore
from pipeline import retrieve_claim_hints


def sample_store():

    store = MemoryStore()

    facts = [
        ("m1", "database", "PostgreSQL"),
        ("m2", "editor", "VS Code"),
        ("m3", "deployment", "Kubernetes"),
        ("m4", "beverage", "Coffee")
    ]

    for mid, predicate, value in facts:

        store.add(Memory(
            id=mid,
            subject="user",
            predicate=predicate,
            value=value,
            claim=f"I use {value}.",
            valid_from=1
        ))

    return store


@patch.dict(os.environ, {"EAMR_WRITE_TOP_K": "2"})
@patch("pipeline.shortlist")
def test_write_shortlisting(mock):

    store = sample_store()

    mock.return_value = [
        ("user", "database", "global"),
        ("user", "editor", "global")
    ]

    hints = retrieve_claim_hints(
        store, "I switched to MySQL.", 2
    )

    assert len(hints) == 2
    assert hints[0]["value"] == "PostgreSQL"
    assert hints[1]["value"] == "VS Code"

    mock.assert_called_once()


@patch.dict(os.environ, {"EAMR_WRITE_TOP_K": "0"})
@patch("pipeline.shortlist")
def test_write_retrieval_disabled(mock):

    store = sample_store()

    hints = retrieve_claim_hints(
        store, "I switched to MySQL.", 2
    )

    assert len(hints) == 4

    mock.assert_not_called()


@patch.dict(os.environ, {"EAMR_WRITE_TOP_K": "5"})
@patch("pipeline.shortlist")
def test_small_store_bypass(mock):

    store = sample_store()

    hints = retrieve_claim_hints(
        store, "I switched to MySQL.", 2
    )

    assert len(hints) == 4

    mock.assert_not_called()


@patch.dict(os.environ, {"EAMR_WRITE_TOP_K": "5"})
def test_retracted_memory_excluded():

    store = sample_store()

    store.get("m1").retracted = True

    hints = retrieve_claim_hints(
        store, "I switched to MySQL.", 2
    )

    assert len(hints) == 3

    assert all(
        h["value"] != "PostgreSQL"
        for h in hints
    )


@patch.dict(os.environ, {"EAMR_WRITE_TOP_K": "1"})
@patch("pipeline.shortlist")
def test_preserve_exception_group(mock):

    store = sample_store()

    store.add(Memory(
        id="m5",
        subject="user",
        predicate="deployment",
        value="Docker",
        claim="Use Docker for experiments.",
        conditions={"task": "experiment"},
        valid_from=2
    ))

    mock.return_value = [
        ("user", "deployment", "global")
    ]

    hints = retrieve_claim_hints(
        store, "Use Podman for testing.", 3
    )

    assert len(hints) == 2

    values = {h["value"] for h in hints}

    assert values == {"Kubernetes", "Docker"}


def test_empty_store():

    store = MemoryStore()

    hints = retrieve_claim_hints(
        store, "I prefer Python.", 1
    )

    assert hints == []