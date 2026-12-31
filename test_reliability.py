import pytest

from unittest.mock import patch, MagicMock
from llm import ask_json, StructuredOutputError

from memory import Memory
from store import MemoryStore
from pipeline import write_observation, retry_pending
from read import recall

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {
            "type": "string",
            "enum": ["yes", "no"]
        }
    },
    "required": ["answer"]
}


def mock_response(content):

    response = MagicMock()
    response.message.content = content

    return response


@patch("llm.chat")
def test_valid_response(mock_chat):

    mock_chat.return_value = mock_response(
        '{"answer": "yes"}'
    )

    result = ask_json("Test", SCHEMA)

    assert result == {"answer": "yes"}
    assert mock_chat.call_count == 1


@patch("llm.chat")
def test_invalid_json_retry(mock_chat):

    mock_chat.side_effect = [
        mock_response("invalid JSON"),
        mock_response('{"answer": "yes"}')
    ]

    result = ask_json("Test", SCHEMA)

    assert result["answer"] == "yes"
    assert mock_chat.call_count == 2


@patch("llm.chat")
def test_missing_field_retry(mock_chat):

    mock_chat.side_effect = [
        mock_response('{}'),
        mock_response('{"answer": "no"}')
    ]

    result = ask_json("Test", SCHEMA)

    assert result["answer"] == "no"
    assert mock_chat.call_count == 2


@patch("llm.chat")
def test_invalid_enum_retry(mock_chat):

    mock_chat.side_effect = [
        mock_response('{"answer": "maybe"}'),
        mock_response('{"answer": "yes"}')
    ]

    result = ask_json("Test", SCHEMA)

    assert result["answer"] == "yes"
    assert mock_chat.call_count == 2


@patch("llm.chat")
def test_empty_response_retry(mock_chat):

    mock_chat.side_effect = [
        mock_response(""),
        mock_response('{"answer": "no"}')
    ]

    result = ask_json("Test", SCHEMA)

    assert result["answer"] == "no"
    assert mock_chat.call_count == 2


@patch("llm.chat")
def test_retry_exhausted(mock_chat):

    mock_chat.return_value = mock_response(
        "invalid JSON"
    )

    with pytest.raises(StructuredOutputError):
        ask_json("Test", SCHEMA)

    assert mock_chat.call_count == 2

def make_test_claim():

    return {
        "subject": "user",
        "predicate": "database",
        "value": "PostgreSQL",
        "conditions": {},
        "scope": "global"
    }


@patch("pipeline.extract_claim")
def test_extraction_failure_fallback(mock_extract):

    store = MemoryStore()

    mock_extract.side_effect = StructuredOutputError(
        "Extraction failed"
    )

    decision = write_observation(
        store, "I use PostgreSQL.", 1, "m1"
    )

    assert decision.op == "pending"
    assert "m1" in store.pending
    assert store.pending["m1"]["stage"] == "extract"
    assert len(store.memories) == 0


@patch("pipeline.decide")
@patch("pipeline.extract_claim")
def test_decision_failure_preserves_memory(
    mock_extract, mock_decide
):

    store = MemoryStore()

    old = Memory(
        id="m1",
        subject="user",
        predicate="database",
        value="MySQL",
        claim="I use MySQL.",
        valid_from=1,
        recorded_at=1
    )

    store.add(old)

    mock_extract.return_value = make_test_claim()

    mock_decide.side_effect = StructuredOutputError(
        "Classification failed"
    )

    decision = write_observation(
        store, "I switched to PostgreSQL.", 2, "m2"
    )

    assert decision.op == "pending"
    assert old.valid_until is None
    assert not old.retracted
    assert len(store.memories) == 1
    assert store.pending["m2"]["candidate"].value == "PostgreSQL"


@patch("pipeline.extract_claim")
def test_pending_excluded_from_recall(mock_extract):

    store = MemoryStore()

    mock_extract.side_effect = StructuredOutputError(
        "Invalid output"
    )

    write_observation(
        store, "I use PostgreSQL.", 1, "m1"
    )

    result = recall(
        store, "user", "database", t=2
    )

    assert result is None


@patch("pipeline.extract_claim")
def test_pending_survives_session(mock_extract):

    store = MemoryStore()

    mock_extract.side_effect = StructuredOutputError(
        "Invalid output"
    )

    write_observation(
        store, "I use PostgreSQL.", 1, "m1"
    )

    store.end_session()

    assert "m1" in store.pending


@patch("pipeline.extract_claim")
def test_successful_pending_retry(mock_extract):

    store = MemoryStore()

    mock_extract.side_effect = [
        StructuredOutputError("Invalid output"),
        make_test_claim()
    ]

    write_observation(
        store, "I use PostgreSQL.", 1, "m1"
    )

    decision = retry_pending(store, "m1", 2)

    assert decision.op == "add"
    assert "m1" not in store.pending
    assert store.get("m1").value == "PostgreSQL"


@patch("pipeline.extract_claim")
def test_failed_pending_retry(mock_extract):

    store = MemoryStore()

    mock_extract.side_effect = StructuredOutputError(
        "Invalid output"
    )

    write_observation(
        store, "I use PostgreSQL.", 1, "m1"
    )

    decision = retry_pending(store, "m1", 2)

    assert decision.op == "pending"
    assert "m1" in store.pending
    assert store.pending["m1"]["t"] == 1
    assert len(store.memories) == 0


@patch("pipeline.extract_claim")
def test_continue_after_failure(mock_extract):

    store = MemoryStore()

    mock_extract.side_effect = [
        StructuredOutputError("Invalid output"),
        make_test_claim()
    ]

    first = write_observation(
        store, "An unresolved observation.", 1, "m1"
    )

    second = write_observation(
        store, "I use PostgreSQL.", 2, "m2"
    )

    assert first.op == "pending"
    assert second.op == "add"
    assert "m1" in store.pending
    assert "m2" in store.memories


@patch("consolidate.derive_memory")
def test_derived_memory_failure(mock_derive):

    store = MemoryStore()

    mock_derive.side_effect = StructuredOutputError(
        "Parent selection failed"
    )

    decision = write_observation(
        store,
        "The user prefers relational databases.",
        1,
        "m1",
        derived=True
    )

    assert decision.op == "pending"
    assert store.pending["m1"]["stage"] == "derive"
    assert len(store.memories) == 0