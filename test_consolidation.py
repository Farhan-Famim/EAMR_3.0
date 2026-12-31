from unittest.mock import patch

from memory import Memory
from store import MemoryStore
from pipeline import Decision, write_observation
from consolidate import merge_duplicate


def rule(mid, t, **kwargs):

    return Memory(
        id=mid,
        subject="user",
        predicate="editor",
        value="Vim",
        claim="I use Vim.",
        valid_from=t,
        recorded_at=t,
        evidence=[f"Session {t}: I use Vim."],
        **kwargs
    )


def test_repeated_evidence_is_unique():

    store = MemoryStore()

    old = rule("m1", 1)
    store.add(old)

    for mid in ("m2", "m3"):

        result = merge_duplicate(
            store, rule(mid, 2)
        )

        assert result is old

    assert len(old.evidence) == 2
    assert old.valid_from == 1
    assert old.recorded_at == 1


def test_preserve_scope_and_conditions():

    store = MemoryStore()
    store.add(rule("m1", 1))

    different_scope = rule(
        "m2", 2, scope="work"
    )

    different_condition = rule(
        "m3", 2, conditions={"task": "debug"}
    )

    assert merge_duplicate(store, different_scope) is None
    assert merge_duplicate(store, different_condition) is None


def test_protected_rules():

    protected = [
        {"parents": ["p"]},
        {"flagged": True},
        {"valid_until": 2},
        {"retracted": True}
    ]

    for attributes in protected:

        store = MemoryStore()

        old = rule("m1", 1, **attributes)
        store.add(old)

        result = merge_duplicate(
            store, rule("m2", 3)
        )

        assert result is None
        assert len(old.evidence) == 1


def test_conflicting_value():

    store = MemoryStore()
    store.add(rule("m1", 1))

    new = rule("m2", 2)
    new.value = "Emacs"

    assert merge_duplicate(store, new) is None


def test_write_consolidation():

    for op in ("noop", "refine"):

        store = MemoryStore()

        conditions = (
            {"task": "debug"} if op == "refine" else {}
        )

        old = rule("m1", 1, conditions=conditions)
        store.add(old)

        if conditions:
            default = rule("m0", 1)
            default.value = "Emacs"
            store.add(default)

        target = "m0" if conditions else "m1"

        claim = {
            "subject": "user",
            "predicate": "editor",
            "value": "Vim",
            "scope": "global",
            "conditions": conditions
        }

        with patch(
            "pipeline.extract_claim",
            return_value=claim
        ), patch(
            "pipeline.decide",
            return_value=Decision(op, target)
        ):

            decision = write_observation(
                store, "I use Vim.", 2, "m2"
            )

        assert decision == Decision("noop", "m1")
        assert "m2" not in store.memories
        assert len(old.evidence) == 2