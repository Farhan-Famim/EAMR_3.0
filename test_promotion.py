from operators import promote, retract
from read import recall

from memory import Memory
from store import MemoryStore

from unittest.mock import patch
from readside import answer_question

def make_exception():
    return Memory(
        id="m1",
        subject="user",
        predicate="deploys_on",
        value="Docker",
        claim="For experiments, use Docker.",
        conditions={"task_type": "experiment"},
        valid_from=1,
        recorded_at=1
    )


def test_promotion_threshold():

    store = MemoryStore()
    rule = make_exception()

    tasks = [
        "experiment",
        "experiment",
        "production",
        "experiment",
        "experiment"
    ]

    for t, task in enumerate(tasks, start=1):
        store.record_interaction(
            rule, {"task_type": task}, t
        )

    assert store.promotion_ready(rule, 5)


def test_insufficient_matches():

    store = MemoryStore()
    rule = make_exception()

    tasks = [
        "experiment",
        "production",
        "production",
        "experiment",
        "experiment"
    ]

    for t, task in enumerate(tasks, start=1):
        store.record_interaction(
            rule, {"task_type": task}, t
        )

    assert not store.promotion_ready(rule, 5)


def test_incomplete_window():

    store = MemoryStore()
    rule = make_exception()

    for t in range(1, 5):
        store.record_interaction(
            rule, {"task_type": "experiment"}, t
        )

    assert not store.promotion_ready(rule, 4)


def test_sliding_window():

    store = MemoryStore()
    rule = make_exception()

    for t in range(1, 6):
        store.record_interaction(
            rule, {"task_type": "experiment"}, t
        )

    assert store.promotion_ready(rule, 5)

    for t in range(6, 8):
        store.record_interaction(
            rule, {"task_type": "production"}, t
        )

    assert not store.promotion_ready(rule, 7)


def test_retracted_memory_cannot_promote():

    store = MemoryStore()
    rule = make_exception()

    for t in range(1, 6):
        store.record_interaction(
            rule, {"task_type": "experiment"}, t
        )

    rule.retracted = True

    assert not store.promotion_ready(rule, 5)


def test_history_survives_session_end():

    store = MemoryStore()
    rule = make_exception()

    for t in range(1, 6):
        store.record_interaction(
            rule, {"task_type": "experiment"}, t
        )
        store.end_session()

    assert store.promotion_ready(rule, 5)


def test_scope_isolation():

    store = MemoryStore()
    rule = make_exception()

    other = make_exception()
    other.id = "m2"
    other.scope = "project:beta"

    for t in range(1, 6):
        store.record_interaction(
            other, {"task_type": "experiment"}, t
        )

    assert not store.promotion_ready(rule, 5)

def make_promotion_store():

    store = MemoryStore()

    default = Memory(
        id="m2",
        subject="user",
        predicate="deploys_on",
        value="Kubernetes",
        claim="We deploy everything on Kubernetes.",
        valid_from=1,
        recorded_at=1
    )

    exception = make_exception()
    exception.evidence = ["Docker used for experiments."]

    store.add(default)
    store.add(exception)

    for t in range(1, 6):
        context = (
            {"task_type": "experiment"}
            if t != 3
            else {"task_type": "production"}
        )

        store.record_interaction(exception, context, t)

    return store, default, exception


def test_successful_promotion():

    store, default, exception = make_promotion_store()

    promoted = promote(store, exception, 6)

    assert promoted is not None
    assert promoted.value == "Docker"
    assert promoted.is_default()
    assert promoted.valid_from == 6
    assert promoted.id in store.memories


def test_promotion_preserves_history():

    store, default, exception = make_promotion_store()

    promote(store, exception, 6)

    assert default.valid_until == 6
    assert exception.valid_until == 6

    assert not default.retracted
    assert not exception.retracted

    historical = recall(
        store, "user", "deploys_on", t=4
    )

    assert historical.value == "Kubernetes"

    historical_exception = recall(
        store,
        "user",
        "deploys_on",
        context={"task_type": "experiment"},
        t=4
    )

    assert historical_exception.value == "Docker"


def test_recall_after_promotion():

    store, default, exception = make_promotion_store()

    promote(store, exception, 6)

    result = recall(
        store, "user", "deploys_on", t=7
    )

    assert result.value == "Docker"
    assert result.is_default()


def test_promotion_preserves_evidence():

    store, default, exception = make_promotion_store()

    promoted = promote(store, exception, 6)

    assert exception.id in promoted.parents
    assert exception.evidence[0] in promoted.evidence
    assert promoted.evidence is not exception.evidence


def test_promotion_resets_history():

    store, default, exception = make_promotion_store()

    promote(store, exception, 6)

    key = ("user", "deploys_on", "global")

    assert key not in store.history


def test_prevent_duplicate_promotion():

    store, default, exception = make_promotion_store()

    promote(store, exception, 6)

    second = promote(store, exception, 7)

    assert second is None
    assert len(store.memories) == 3


def test_retraction_propagates_to_promoted_memory():

    store, default, exception = make_promotion_store()

    promoted = promote(store, exception, 6)

    retract(store, exception)

    assert promoted.retracted


def test_promotion_without_default():

    store = MemoryStore()
    exception = make_exception()

    store.add(exception)

    for t in range(1, 6):
        store.record_interaction(
            exception,
            {"task_type": "experiment"},
            t
        )

    assert promote(store, exception, 6) is None
    assert exception.valid_until is None


def test_ineligible_promotion_preserves_state():

    store, default, exception = make_promotion_store()

    store.history.clear()

    result = promote(store, exception, 6)

    assert result is None
    assert default.valid_until is None
    assert exception.valid_until is None
    assert len(store.memories) == 2

def run_interactions(store, tasks, track_usage=True):

    results = []

    with patch("readside.choose_fact") as choose, \
         patch("readside.situation_context") as situation:

        choose.return_value = (
            "user", "deploys_on", "global"
        )

        for t, task in enumerate(tasks, start=1):

            situation.return_value = {
                "task_type": task
            }

            result, _, _ = answer_question(
                store,
                "Where should I deploy?",
                t,
                track_usage=track_usage
            )

            results.append(result.answer)

    return results


def test_automatic_promotion():

    store, default, exception = make_promotion_store()
    store.history.clear()

    tasks = [
        "experiment",
        "experiment",
        "production",
        "experiment",
        "experiment"
    ]

    results = run_interactions(store, tasks)

    assert results[-1].value == "Docker"
    assert results[-1].is_default()
    assert default.valid_until == 5
    assert exception.valid_until == 5
    assert len(store.memories) == 3


def test_promotion_disabled():

    store, default, exception = make_promotion_store()
    store.history.clear()

    tasks = ["experiment"] * 5

    run_interactions(store, tasks, track_usage=False)

    assert default.valid_until is None
    assert exception.valid_until is None
    assert len(store.memories) == 2
    assert not store.history


def test_no_automatic_promotion_below_threshold():

    store, default, exception = make_promotion_store()
    store.history.clear()

    tasks = [
        "experiment",
        "production",
        "production",
        "experiment",
        "experiment"
    ]

    run_interactions(store, tasks)

    assert default.valid_until is None
    assert exception.valid_until is None
    assert len(store.memories) == 2


def test_automatic_promotion_on_default_interaction():

    store, default, exception = make_promotion_store()
    store.history.clear()

    tasks = [
        "experiment",
        "experiment",
        "experiment",
        "experiment",
        "production"
    ]

    results = run_interactions(store, tasks)

    assert results[-1].value == "Docker"
    assert results[-1].is_default()
    assert default.valid_until == 5


def test_automatic_promotion_preserves_history():

    store, default, exception = make_promotion_store()
    store.history.clear()

    run_interactions(store, ["experiment"] * 5)

    past = recall(
        store, "user", "deploys_on", t=3
    )

    current = recall(
        store, "user", "deploys_on", t=6
    )

    assert past.value == "Kubernetes"
    assert current.value == "Docker"