from lexical import BM25Index
from memory import Memory
from store import MemoryStore


def sample_store():

    store = MemoryStore()

    store.add(Memory(
        id="m1",
        subject="user",
        predicate="deployment_tool",
        value="Kubernetes",
        claim="Deploy with Kubernetes.",
        valid_until=5
    ))

    store.add(Memory(
        id="m2",
        subject="user",
        predicate="deployment_tool",
        value="Docker",
        claim="Deploy with Docker.",
        valid_from=5
    ))

    store.add(Memory(
        id="m3",
        subject="user",
        predicate="deployment_tool",
        value="Podman",
        claim="Deploy with Podman.",
        scope="project:atlas",
        conditions={"task_type": "prototype"}
    ))

    return store


def test_ranking():

    index = BM25Index(sample_store(), 6)

    hits = index.search(
        "DEPLOY with Docker!", top_k=1
    )

    assert len(hits) == 1
    assert hits[0][0] == "m2"


def test_history():

    store = sample_store()

    assert BM25Index(store, 4).search("Kubernetes")
    assert not BM25Index(store, 4).search("Docker")
    assert not BM25Index(store, 5).search("Kubernetes")


def test_retraction():

    store = sample_store()

    store.get("m2").retracted = True

    assert not BM25Index(store, 6).search("Docker")


def test_scope():

    store = sample_store()

    beta = BM25Index(store, 6, "project:beta")
    atlas = BM25Index(store, 6, "project:atlas")

    assert not beta.search("Podman")
    assert atlas.search("Docker")


def test_structured_fields():

    index = BM25Index(sample_store(), 6)

    assert index.search("prototype")[0][0] == "m3"

    assert len(index.search("deployment tool")) == 2


def test_empty_results():

    empty = BM25Index(MemoryStore(), 1)

    assert not empty.search("Docker")

    index = BM25Index(sample_store(), 6)

    assert not index.search("   ")
    assert not index.search("unrelated")
    assert not index.search("Docker", top_k=0)