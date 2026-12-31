from unittest.mock import Mock

from hybrid import rrf, HybridIndex


def test_shared_candidate():

    lexical = [
        ("a", 50),
        ("b", 2)
    ]

    semantic = [
        ("b", 0.1)
    ]

    result = rrf(lexical, semantic)

    assert result[0] == (
        "b", 1 / 62 + 1 / 61
    )


def test_semantic_tie_break():

    lexical = [("a", 99)]
    semantic = [("b", 0.1)]

    result = rrf(
        lexical, semantic, top_k=1
    )

    assert result[0][0] == "b"


def test_one_source():

    assert rrf(
        [], [("b", 0.2)]
    ) == [("b", 1 / 61)]

    assert rrf(
        [("a", 3)], []
    ) == [("a", 1 / 61)]


def test_duplicates():

    lexical = [
        ("a", 3),
        ("a", 2)
    ]

    result = rrf(lexical, [])

    assert result == [("a", 1 / 61)]


def test_empty_results():

    assert rrf([], []) == []

    assert rrf(
        [("a", 1)], [], top_k=0
    ) == []


def test_hybrid_search():

    bm = Mock()
    sem = Mock()

    bm.search.return_value = [
        ("a", 5),
        ("b", 2)
    ]

    sem.search.return_value = [
        ("b", 0.8)
    ]

    index = HybridIndex(bm, sem)

    result = index.search(
        "test", top_k=1, depth=3
    )

    assert len(result) == 1
    assert result[0][0] == "b"

    bm.search.assert_called_once_with(
        "test", top_k=3
    )

    sem.search.assert_called_once_with(
        "test", top_k=3
    )