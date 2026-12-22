import uuid

from contract_intel.retrieval.search import build_keyword_query, reciprocal_rank_fusion


def _ids(n: int) -> list[uuid.UUID]:
    return [uuid.uuid4() for _ in range(n)]


def test_item_ranked_well_in_both_lists_beats_item_ranked_first_in_one() -> None:
    a, b, c = _ids(3)
    fused = reciprocal_rank_fusion([[a, b], [c, b]])
    assert [item for item, _ in fused][0] == b  # 2nd in both beats 1st in only one


def test_order_within_a_single_list_is_preserved() -> None:
    a, b, c = _ids(3)
    assert [i for i, _ in reciprocal_rank_fusion([[a, b, c]])] == [a, b, c]


def test_scores_depend_on_position_only() -> None:
    a, b = _ids(2)
    (first, s1), (second, s2) = reciprocal_rank_fusion([[a, b]])
    assert s1 > s2 > 0


def test_empty_input() -> None:
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_keyword_query_ors_the_words_and_deduplicates() -> None:
    assert build_keyword_query("Notice period, notice for termination?") == (
        "notice | period | for | termination"
    )


def test_keyword_query_strips_syntax_characters() -> None:
    assert build_keyword_query("a & b | (c) ! 'drop table'; --") == "drop | table"


def test_keyword_query_with_no_usable_words_is_none() -> None:
    assert build_keyword_query("?! - &") is None
