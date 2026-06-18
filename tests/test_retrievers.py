from hybril_routing.eval import build_retrievers, make_demo_dataset


def test_retrievers_cover_the_expected_demo_queries() -> None:
    examples, passages = make_demo_dataset()
    retrievers = build_retrievers(passages, use_parametric_llm=False)

    bm25_hits = retrievers["bm25"].retrieve(examples[0].query, top_k=1)
    dense_hits = retrievers["dense"].retrieve(examples[1].query, top_k=1)
    graph_hits = retrievers["graph"].retrieve(examples[2].query, top_k=1)
    parametric_hits = retrievers["parametric"].retrieve(examples[3].query, top_k=1)

    assert bm25_hits and bm25_hits[0].id == "p1"
    assert dense_hits and dense_hits[0].id == "p1"
    assert graph_hits and graph_hits[0].id == "p2"
    assert parametric_hits == []
