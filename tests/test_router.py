from hybril_routing.eval import build_retrievers, evaluate_router, make_demo_dataset
from hybril_routing.router import StrategyRouter, heuristic_strategy


def test_heuristic_router_routes_demo_queries() -> None:
    examples, _ = make_demo_dataset()
    expected = ["bm25", "dense", "graph", "parametric"]
    predictions = [heuristic_strategy(example.query) for example in examples]
    assert predictions == expected


def test_trained_router_can_fit_demo_labels() -> None:
    examples, passages = make_demo_dataset()
    retrievers = build_retrievers(passages, use_parametric_llm=False)
    router = StrategyRouter().fit(examples)

    assert router.score(examples) >= 0.75

    benchmark = evaluate_router(router, examples, retrievers, top_k=3)
    assert benchmark.total_queries == len(examples)
    assert 0.0 <= benchmark.router_accuracy <= 1.0
    assert benchmark.oracle_hit_rate >= benchmark.router_hit_rate
