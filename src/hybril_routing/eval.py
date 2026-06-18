from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping
import json

from .corpus import make_passage, make_query, answer_in_passage
from .models import Passage, QueryExample
from .retrievers import BM25Retriever, DenseRetriever, GraphRetriever, NoRetrievalRetriever, Retriever
from .router import StrategyRouter

DEFAULT_STRATEGIES = ("bm25", "dense", "graph", "parametric")


@dataclass(frozen=True, slots=True)
class RetrieverMetrics:
    hit_rate: float
    mrr: float
    top_k: int


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    total_queries: int
    router_accuracy: float
    router_hit_rate: float
    oracle_hit_rate: float
    retriever_metrics: dict[str, RetrieverMetrics]


def make_demo_dataset() -> tuple[list[QueryExample], list[Passage]]:
    passages = [
        make_passage(
            "p1",
            "Clive Sinclair founded Sinclair Research in Cambridge. The company built the ZX-81, a home computer released in 1981.",
            title="Sinclair Research",
            entities=["Clive Sinclair", "Sinclair Research", "ZX-81"],
        ),
        make_passage(
            "p2",
            "Vela Corporation acquired Orion Labs in 2019. After the acquisition, Dana Chen succeeded Morgan Lee as chief executive officer of Vela Corporation.",
            title="Vela Corporation",
            entities=["Vela Corporation", "Orion Labs", "Dana Chen", "Morgan Lee"],
        ),
        make_passage(
            "p3",
            "Plants convert light into chemical energy by photosynthesis. Chlorophyll absorbs light and powers the process.",
            title="Photosynthesis",
            entities=["Plants", "Chlorophyll"],
        ),
        make_passage(
            "p4",
            "The sky appears blue because shorter blue wavelengths scatter more in the atmosphere.",
            title="Atmospheric scattering",
            entities=["sky", "atmosphere"],
        ),
    ]
    examples = [
        make_query(
            "Who founded Sinclair Research?",
            ["Clive Sinclair"],
            gold_strategy="bm25",
            query_type="factoid",
        ),
        make_query(
            "Which compact home computer was released in 1981 by the company started by Clive Sinclair?",
            ["ZX-81"],
            gold_strategy="dense",
            query_type="semantic",
        ),
        make_query(
            "Who succeeded the CEO of the company that acquired Orion Labs?",
            ["Dana Chen"],
            gold_strategy="graph",
            query_type="bridge",
        ),
        make_query(
            "What is the capital of France?",
            ["Paris"],
            gold_strategy="parametric",
            query_type="common_knowledge",
        ),
    ]
    return examples, passages


def build_retrievers(passages: Iterable[Passage]) -> dict[str, Retriever]:
    passage_list = list(passages)
    return {
        "bm25": BM25Retriever(passage_list),
        "dense": DenseRetriever(passage_list),
        "graph": GraphRetriever(passage_list),
        "parametric": NoRetrievalRetriever(),
    }


def first_answer_rank(passages: Iterable[Passage], answers: Iterable[str]) -> int | None:
    answer_list = [answer.lower() for answer in answers]
    if not answer_list:
        return None
    for index, passage in enumerate(passages, start=1):
        if answer_in_passage(passage, answer_list):
            return index
    return None


def oracle_strategy(example: QueryExample, retrievals: Mapping[str, list[Passage]]) -> str:
    ranked_hits: list[tuple[int, int, float, str]] = []
    for strategy, passages in retrievals.items():
        rank = first_answer_rank(passages, example.answers)
        if rank is None:
            continue
        top_score = passages[0].score if passages else 0.0
        ranked_hits.append((0, rank, -top_score, strategy))
    if ranked_hits:
        return min(ranked_hits)[-1]
    return "parametric" if "parametric" in retrievals else next(iter(retrievals))


def evaluate_retrievers(
    examples: Iterable[QueryExample],
    retrievers: Mapping[str, Retriever],
    top_k: int = 3,
) -> dict[str, RetrieverMetrics]:
    example_list = list(examples)
    metrics: dict[str, RetrieverMetrics] = {}
    for name, retriever in retrievers.items():
        hits = 0
        reciprocal_ranks = 0.0
        for example in example_list:
            passages = retriever.retrieve(example.query, top_k=top_k)
            rank = first_answer_rank(passages, example.answers)
            if rank is None:
                continue
            hits += 1
            reciprocal_ranks += 1.0 / rank
        total = max(len(example_list), 1)
        metrics[name] = RetrieverMetrics(hit_rate=hits / total, mrr=reciprocal_ranks / total, top_k=top_k)
    return metrics


def evaluate_router(
    router: StrategyRouter,
    examples: Iterable[QueryExample],
    retrievers: Mapping[str, Retriever],
    top_k: int = 3,
) -> BenchmarkResult:
    example_list = list(examples)
    retriever_metrics = evaluate_retrievers(example_list, retrievers, top_k=top_k)
    router_matches = 0
    router_hits = 0
    oracle_hits = 0
    for example in example_list:
        retrievals = {name: retriever.retrieve(example.query, top_k=top_k) for name, retriever in retrievers.items()}
        oracle = oracle_strategy(example, retrievals)
        prediction = router.predict(example.query).strategy
        if prediction == oracle:
            router_matches += 1
        chosen_passages = retrievals.get(prediction, [])
        if first_answer_rank(chosen_passages, example.answers) is not None:
            router_hits += 1
        if first_answer_rank(retrievals.get(oracle, []), example.answers) is not None:
            oracle_hits += 1
    total = max(len(example_list), 1)
    return BenchmarkResult(
        total_queries=len(example_list),
        router_accuracy=router_matches / total,
        router_hit_rate=router_hits / total,
        oracle_hit_rate=oracle_hits / total,
        retriever_metrics=retriever_metrics,
    )


def load_examples_from_jsonl(path: str | Path) -> list[QueryExample]:
    file_path = Path(path)
    examples: list[QueryExample] = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        examples.append(
            QueryExample(
                query=payload["query"],
                answers=tuple(payload.get("answers", ())),
                gold_strategy=payload.get("gold_strategy"),
                query_type=payload.get("query_type"),
                metadata=dict(payload.get("metadata", {})),
            )
        )
    return examples
