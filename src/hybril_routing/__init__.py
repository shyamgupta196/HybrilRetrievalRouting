"""Hybril Retrieval Routing.

Utilities for comparing BM25, dense, graph, and parametric query strategies.
"""

from .eval import (
    BenchmarkResult,
    DatasetBundle,
    build_retrievers,
    dedupe_passages,
    evaluate_router,
    evaluate_retrievers,
    hotpotqa_record_to_example,
    hotpotqa_record_to_passages,
    label_examples_with_oracle,
    load_hotpotqa_bundle,
    make_demo_dataset,
)
from .models import Passage, QueryExample
from .retrievers import BM25Retriever, DenseRetriever, GraphRetriever, NoRetrievalRetriever
from .router import StrategyRouter, heuristic_strategy

__all__ = [
    "BenchmarkResult",
    "DatasetBundle",
    "Passage",
    "QueryExample",
    "BM25Retriever",
    "DenseRetriever",
    "GraphRetriever",
    "NoRetrievalRetriever",
    "StrategyRouter",
    "heuristic_strategy",
    "build_retrievers",
    "dedupe_passages",
    "evaluate_router",
    "evaluate_retrievers",
    "hotpotqa_record_to_example",
    "hotpotqa_record_to_passages",
    "label_examples_with_oracle",
    "load_hotpotqa_bundle",
    "make_demo_dataset",
]
