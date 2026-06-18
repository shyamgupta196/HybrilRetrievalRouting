"""Hybril Retrieval Routing.

Utilities for comparing BM25, dense, graph, and parametric query strategies.
"""

from .eval import BenchmarkResult, evaluate_router, evaluate_retrievers, make_demo_dataset
from .models import Passage, QueryExample
from .retrievers import BM25Retriever, DenseRetriever, GraphRetriever, NoRetrievalRetriever
from .router import StrategyRouter, heuristic_strategy

__all__ = [
    "BenchmarkResult",
    "Passage",
    "QueryExample",
    "BM25Retriever",
    "DenseRetriever",
    "GraphRetriever",
    "NoRetrievalRetriever",
    "StrategyRouter",
    "heuristic_strategy",
    "evaluate_router",
    "evaluate_retrievers",
    "make_demo_dataset",
]
