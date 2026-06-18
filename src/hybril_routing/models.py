from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any


@dataclass(frozen=True, slots=True)
class Passage:
    id: str
    text: str
    title: str = ""
    score: float = 0.0
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def with_score(self, score: float, source: str | None = None) -> "Passage":
        return replace(self, score=score, source=self.source if source is None else source)


@dataclass(frozen=True, slots=True)
class QueryExample:
    query: str
    answers: tuple[str, ...] = ()
    gold_strategy: str | None = None
    query_type: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def with_strategy(self, strategy: str) -> "QueryExample":
        return replace(self, gold_strategy=strategy)
