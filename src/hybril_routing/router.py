from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .corpus import STOPWORDS, extract_entities, stopword_ratio, tokenize
from .models import QueryExample

QUESTION_WORDS = {"who", "what", "where", "when", "why", "which", "how"}
MULTI_HOP_MARKERS = {
    "acquire",
    "acquired",
    "before",
    "after",
    "succeeded",
    "merged",
    "subsidiary",
    "parent",
}
PARAMETRIC_MARKERS = {
    "capital",
    "2+2",
    "weather",
    "day",
    "common",
    "easy",
    "general",
}


@dataclass(frozen=True, slots=True)
class RouterPrediction:
    strategy: str
    confidence: float | None = None


def extract_router_features(query: str) -> dict[str, float]:
    tokens = tokenize(query)
    token_count = len(tokens)
    unique_tokens = len(set(tokens))
    counts = Counter(tokens)
    first_token = tokens[0] if tokens else ""
    entities = extract_entities(query)
    uppercase_tokens = sum(1 for token in query.split() if token[:1].isupper())
    question_word = first_token if first_token in QUESTION_WORDS else "other"
    lexical_specificity = unique_tokens / token_count if token_count else 0.0
    feature_map = {
        "token_count": float(token_count),
        "char_count": float(len(query)),
        "avg_token_len": float(sum(len(token) for token in tokens) / token_count) if token_count else 0.0,
        "unique_ratio": float(lexical_specificity),
        "stopword_ratio": float(stopword_ratio(query)),
        "digit_ratio": float(sum(char.isdigit() for char in query) / max(len(query), 1)),
        "uppercase_token_ratio": float(uppercase_tokens / max(len(query.split()), 1)),
        "entity_count": float(len(entities)),
        "question_word": question_word,
        "has_quote": float('"' in query or "'" in query),
        "has_multi_hop_marker": float(any(marker in tokens for marker in MULTI_HOP_MARKERS)),
        "has_parametric_marker": float(any(marker in tokens for marker in PARAMETRIC_MARKERS)),
        "has_exact_phrase_hint": float("\"" in query or "'" in query or any(token.isupper() for token in query.split())),
        "repeat_token_max": float(max(counts.values()) if counts else 0),
    }
    return feature_map


def heuristic_strategy(query: str) -> str:
    token_list = tokenize(query)
    tokens = set(token_list)
    token_count = len(token_list)
    if any(marker in tokens for marker in MULTI_HOP_MARKERS) or len(extract_entities(query)) >= 2:
        return "graph"
    if any(marker in tokens for marker in PARAMETRIC_MARKERS) and len(tokens) <= 8:
        return "parametric"
    if (any(char.isdigit() for char in query) and token_count <= 8) or "\"" in query or "'" in query:
        return "bm25"
    question_word = next((token for token in token_list[:1] if token in QUESTION_WORDS), "")
    if question_word in {"who", "which", "when", "where"} and token_count <= 7 and len(extract_entities(query)) >= 1:
        return "bm25"
    if question_word in {"what", "why", "how"} and len(tokens) <= 6 and len(extract_entities(query)) <= 1:
        return "parametric"
    return "dense"


class StrategyRouter:
    def __init__(self) -> None:
        self.pipeline = Pipeline(
            [
                ("vectorizer", DictVectorizer(sparse=False)),
                (
                    "classifier",
                    LogisticRegression(max_iter=1000, class_weight="balanced"),
                ),
            ]
        )
        self._is_fitted = False

    def fit(self, examples: Sequence[QueryExample]) -> "StrategyRouter":
        labeled_examples = [example for example in examples if example.gold_strategy]
        if not labeled_examples:
            raise ValueError("At least one labeled example is required to train the router")
        features = [extract_router_features(example.query) for example in labeled_examples]
        labels = [example.gold_strategy for example in labeled_examples]
        self.pipeline.fit(features, labels)
        self._is_fitted = True
        return self

    def predict(self, query: str) -> RouterPrediction:
        if not self._is_fitted:
            return RouterPrediction(strategy=heuristic_strategy(query))
        features = extract_router_features(query)
        strategy = self.pipeline.predict([features])[0]
        confidence = None
        classifier = self.pipeline.named_steps.get("classifier")
        if hasattr(classifier, "predict_proba"):
            vectorizer = self.pipeline.named_steps["vectorizer"]
            probabilities = classifier.predict_proba(vectorizer.transform([features]))[0]
            confidence = float(max(probabilities))
        return RouterPrediction(strategy=strategy, confidence=confidence)

    def score(self, examples: Sequence[QueryExample]) -> float:
        if not self._is_fitted:
            raise ValueError("Router must be fitted before scoring")
        labeled_examples = [example for example in examples if example.gold_strategy]
        if not labeled_examples:
            return 0.0
        predictions = [self.predict(example.query).strategy for example in labeled_examples]
        labels = [example.gold_strategy for example in labeled_examples]
        correct = sum(predicted == label for predicted, label in zip(predictions, labels, strict=True))
        return correct / len(labels)
