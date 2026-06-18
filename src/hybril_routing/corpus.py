from __future__ import annotations

import re
from collections.abc import Iterable

from .models import Passage, QueryExample

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
CAPITAL_PHRASE_RE = re.compile(r"(?:\b[A-Z][a-z0-9]+(?:\s+[A-Z][a-z0-9]+)*)|(?:\b[A-Z]{2,}\b)")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def extract_entities(text: str) -> list[str]:
    question_words = {"who", "what", "where", "when", "which", "why", "how"}
    return [
        match.group(0).strip()
        for match in CAPITAL_PHRASE_RE.finditer(text)
        if match.start() > 0 and match.group(0).strip().lower() not in question_words
    ]


def stopword_ratio(text: str) -> float:
    tokens = tokenize(text)
    if not tokens:
        return 0.0
    stopword_count = sum(1 for token in tokens if token in STOPWORDS)
    return stopword_count / len(tokens)


def answer_in_passage(passage: Passage, answers: Iterable[str]) -> bool:
    haystack = passage.text.lower()
    return any(answer.lower() in haystack for answer in answers)


def normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def make_passage(id: str, text: str, title: str = "", **metadata: object) -> Passage:
    return Passage(id=id, text=normalize_whitespace(text), title=title, metadata=dict(metadata))


def make_query(query: str, answers: Iterable[str] = (), **metadata: object) -> QueryExample:
    return QueryExample(query=normalize_whitespace(query), answers=tuple(answers), metadata=dict(metadata))
