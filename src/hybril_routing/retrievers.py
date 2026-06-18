from __future__ import annotations

import json
import math
import os
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence
from urllib import error, parse, request

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .corpus import extract_entities, tokenize
from .models import Passage


class Retriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> list[Passage]:
        raise NotImplementedError


@dataclass(slots=True)
class BM25Retriever(Retriever):
    passages: Sequence[Passage]
    k1: float = 1.5
    b: float = 0.75

    def __post_init__(self) -> None:
        self._tokens = [tokenize(passage.text) for passage in self.passages]
        self._doc_len = [len(tokens) for tokens in self._tokens]
        self._avg_doc_len = sum(self._doc_len) / max(len(self._doc_len), 1)
        self._doc_freq: Counter[str] = Counter()
        for tokens in self._tokens:
            self._doc_freq.update(set(tokens))
        self._idf = {}
        total_docs = max(len(self.passages), 1)
        for token, freq in self._doc_freq.items():
            self._idf[token] = math.log(1.0 + (total_docs - freq + 0.5) / (freq + 0.5))

    def retrieve(self, query: str, top_k: int = 5) -> list[Passage]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores: list[float] = []
        for doc_tokens, doc_len in zip(self._tokens, self._doc_len, strict=True):
            counts = Counter(doc_tokens)
            score = 0.0
            for token in query_tokens:
                freq = counts.get(token)
                if not freq:
                    continue
                idf = self._idf.get(token)
                if idf is None:
                    continue
                denom = freq + self.k1 * (1.0 - self.b + self.b * doc_len / max(self._avg_doc_len, 1e-9))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            scores.append(score)
        return self._top_passages(scores, top_k, source="bm25")

    def _top_passages(self, scores: Sequence[float], top_k: int, source: str) -> list[Passage]:
        ranked = sorted(zip(self.passages, scores, strict=True), key=lambda item: item[1], reverse=True)
        return [passage.with_score(float(score), source=source) for passage, score in ranked[:top_k]]


class DenseRetriever(Retriever):
    def __init__(self, passages: Sequence[Passage], backend: str = "tfidf", model_name: str | None = None) -> None:
        self.passages = list(passages)
        self.backend = backend
        self.model_name = model_name or "BAAI/bge-small-en-v1.5"
        if backend == "sentence-transformers":
            self._init_sentence_transformers()
        else:
            self._init_tfidf()

    def _init_tfidf(self) -> None:
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self._vectorizer.fit_transform(passage.text for passage in self.passages)

    def _init_sentence_transformers(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:  # pragma: no cover - optional dependency path
            raise RuntimeError("sentence-transformers is not installed") from error
        self._encoder = SentenceTransformer(self.model_name)
        self._matrix = np.asarray(self._encoder.encode([passage.text for passage in self.passages], normalize_embeddings=True))

    def retrieve(self, query: str, top_k: int = 5) -> list[Passage]:
        if self.backend == "sentence-transformers":
            query_vector = np.asarray(self._encoder.encode([query], normalize_embeddings=True))[0]
            scores = self._matrix @ query_vector
        else:
            query_vector = self._vectorizer.transform([query])
            scores = cosine_similarity(query_vector, self._matrix)[0]
        return self._top_passages(scores, top_k, source="dense")

    def _top_passages(self, scores: Sequence[float], top_k: int, source: str) -> list[Passage]:
        ranked = sorted(zip(self.passages, scores, strict=True), key=lambda item: item[1], reverse=True)
        return [passage.with_score(float(score), source=source) for passage, score in ranked[:top_k]]


class GraphRetriever(Retriever):
    def __init__(self, passages: Sequence[Passage]) -> None:
        self.passages = list(passages)
        self._entity_to_passages: dict[str, set[int]] = defaultdict(set)
        self._passage_entities: list[set[str]] = []
        for index, passage in enumerate(self.passages):
            metadata_entities = set(str(entity) for entity in passage.metadata.get("entities", []))
            entities = metadata_entities | set(extract_entities(passage.text))
            self._passage_entities.append(entities)
            for entity in entities:
                self._entity_to_passages[entity.lower()].add(index)

    def retrieve(self, query: str, top_k: int = 5) -> list[Passage]:
        query_entities = {entity.lower() for entity in extract_entities(query)}
        query_tokens = set(tokenize(query))
        scores: list[float] = []
        for index, passage in enumerate(self.passages):
            passage_entities = {entity.lower() for entity in self._passage_entities[index]}
            direct_overlap = len(query_entities & passage_entities)
            token_overlap = len(query_tokens & set(tokenize(passage.text)))
            hop_score = 0.0
            for entity in query_entities & passage_entities:
                hop_score += len(self._entity_to_passages.get(entity, ()))
            scores.append(direct_overlap * 4.0 + token_overlap * 0.25 + hop_score * 0.1)
        return self._top_passages(scores, top_k, source="graph")

    def _top_passages(self, scores: Sequence[float], top_k: int, source: str) -> list[Passage]:
        ranked = sorted(zip(self.passages, scores, strict=True), key=lambda item: item[1], reverse=True)
        return [passage.with_score(float(score), source=source) for passage, score in ranked[:top_k]]


class NoRetrievalRetriever(Retriever):
    def __init__(
        self,
        *,
        enabled: bool = True,
        model_name: str = "gemini-2.0-flash",
        api_key_env_var: str = "GEMINI_API_KEY",
        env_path: str = ".env",
        timeout_seconds: int = 20,
    ) -> None:
        self.enabled = enabled
        self.model_name = model_name
        self.api_key_env_var = api_key_env_var
        self.env_path = env_path
        self.timeout_seconds = timeout_seconds
        self._answer_cache: dict[str, str] = {}

    def retrieve(self, query: str, top_k: int = 5) -> list[Passage]:
        if not self.enabled or top_k <= 0:
            return []
        answer = self._answer_cache.get(query)
        if answer is None:
            api_key = self._resolve_api_key()
            answer = self._generate_with_gemini(query, api_key)
            self._answer_cache[query] = answer
        return [
            Passage(
                id=f"parametric:{abs(hash(query))}",
                text=answer,
                title="Gemini Parametric Answer",
                score=1.0,
                source="parametric",
                metadata={"provider": "gemini", "model": self.model_name},
            )
        ]

    def _resolve_api_key(self) -> str:
        env_value = os.getenv(self.api_key_env_var)
        if env_value:
            return env_value
        file_values = self._read_env_file(self.env_path)
        api_key = file_values.get(self.api_key_env_var)
        if api_key:
            return api_key
        raise RuntimeError(
            f"Missing {self.api_key_env_var}. Set it in the environment or in {self.env_path} to use NoRetrievalRetriever."
        )

    def _read_env_file(self, env_path: str) -> dict[str, str]:
        path = Path(env_path)
        if not path.exists():
            return {}
        values: dict[str, str] = {}
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
        return values

    def _generate_with_gemini(self, query: str, api_key: str) -> str:
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent?"
            f"{parse.urlencode({'key': api_key})}"
        )
        prompt = (
            "Answer the question directly in one short paragraph. "
            "Do not mention retrieval, confidence, or safety policies.\n"
            f"Question: {query}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 256},
        }
        req = request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:  # pragma: no cover - network error path
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Gemini request failed with HTTP {exc.code}: {detail}") from exc
        except error.URLError as exc:  # pragma: no cover - network error path
            raise RuntimeError(f"Gemini request failed: {exc.reason}") from exc

        candidates = body.get("candidates", [])
        if not candidates:
            raise RuntimeError("Gemini returned no candidates")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in parts).strip()
        if not text:
            raise RuntimeError("Gemini returned an empty response")
        return text
