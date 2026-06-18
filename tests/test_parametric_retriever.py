import json

from hybril_routing.retrievers import NoRetrievalRetriever


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def test_no_retrieval_retriever_reads_gemini_key_from_env_file_and_returns_passage(tmp_path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text('GEMINI_API_KEY="test-key"\n', encoding="utf-8")

    def _fake_urlopen(req, timeout=0):
        assert "key=test-key" in req.full_url
        return _FakeHTTPResponse(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": "Paris is the capital of France.",
                                }
                            ]
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr("hybril_routing.retrievers.request.urlopen", _fake_urlopen)
    retriever = NoRetrievalRetriever(enabled=True, env_path=str(env_file))

    passages = retriever.retrieve("What is the capital of France?", top_k=1)

    assert len(passages) == 1
    assert passages[0].source == "parametric"
    assert "Paris" in passages[0].text
    assert passages[0].metadata["provider"] == "gemini"
