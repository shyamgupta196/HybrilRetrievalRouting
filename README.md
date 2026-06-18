# Hybril Retrieval Routing

A compact research harness for testing the thesis that a learned router can beat any single retriever on a mixed workload with little overhead.

## What is included

- A uniform retrieval interface for BM25, dense semantic retrieval, graph traversal, and no-retrieval baselines.
- A lightweight router that learns which strategy to use from query features.
- Evaluation helpers for hit rate, oracle routing labels, and router accuracy.
- A small CLI for demo benchmarks and router training.

## Quick start

```bash
python -m pip install -e .
hybril-routing demo
```

The parametric strategy (`NoRetrievalRetriever`) uses Gemini and reads `GEMINI_API_KEY` from your environment first, then from `.env` in the repo root.

```bash
echo 'GEMINI_API_KEY="your-key"' >> .env
```

If you need an offline run (for tests or local smoke checks), disable parametric LLM calls by building retrievers with `use_parametric_llm=False`.

To run the HotpotQA benchmark, install the optional dataset dependency first:

```bash
python -m pip install -e .[hotpotqa]
hybril-routing benchmark --dataset hotpotqa --train-limit 256 --eval-limit 128
```

## Suggested next steps

- Plug in a real corpus such as HotpotQA or BEIR.
- Swap the dense retriever backend to sentence-transformers plus FAISS when you want a stronger semantic index.
- Export oracle routing labels from real retrieval runs and train the router on those labels.
