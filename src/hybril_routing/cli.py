from __future__ import annotations

from pathlib import Path

import click
import joblib

from .eval import build_retrievers, evaluate_router, evaluate_retrievers, load_examples_from_jsonl, make_demo_dataset
from .router import StrategyRouter


@click.group()
def main() -> None:
    """Query routing research harness."""


@main.command()
@click.option("--top-k", default=3, show_default=True, type=int)
def demo(top_k: int) -> None:
    examples, passages = make_demo_dataset()
    retrievers = build_retrievers(passages)
    router = StrategyRouter().fit(examples)
    retriever_metrics = evaluate_retrievers(examples, retrievers, top_k=top_k)
    benchmark = evaluate_router(router, examples, retrievers, top_k=top_k)

    click.echo("Retriever metrics:")
    for name, metrics in retriever_metrics.items():
        click.echo(f"- {name}: hit@{metrics.top_k}={metrics.hit_rate:.3f}, mrr={metrics.mrr:.3f}")
    click.echo(
        f"Router accuracy={benchmark.router_accuracy:.3f}, router hit rate={benchmark.router_hit_rate:.3f}, oracle hit rate={benchmark.oracle_hit_rate:.3f}"
    )


@main.command("train-router")
@click.option("--input", "input_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=False)
@click.option("--output", "output_path", type=click.Path(dir_okay=False, path_type=Path), default=Path("router.joblib"), show_default=True)
def train_router(input_path: Path | None, output_path: Path) -> None:
    if input_path is None:
        examples, _ = make_demo_dataset()
    else:
        examples = load_examples_from_jsonl(input_path)
    router = StrategyRouter().fit(examples)
    joblib.dump(router, output_path)
    click.echo(f"Saved router to {output_path}")
    click.echo(f"Training accuracy: {router.score(examples):.3f}")


@main.command("benchmark")
@click.option("--input", "input_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=False)
@click.option("--top-k", default=3, show_default=True, type=int)
def benchmark(input_path: Path | None, top_k: int) -> None:
    if input_path is None:
        examples, passages = make_demo_dataset()
    else:
        examples = load_examples_from_jsonl(input_path)
        _, passages = make_demo_dataset()
    retrievers = build_retrievers(passages)
    router = StrategyRouter().fit(examples)
    result = evaluate_router(router, examples, retrievers, top_k=top_k)
    click.echo(f"Total queries: {result.total_queries}")
    click.echo(f"Router accuracy: {result.router_accuracy:.3f}")
    click.echo(f"Router hit rate: {result.router_hit_rate:.3f}")
    click.echo(f"Oracle hit rate: {result.oracle_hit_rate:.3f}")


if __name__ == "__main__":
    main()
