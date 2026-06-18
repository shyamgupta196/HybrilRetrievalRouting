from __future__ import annotations

from pathlib import Path

import click
import joblib

from .eval import (
    build_retrievers,
    evaluate_router,
    evaluate_retrievers,
    label_examples_with_oracle,
    load_examples_from_jsonl,
    load_hotpotqa_bundle,
    make_demo_dataset,
)
from .router import StrategyRouter


@click.group()
def main() -> None:
    """Query routing research harness."""


def _load_dataset_bundle(dataset: str, config: str, train_limit: int, eval_limit: int):
    if dataset == "demo":
        examples, passages = make_demo_dataset()
        return examples, examples, passages, "demo"
    if dataset == "hotpotqa":
        bundle = load_hotpotqa_bundle(config=config, train_limit=train_limit, eval_limit=eval_limit)
        return bundle.train_examples, bundle.eval_examples, bundle.passages, bundle.dataset_name
    raise click.BadParameter(f"Unsupported dataset: {dataset}")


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


@main.command("benchmark-hotpotqa")
@click.option("--config", default="distractor", show_default=True, type=click.Choice(["distractor", "fullwiki"]))
@click.option("--train-limit", default=256, show_default=True, type=int)
@click.option("--eval-limit", default=128, show_default=True, type=int)
@click.option("--top-k", default=3, show_default=True, type=int)
def benchmark_hotpotqa(config: str, train_limit: int, eval_limit: int, top_k: int) -> None:
    bundle = load_hotpotqa_bundle(config=config, train_limit=train_limit, eval_limit=eval_limit)
    retrievers = build_retrievers(bundle.passages)
    labeled_train = label_examples_with_oracle(bundle.train_examples, retrievers, top_k=top_k)
    router = StrategyRouter().fit(labeled_train)
    benchmark = evaluate_router(router, bundle.eval_examples, retrievers, top_k=top_k)
    retriever_metrics = evaluate_retrievers(bundle.eval_examples, retrievers, top_k=top_k)

    click.echo(f"Dataset: {bundle.dataset_name}")
    click.echo(f"Train queries: {len(labeled_train)}")
    click.echo(f"Eval queries: {benchmark.total_queries}")
    click.echo("Retriever metrics:")
    for name, metrics in retriever_metrics.items():
        click.echo(f"- {name}: hit@{metrics.top_k}={metrics.hit_rate:.3f}, mrr={metrics.mrr:.3f}")
    click.echo(
        f"Router accuracy={benchmark.router_accuracy:.3f}, router hit rate={benchmark.router_hit_rate:.3f}, oracle hit rate={benchmark.oracle_hit_rate:.3f}"
    )


@main.command("train-router")
@click.option("--input", "input_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=False)
@click.option("--output", "output_path", type=click.Path(dir_okay=False, path_type=Path), default=Path("router.joblib"), show_default=True)
@click.option("--dataset", type=click.Choice(["demo", "hotpotqa"]), default="demo", show_default=True)
@click.option("--config", default="distractor", show_default=True, type=click.Choice(["distractor", "fullwiki"]))
@click.option("--train-limit", default=256, show_default=True, type=int)
@click.option("--eval-limit", default=128, show_default=True, type=int)
def train_router(
    input_path: Path | None,
    output_path: Path,
    dataset: str,
    config: str,
    train_limit: int,
    eval_limit: int,
) -> None:
    if input_path is None:
        if dataset == "demo":
            examples, _ = make_demo_dataset()
        elif dataset == "hotpotqa":
            bundle = load_hotpotqa_bundle(config=config, train_limit=train_limit, eval_limit=eval_limit)
            retrievers = build_retrievers(bundle.passages)
            examples = label_examples_with_oracle(bundle.train_examples, retrievers)
        else:  # pragma: no cover - click.choice prevents this path
            raise click.BadParameter(f"Unsupported dataset: {dataset}")
    else:
        examples = load_examples_from_jsonl(input_path)
    router = StrategyRouter().fit(examples)
    joblib.dump(router, output_path)
    click.echo(f"Saved router to {output_path}")
    click.echo(f"Training accuracy: {router.score(examples):.3f}")


@main.command("benchmark")
@click.option("--input", "input_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=False)
@click.option("--dataset", type=click.Choice(["demo", "hotpotqa"]), default="demo", show_default=True)
@click.option("--config", default="distractor", show_default=True, type=click.Choice(["distractor", "fullwiki"]))
@click.option("--train-limit", default=256, show_default=True, type=int)
@click.option("--eval-limit", default=128, show_default=True, type=int)
@click.option("--top-k", default=3, show_default=True, type=int)
def benchmark(
    input_path: Path | None,
    dataset: str,
    config: str,
    train_limit: int,
    eval_limit: int,
    top_k: int,
) -> None:
    if input_path is not None:
        examples = load_examples_from_jsonl(input_path)
        passages = make_demo_dataset()[1]
        retrievers = build_retrievers(passages)
        router = StrategyRouter().fit(examples)
        result = evaluate_router(router, examples, retrievers, top_k=top_k)
        click.echo(f"Total queries: {result.total_queries}")
        click.echo(f"Router accuracy: {result.router_accuracy:.3f}")
        click.echo(f"Router hit rate: {result.router_hit_rate:.3f}")
        click.echo(f"Oracle hit rate: {result.oracle_hit_rate:.3f}")
        return

    train_examples, eval_examples, passages, dataset_name = _load_dataset_bundle(dataset, config, train_limit, eval_limit)
    retrievers = build_retrievers(passages)
    if dataset == "hotpotqa":
        train_examples = label_examples_with_oracle(train_examples, retrievers, top_k=top_k)
    router = StrategyRouter().fit(train_examples)
    result = evaluate_router(router, eval_examples, retrievers, top_k=top_k)
    click.echo(f"Dataset: {dataset_name}")
    click.echo(f"Total queries: {result.total_queries}")
    click.echo(f"Router accuracy: {result.router_accuracy:.3f}")
    click.echo(f"Router hit rate: {result.router_hit_rate:.3f}")
    click.echo(f"Oracle hit rate: {result.oracle_hit_rate:.3f}")


if __name__ == "__main__":
    main()
