from hybril_routing.eval import hotpotqa_record_to_example, hotpotqa_record_to_passages, dedupe_passages


def test_hotpotqa_record_transforms_into_example_and_passages() -> None:
    record = {
        "id": "123",
        "question": "Who founded Example Corp?",
        "answer": "Ada Example",
        "type": "bridge",
        "level": "medium",
        "supporting_facts": {
            "title": ["Example Corp", "Ada Example"],
            "sent_id": [0, 1],
        },
        "context": {
            "title": ["Example Corp", "Ada Example"],
            "sentences": [["Example Corp was founded by Ada Example."], ["Ada Example is a founder."]],
        },
    }

    example = hotpotqa_record_to_example(record, split="validation")
    passages = hotpotqa_record_to_passages(record, split="validation")
    deduped = dedupe_passages(passages + passages)

    assert example.query == "Who founded Example Corp?"
    assert example.answers == ("Ada Example",)
    assert example.query_type == "bridge"
    assert len(passages) == 2
    assert passages[0].title == "Example Corp"
    assert passages[0].metadata["dataset"] == "hotpotqa"
    assert len(deduped) == 2
