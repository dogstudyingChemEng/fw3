from scripts.repair_ner_datasets import (
    bio_entities,
    entity,
    overlap_stats,
    read_conll,
    record,
    run_entities,
)


def test_bio_entities_produces_end_exclusive_token_and_char_spans():
    tokens = ["EU", "rejects", "German"]
    entities = bio_entities(tokens, ["B-ORG", "O", "B-MISC"], lowercase=True)
    assert [(e["text"], e["type"], e["start_token"], e["end_token"]) for e in entities] == [
        ("EU", "org", 0, 1),
        ("German", "misc", 2, 3),
    ]
    assert entities[0]["start_char"] == 0
    assert entities[0]["end_char"] == 2


def test_run_entities_preserves_contiguous_typed_spans():
    tokens = ["New", "York", "and", "Paris"]
    entities = run_entities(tokens, [1, 1, 0, 1], ["O", "location"])
    assert [(e["text"], e["start_token"], e["end_token"]) for e in entities] == [
        ("New York", 0, 2),
        ("Paris", 3, 4),
    ]


def test_nested_entities_are_not_filtered():
    tokens = ["Recognition", "of", "proper", "nouns"]
    entities = [
        entity(tokens, 0, 4, "Task"),
        entity(tokens, 2, 4, "OtherScientificTerm"),
    ]
    row = record("scierc", "test", 0, tokens, entities, "nested")
    assert len(row["entities"]) == 2
    assert overlap_stats([row])["nested_pairs"] == 1


def test_repeated_text_type_entities_remain_in_repaired_data():
    tokens = ["A", "A"]
    entities = bio_entities(tokens, ["B-PER", "B-PER"], lowercase=True)
    row = record("conll2003", "test", 0, tokens, entities, "repeat")
    assert len(row["entities"]) == 2
    assert overlap_stats([row])["duplicate_text_type_entities"] == 1


def test_conll_reader_handles_tab_blank_lines_and_bom_only_lines(tmp_path):
    path = tmp_path / "sample.conll"
    path.write_text("A\tO\n\t\n\ufeff\nB\tB-person\n", encoding="utf-8")
    documents = read_conll(path)
    assert documents == [(["A"], ["O"]), (["B"], ["B-person"])]
