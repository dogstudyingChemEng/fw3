import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from scfc_lora.data import load_examples

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_repaired" / "raw"
OUT = ROOT / "data_repaired" / "normalized"
CURRENT = ROOT / "data"
SPLITS = {"train": "train", "val": "validation", "test": "test"}
CONLL_LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
FEWNERD_LABELS = ["O", "art", "building", "event", "location", "organization", "other", "person", "product"]

SOURCES = {
    "conll2003": {
        "status": "mirror_iob2",
        "source": "tomaarsen/conll2003 Parquet mirror",
        "upstream": "CoNLL-2003 shared task, IOB2 conversion",
        "urls": [
            "https://hf-mirror.com/datasets/tomaarsen/conll2003/resolve/main/data/train-00000-of-00001.parquet",
            "https://hf-mirror.com/datasets/tomaarsen/conll2003/resolve/main/data/validation-00000-of-00001.parquet",
            "https://hf-mirror.com/datasets/tomaarsen/conll2003/resolve/main/data/test-00000-of-00001.parquet",
        ],
    },
    "scierc": {
        "status": "author_release",
        "source": "SciERC author project processed JSON",
        "urls": [
            "https://nlp.cs.washington.edu/sciIE/data/sciERC_raw.tar.gz",
            "https://nlp.cs.washington.edu/sciIE/data/sciERC_processed.tar.gz",
        ],
    },
    "wnut17": {
        "status": "official_shared_task",
        "source": "WNUT 2017 Emerging and Rare Entity Recognition shared task",
        "urls": [
            "https://noisy-text.github.io/2017/files/wnut17train.conll",
            "https://noisy-text.github.io/2017/files/emerging.dev.conll",
            "https://noisy-text.github.io/2017/files/emerging.test",
            "https://noisy-text.github.io/2017/files/emerging.test.annotated",
            "https://noisy-text.github.io/2017/files/wnuteval.py",
        ],
    },
    "fewnerd": {
        "status": "mirror_supervised",
        "source": "DFKI-SLT/few-nerd SUPERVISED Parquet mirror",
        "upstream": "thunlp/Few-NERD SUPERVISED",
        "urls": [
            "https://hf-mirror.com/datasets/DFKI-SLT/few-nerd/resolve/main/supervised/train-00000-of-00001.parquet",
            "https://hf-mirror.com/datasets/DFKI-SLT/few-nerd/resolve/main/supervised/validation-00000-of-00001.parquet",
            "https://hf-mirror.com/datasets/DFKI-SLT/few-nerd/resolve/main/supervised/test-00000-of-00001.parquet",
        ],
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def char_offsets(tokens):
    offsets = []
    position = 0
    for token in tokens:
        offsets.append((position, position + len(token)))
        position += len(token) + 1
    return offsets


def entity(tokens, start, end, typ, source_type=None):
    offsets = char_offsets(tokens)
    return {
        "text": " ".join(tokens[start:end]),
        "type": typ,
        "source_type": source_type or typ,
        "start_token": start,
        "end_token": end,
        "start_char": offsets[start][0],
        "end_char": offsets[end - 1][1],
    }


def bio_entities(tokens, tags, lowercase=False):
    result = []
    start = None
    current_type = None
    for index, tag in enumerate(list(tags) + ["O"]):
        if tag == "O":
            if current_type is not None:
                result.append((start, index, current_type))
                start = None
                current_type = None
            continue
        prefix, typ = tag.split("-", 1)
        if prefix == "B" or current_type is None or typ != current_type:
            if current_type is not None:
                result.append((start, index, current_type))
            start = index
            current_type = typ
    output_type = (lambda value: value.lower()) if lowercase else (lambda value: value)
    return [entity(tokens, start, end, output_type(typ), typ) for start, end, typ in result]


def run_entities(tokens, labels, names):
    result = []
    start = 0
    for index in range(1, len(tokens) + 1):
        if index == len(tokens) or labels[index] != labels[start]:
            label = labels[start]
            if label:
                result.append(entity(tokens, start, index, names[label]))
            start = index
    return result


def read_conll(path):
    documents = []
    tokens = []
    tags = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip("\ufeff \t\r\n"):
            if tokens:
                documents.append((tokens, tags))
                tokens = []
                tags = []
            continue
        parts = line.split("\t") if "\t" in line else line.split()
        tokens.append(parts[0])
        tags.append(parts[1])
    if tokens:
        documents.append((tokens, tags))
    return documents


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def record(scene, split, index, tokens, entities, source_id, metadata=None):
    item = {
        "id": str(source_id),
        "tokens": tokens,
        "text": " ".join(tokens),
        "entities": entities,
        "domain": scene,
        "split": split,
    }
    if metadata:
        item.update(metadata)
    for ent in entities:
        assert 0 <= ent["start_token"] < ent["end_token"] <= len(tokens)
        assert ent["text"] == " ".join(tokens[ent["start_token"]:ent["end_token"]])
        assert ent["text"] == item["text"][ent["start_char"]:ent["end_char"]]
    return item


def build_conll(split):
    rows = pq.read_table(RAW / "conll2003" / f"{SPLITS[split]}.parquet").to_pylist()
    output = []
    for index, row in enumerate(rows):
        tags = [CONLL_LABELS[value] for value in row["ner_tags"]]
        output.append(record(
            "conll2003", split, index, row["tokens"], bio_entities(row["tokens"], tags, lowercase=True),
            row["id"], {"document_id": row.get("document_id"), "sentence_id": row.get("sentence_id")},
        ))
    return output


def build_fewnerd(split):
    rows = pq.read_table(RAW / "fewnerd" / f"{SPLITS[split]}.parquet").to_pylist()
    return [
        record(
            "fewnerd", split, index, row["tokens"], run_entities(row["tokens"], row["ner_tags"], FEWNERD_LABELS),
            row["id"], {"fine_ner_tags": row["fine_ner_tags"]},
        )
        for index, row in enumerate(rows)
    ]


def build_wnut(split):
    filename = {
        "train": "wnut17train.conll",
        "val": "emerging.dev.conll",
        "test": "emerging.test.annotated",
    }[split]
    return [
        record("wnut17", split, index, tokens, bio_entities(tokens, tags), f"{split}-{index}")
        for index, (tokens, tags) in enumerate(read_conll(RAW / "wnut17" / filename))
    ]


def build_scierc(split):
    source_split = "dev" if split == "val" else split
    documents = read_jsonl(RAW / "scierc" / "processed_json" / f"{source_split}.json")
    output = []
    for document in documents:
        offset = 0
        for sentence_index, (tokens, annotations) in enumerate(zip(document["sentences"], document["ner"])):
            entities = []
            for start, end, typ in annotations:
                local_start = start - offset
                local_end = end - offset + 1
                entities.append(entity(tokens, local_start, local_end, typ))
            output.append(record(
                "scierc", split, len(output), tokens, entities,
                f"{document['doc_key']}-{sentence_index}", {"doc_key": document["doc_key"], "sentence_id": sentence_index},
            ))
            offset += len(tokens)
    return output


BUILDERS = {
    "conll2003": build_conll,
    "scierc": build_scierc,
    "wnut17": build_wnut,
    "fewnerd": build_fewnerd,
}


def pair_counter(rows):
    return Counter((ent["text"], ent["type"]) for row in rows for ent in row["entities"])


def overlap_stats(rows):
    overlapping = 0
    nested = 0
    duplicate_text_type = 0
    for row in rows:
        entities = row["entities"]
        pairs = [(ent["start_token"], ent["end_token"]) for ent in entities]
        for i, (start_a, end_a) in enumerate(pairs):
            for start_b, end_b in pairs[i + 1:]:
                if start_a < end_b and end_a > start_b:
                    overlapping += 1
                    if (start_a <= start_b and end_b <= end_a) or (start_b <= start_a and end_a <= end_b):
                        nested += 1
        text_types = [(ent["text"], ent["type"]) for ent in entities]
        duplicate_text_type += len(text_types) - len(set(text_types))
    return {"overlapping_pairs": overlapping, "nested_pairs": nested, "duplicate_text_type_entities": duplicate_text_type}


def compare_split(scene, split, repaired):
    current = read_jsonl(CURRENT / scene / f"{split}.jsonl")
    loaded = load_examples(CURRENT / scene / f"{split}.jsonl", scene_id=scene)
    count = min(len(current), len(repaired))
    text_mismatches = []
    text_mismatch_examples = []
    entity_mismatches = []
    entity_mismatch_examples = []
    for index in range(count):
        if current[index]["text"] != repaired[index]["text"]:
            text_mismatches.append(index)
            if len(text_mismatch_examples) < 50:
                text_mismatch_examples.append({
                    "index": index,
                    "current_text": current[index]["text"],
                    "repaired_text": repaired[index]["text"],
                })
        old_pairs = Counter((ent["text"], ent["type"]) for ent in current[index]["entities"])
        new_pairs = Counter((ent["text"], ent["type"]) for ent in repaired[index]["entities"])
        if old_pairs != new_pairs:
            entity_mismatches.append(index)
            if len(entity_mismatch_examples) < 50:
                entity_mismatch_examples.append({
                    "index": index,
                    "current_entities": current[index]["entities"],
                    "repaired_entities": repaired[index]["entities"],
                })
    current_raw_count = sum(len(row["entities"]) for row in current)
    loaded_count = sum(len(row.entities) for row in loaded)
    report = {
        "current_rows": len(current),
        "repaired_rows": len(repaired),
        "text_mismatch_samples": len(text_mismatches),
        "text_mismatch_ids": text_mismatches[:50],
        "text_mismatch_examples": text_mismatch_examples,
        "entity_mismatch_samples": len(entity_mismatches),
        "entity_mismatch_ids": entity_mismatches[:50],
        "entity_mismatch_examples": entity_mismatch_examples,
        "current_raw_entities": current_raw_count,
        "current_loader_entities": loaded_count,
        "current_loader_dropped_entities": current_raw_count - loaded_count,
        "repaired_entities": sum(len(row["entities"]) for row in repaired),
        "current_raw_entity_types": dict(sorted(Counter(ent["type"] for row in current for ent in row["entities"]).items())),
        "repaired_entity_types": dict(sorted(Counter(ent["type"] for row in repaired for ent in row["entities"]).items())),
    }
    report.update(overlap_stats(repaired))
    return report


def main():
    manifest = {
        "format": {
            "tokens": "Original dataset tokens",
            "text": "Tokens joined by one space",
            "start_token/end_token": "Zero-based, end-exclusive token span",
            "start_char/end_char": "Zero-based, end-exclusive character span in text",
            "overlap_policy": "Preserve all source entities, including nested, overlapping, and repeated entities",
            "legacy_loader_warning": "scfc_lora.data.load_examples applies non-overlap filtering and must not be used for official span evaluation",
        },
        "datasets": {},
    }
    differences = {}
    for scene, builder in BUILDERS.items():
        manifest["datasets"][scene] = {**SOURCES[scene], "raw_files": {}, "normalized_files": {}}
        differences[scene] = {}
        for path in sorted((RAW / scene).rglob("*")):
            if path.is_file():
                manifest["datasets"][scene]["raw_files"][str(path.relative_to(ROOT))] = sha256(path)
        for split in SPLITS:
            rows = builder(split)
            destination = OUT / scene
            destination.mkdir(parents=True, exist_ok=True)
            output_path = destination / f"{split}.jsonl"
            output_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
            manifest["datasets"][scene]["normalized_files"][str(output_path.relative_to(ROOT))] = {
                "rows": len(rows),
                "entities": sum(len(row["entities"]) for row in rows),
                "sha256": sha256(output_path),
            }
            differences[scene][split] = compare_split(scene, split, rows)
    (ROOT / "data_repaired" / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    (ROOT / "data_repaired" / "difference_report.json").write_text(json.dumps(differences, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(differences, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
