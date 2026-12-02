import json
from pathlib import Path

from scfc_lora.entity_set_metrics import compute_entity_set_metrics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data_repaired" / "normalized"
RUNS = [
    ("conll2003", 13, ROOT / "artifacts" / "generative_conll2003_schema_prompt_full_epoch3_seed13"),
    ("conll2003", 42, ROOT / "artifacts" / "generative_conll2003_schema_prompt_full_epoch3_seed42"),
    ("conll2003", 123, ROOT / "artifacts" / "generative_conll2003_schema_prompt_full_epoch3_seed123"),
    ("scierc", 13, ROOT / "artifacts" / "generative_scierc_schema_prompt_full_epoch3_seed13"),
]
SCHEMA_TYPES = {
    "conll2003": ["loc", "misc", "org", "per"],
    "scierc": ["Generic", "Material", "Method", "Metric", "OtherScientificTerm", "Task"],
}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def delta(new, old):
    return {
        key: new["entity_set"][key] - old["entity_set"][key]
        for key in ["tp", "fp", "fn", "entity_set_precision", "entity_set_recall", "entity_set_f1"]
    }


def main():
    differences = json.loads((ROOT / "data_repaired" / "difference_report.json").read_text())
    report = {
        "scope": "Existing predictions rescored against repaired gold with the same per-sample (text,type) set metric",
        "limitations": [
            "No model was retrained or regenerated",
            "This is not an official span-level F1",
            "Training impact is only measured for models trained after using the repaired gold",
            "CoNLL2003 and Few-NERD use explicitly recorded mirrors rather than official-host downloads",
        ],
        "dataset_training_impact": {},
        "runs": {},
    }
    for scene, scene_report in differences.items():
        train = scene_report["train"]
        report["dataset_training_impact"][scene] = {
            "current_raw_matches_repaired_text_and_entities": (
                train["text_mismatch_samples"] == 0 and train["entity_mismatch_samples"] == 0
            ),
            "current_loader_dropped_train_entities": train["current_loader_dropped_entities"],
            "retraining_required_for_repaired_gold": (
                train["text_mismatch_samples"] > 0
                or train["entity_mismatch_samples"] > 0
                or train["current_loader_dropped_entities"] > 0
            ),
            "retraining_required_for_new_span_output_protocol": True,
            "official_span_scoring_possible_from_current_text_type_predictions": False,
        }
    for scene, seed, run_dir in RUNS:
        key = f"{scene}_seed{seed}"
        report["runs"][key] = {"run_dir": str(run_dir.relative_to(ROOT)), "splits": {}}
        for split in ["dev", "test"]:
            prediction_path = run_dir / f"{split}_predictions.jsonl"
            if not prediction_path.exists():
                report["runs"][key]["splits"][split] = {"status": "missing_predictions"}
                continue
            predictions = read_jsonl(prediction_path)
            data_split = "val" if split == "dev" else split
            repaired = read_jsonl(DATA / scene / f"{data_split}.jsonl")
            if len(predictions) != len(repaired):
                report["runs"][key]["splits"][split] = {"status": "row_count_mismatch"}
                continue
            text_mismatches = [i for i, (a, b) in enumerate(zip(predictions, repaired)) if a["text"] != b["text"]]
            if text_mismatches:
                report["runs"][key]["splits"][split] = {
                    "status": "text_mismatch",
                    "text_mismatch_samples": len(text_mismatches),
                    "text_mismatch_ids": text_mismatches[:50],
                }
                continue
            old_metrics = compute_entity_set_metrics(predictions, SCHEMA_TYPES[scene])
            rescored = []
            for prediction, gold in zip(predictions, repaired):
                item = dict(prediction)
                item["gold_entities"] = [{"text": ent["text"], "type": ent["type"]} for ent in gold["entities"]]
                rescored.append(item)
            new_metrics = compute_entity_set_metrics(rescored, SCHEMA_TYPES[scene])
            report["runs"][key]["splits"][split] = {
                "status": "complete",
                "samples": len(predictions),
                "old": old_metrics,
                "repaired_gold": new_metrics,
                "delta_repaired_minus_old": delta(new_metrics, old_metrics),
                "per_type_delta_f1": {
                    typ: new_metrics["per_type"][typ]["entity_set_f1"] - old_metrics["per_type"][typ]["entity_set_f1"]
                    for typ in SCHEMA_TYPES[scene]
                },
            }
    report["not_rescored"] = {
        "wnut17": "No saved generative per-sample predictions from the current experiment series; data differences are reported separately",
        "fewnerd": "No saved generative per-sample predictions from the current experiment series; current and repaired text/entities match exactly",
    }
    output = ROOT / "data_repaired" / "experiment_impact.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
