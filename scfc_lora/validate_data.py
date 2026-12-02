"""Validate canonical data adapters and external schemas without training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import infer_entity_types, load_examples
from .schema import SchemaRegistry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/level0_scenes.json")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    registry = SchemaRegistry.load(config["schema_registry"])
    summary = []
    for scene in config["scenes"]:
        examples = load_examples(scene["train_path"], scene["scene_id"], scene.get("limit", 3))
        schema = registry.require(scene["scene_id"])
        observed = infer_entity_types(examples)
        unknown = sorted(set(observed) - set(schema.entity_types))
        if unknown:
            raise SystemExit(f"{scene['scene_id']}: annotations absent from external schema: {unknown}")
        summary.append({"scene_id": scene["scene_id"], "examples": len(examples), "schema_types": len(schema.entity_types), "observed_types_in_sample": observed})
    print(json.dumps({"valid": True, "scenes": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
