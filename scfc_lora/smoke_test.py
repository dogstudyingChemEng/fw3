"""Small deterministic end-to-end check; this is not a formal experiment."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from .data import Example, Entity
from .model import IndependentSceneModel
from .router import PromptFreeRouter
from .schema import SceneSchema


def make_examples(scene_id, values):
    result = []
    for index, (text, entity_text, entity_type) in enumerate(values):
        start = text.index(entity_text)
        result.append(Example(text, [Entity(entity_text, entity_type, start, start + len(entity_text))], scene_id, str(index)))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="train the tiny independent adapters")
    parser.add_argument("--infer", action="store_true", help="run routed inference after training")
    parser.add_argument("--out", default="artifacts/level0_smoke")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    schemas = {
        "travel": SceneSchema("travel", ["station", "date"]),
        "music": SceneSchema("music", ["artist", "album"]),
    }
    model = IndependentSceneModel(backend="hash", device="cpu", max_length=32, lora_r=4)
    router = PromptFreeRouter(model)
    data = {
        "travel": make_examples("travel", [("train from Beijing to Shanghai", "Beijing", "station"), ("ticket on Monday", "Monday", "date")]),
        "music": make_examples("music", [("album by Adele", "Adele", "artist"), ("listen to 25 album", "25", "album")]),
    }
    if args.train or args.infer:
        for scene_id, examples in data.items():
            artifact = model.train_scene(scene_id, schemas[scene_id], examples, out, epochs=1, batch_size=2, lr=1e-2, seed=7)
            router.add(artifact)
        router.save(out / "router.json")
    else:
        out.mkdir(parents=True, exist_ok=True)
        # F0 still exercises the external Schema formatter and artifact path.
        print(json.dumps(schemas["travel"].format_entities([{"text": "Beijing", "type": "station"}]), ensure_ascii=False))
        return
    if args.infer:
        result = router.infer("train from Beijing to Shanghai", top_k=2)
        (out / "inference.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(json.dumps({"router": str(out / "router.json"), "scenes": sorted(router.artifacts)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
