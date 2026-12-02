"""Check that the real HF + PEFT construction path is available."""

from __future__ import annotations

import argparse

from .model import IndependentSceneModel, SceneTagger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="huawei-noah/TinyBERT_General_4L_312D")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    # AutoModel loading validates the model path and PEFT target-module setup.
    model = IndependentSceneModel(model_name=args.model_name, backend="hf", device="cpu", local_files_only=args.local_files_only)
    scene_model = SceneTagger(model._new_encoder(), 3, "hf", lora_r=2)
    trainable = sum(p.numel() for p in scene_model.parameters() if p.requires_grad)
    print({"valid": True, "hidden_size": model.route_encoder.config.hidden_size, "trainable_parameters": trainable})


if __name__ == "__main__":
    main()
