"""CPU checks for GPU exclusion, split isolation and lossless factor casting."""
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from scfc_select_v3.controls_train import (
    configure_control_precision,
    convert_adapter_bf16,
    guard_single_gpu,
    load_training_examples,
    resolve_allowed_gpu,
    sha256,
)


INVENTORY = "0, GPU-allowed-zero\n1, GPU-allowed-one\n2, GPU-allowed-two\n3, GPU-forbidden-three\n"


def test_control_precision_overrides_relaxed_global_settings():
    old_precision = torch.get_float32_matmul_precision()
    old_cuda = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("medium")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        settings = configure_control_precision()
        assert settings == {"tf32_matmul": False, "tf32_cudnn": False,
                            "float32_matmul_precision": "highest"}
        assert not torch.backends.cuda.matmul.allow_tf32
        assert not torch.backends.cudnn.allow_tf32
        assert torch.get_float32_matmul_precision() == "highest"
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_cuda
        torch.backends.cudnn.allow_tf32 = old_cudnn


@pytest.mark.parametrize("selection,index", [("0", 0), ("1", 1), ("2", 2), ("GPU-allowed-one", 1)])
def test_gpu_guard_resolves_only_permitted_physical_device(selection, index):
    resolved = resolve_allowed_gpu(selection, INVENTORY)
    assert resolved["physical_index"] == index
    assert resolved["effective_visibility"].startswith("GPU-allowed-")


@pytest.mark.parametrize("selection", [None, "", "3", "0,1", "all", "-1", " 0", "GPU-forbidden-three", "GPU-allowed", "MIG-allowed-one"])
def test_gpu_guard_rejects_unsafe_visibility(selection):
    with pytest.raises(ValueError):
        resolve_allowed_gpu(selection, INVENTORY)


def test_forbidden_gpu_rejected_before_any_subprocess(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")

    def forbidden(*args, **kwargs):
        raise AssertionError("must reject before any GPU query")

    monkeypatch.setattr("scfc_select_v3.controls_train.subprocess.run", forbidden)
    with pytest.raises(ValueError, match="GPU3"):
        guard_single_gpu()


def test_direct_bf16_conversion_preserves_factorization_config_and_source(tmp_path):
    source, target = tmp_path / "best_adapter", tmp_path / "best_adapter_bf16"
    source.mkdir()
    config = {"r": 2, "lora_alpha": 7, "lora_dropout": .05, "custom_literal": "unchanged"}
    raw_config = json.dumps(config, indent=3).encode() + b"\n"
    (source / "adapter_config.json").write_bytes(raw_config)
    state = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.tensor([[1.003, -0.003, .1], [.25, 2.001, -.8]]),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.tensor([[.333, -.7], [1.01, .003], [.7, 2.03], [.02, 1.01]]),
    }
    save_file(state, str(source / "adapter_model.safetensors"), metadata={"format": "pt"})
    before = {path.name: path.read_bytes() for path in source.iterdir()}
    audit = convert_adapter_bf16(source, target)
    converted = load_file(str(target / "adapter_model.safetensors"))
    assert (target / "adapter_config.json").read_bytes() == raw_config
    assert audit["rank"] == 2 and audit["lora_alpha"] == 7
    assert audit["exact_direct_cast_verified"] and audit["source_files_unchanged"]
    for name, tensor in converted.items():
        assert tensor.dtype == torch.bfloat16
        assert torch.equal(tensor, state[name].to(torch.bfloat16))
        assert tensor.shape == state[name].shape
    assert {path.name: path.read_bytes() for path in source.iterdir()} == before
    with pytest.raises(FileExistsError):
        convert_adapter_bf16(source, target)


def test_training_loader_never_opens_holdout(tmp_path, monkeypatch):
    row = {"tokens": ["Ada"], "entities": [], "text": "Ada"}
    files = {}
    for split in ("train", "dev"):
        path = tmp_path / f"{split}.jsonl"
        path.write_text(json.dumps({**row, "id": split}) + "\n")
        files[split] = path
    holdout = tmp_path / "test-must-not-be-opened.jsonl"
    manifest = {"scenes": {"wnut17": {**{k: str(v) for k, v in files.items()}, "test": str(holdout),
                                          "counts": {"train": 1, "dev": 1, "test": 99},
                                          "sha256": {k: sha256(v) for k, v in files.items()}}}}
    original = Path.open

    def tracked_open(path, *args, **kwargs):
        if path == holdout:
            raise AssertionError("held-out test was opened")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracked_open)
    train, dev, records = load_training_examples(manifest, "wnut17")
    assert [example.example_id for example in train] == ["train"]
    assert [example.example_id for example in dev] == ["dev"]
    assert set(records) == {"train", "dev"}
    files["dev"].write_text(json.dumps({**row, "id": "tampered"}) + "\n")
    with pytest.raises(ValueError, match="hash differs"):
        load_training_examples(manifest, "wnut17")
