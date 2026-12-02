"""CPU smoke test for the v2 chunked shared-training loop with a tiny LLaMA."""
from __future__ import annotations

import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from scfc_lora.generative_span import build_span_features
from scfc_lora.lora_composition import ComposedLM
from scfc_lora.shared_baseline import attach_scene
from scfc_select_v2.evaluate import load_scene_examples
from scfc_select_v2.shared_train import SharedTrainConfig, train_stage
from scfc_select_v2.state import build_group_from_seed


def _tiny_model(tmp_path):
    tokenizer = AutoTokenizer.from_pretrained("/home/kanghouyu/models/Llama-3.2-1B", local_files_only=True)
    config = LlamaConfig(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                         max_position_embeddings=1024)
    model = LlamaForCausalLM(config)
    for parameter in model.parameters():
        parameter.requires_grad = False
    return ComposedLM(model, tokenizer, "cpu"), tokenizer


def _features(tokenizer):
    examples = load_scene_examples("scierc", "train")[:4]
    rows = [build_span_features(example, tokenizer, 1024) for example in examples]
    return attach_scene(rows, "scierc")


def _eval_fn(epoch):
    return {"macro_span_f1": 0.1, "micro_span": {"f1": 0.1}, "scenes": {}}


def test_shared_training_stage_cpu(tmp_path) -> None:
    composed, tokenizer = _tiny_model(tmp_path)
    composed.add_lora("seq_shared", r=4, alpha=8, dropout=0.0, trainable=True)
    features = _features(tokenizer)
    config = SharedTrainConfig(min_epochs=1, max_epochs=1, patience=0, batch_size=2,
                               eval_batch_size=2, seed=13, micro_batch_size=1)
    metrics = train_stage(
        composed, features, ["seq_shared"],
        lambda scenes, size, device: {"seq_shared": 1.0},
        _eval_fn, config, tmp_path / "stage",
    )
    assert metrics["epochs_run"] == 1
    assert (tmp_path / "stage" / "best_state.pt").exists()


def test_d002_training_stage_cpu(tmp_path) -> None:
    composed, tokenizer = _tiny_model(tmp_path)
    composed.add_lora("d002_shared", r=4, alpha=8, dropout=0.0, trainable=True)
    composed.add_lora("d002_scene_scierc", r=4, alpha=8, dropout=0.0, trainable=True)
    features = _features(tokenizer)
    config = SharedTrainConfig(min_epochs=1, max_epochs=1, patience=0, batch_size=2,
                               eval_batch_size=2, seed=13)

    def gate(scenes, size, device):
        return {
            "d002_shared": 1.0,
            "d002_scene_scierc": torch.ones(size, device=device),
        }

    metrics = train_stage(
        composed, features, ["d002_shared", "d002_scene_scierc"], gate,
        _eval_fn, config, tmp_path / "stage_d002",
    )
    assert metrics["epochs_run"] == 1
