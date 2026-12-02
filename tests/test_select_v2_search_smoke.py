"""CPU end-to-end stream search smoke with a tiny LLaMA and synthetic dev data."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from scfc_select_v2.lora_io import write_delta_adapter


@pytest.fixture()
def tiny_world(tmp_path, monkeypatch):
    tokenizer = AutoTokenizer.from_pretrained("/home/kanghouyu/models/Llama-3.2-1B", local_files_only=True)
    tokenizer.save_pretrained(tmp_path / "tiny_model")
    config = LlamaConfig(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                         max_position_embeddings=1024, tie_word_embeddings=True)
    model = LlamaForCausalLM(config)
    model.save_pretrained(tmp_path / "tiny_model")
    # Synthetic dev data.
    scenes = {}
    for scene in ("conll2003", "scierc"):
        dev = tmp_path / f"{scene}_dev.jsonl"
        with dev.open("w") as handle:
            for index in range(8):
                tokens = ["Alpha", "works", "at", "Beta", "in", "Paris", "."]
                row = {"id": f"{scene}-{index}", "tokens": tokens, "text": " ".join(tokens),
                       "entities": [{"text": "Alpha", "type": "PER" if scene == "conll2003" else "OtherScientificTerm",
                                     "start_token": 0, "end_token": 1}]}
                handle.write(json.dumps(row) + "\n")
        scenes[scene] = {"train": str(dev), "dev": str(dev), "test": str(dev),
                         "max_length": 1024, "max_new_tokens": 16}
    monkeypatch.setattr("scfc_select_v2.evaluate.BASE_MODEL", str(tmp_path / "tiny_model"))
    monkeypatch.setattr("scfc_select_v2.evaluate.SCENES", scenes)
    monkeypatch.setattr("scfc_select_v2.search.CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr("scfc_select_v2.search.append_run_event", lambda *args, **kwargs: None)
    # Two tiny scene adapters (rank 4).
    template = tmp_path / "template"
    template.mkdir()
    (template / "adapter_config.json").write_text(
        '{"base_model_name_or_path": "tiny", "r": 8, "lora_alpha": 16}'
    )
    adapters = {}
    torch.manual_seed(0)
    for scene in ("conll2003", "scierc"):
        deltas = {
            "model.layers.0.self_attn.q_proj": torch.randn(32, 32) * 0.05,
            "model.layers.0.self_attn.v_proj": torch.randn(16, 32) * 0.05,
        }
        adapters[scene] = str(write_delta_adapter(deltas, template, tmp_path / f"adapter_{scene}"))
    return tmp_path, adapters


def test_stream_search_end_to_end_cpu(tiny_world):
    from scfc_select_v2.search import SearchConfig, run_stream

    tmp_path, adapters = tiny_world
    config = SearchConfig(
        method="select_smoke", order=["conll2003", "scierc"], seed=13, temp_adapters=adapters,
        independent_dev_f1={"conll2003": 0.0, "scierc": 0.0},
        device="cpu", dtype="float32", screening_size=8,
    )
    summary = run_stream(config, tmp_path / "run")
    assert summary["status"] == "complete"
    assert len(summary["scene_states"]) == 2
    assert (tmp_path / "run" / "stream_state.json").exists()
    assert (tmp_path / "run" / "state_final" / "state.json").exists()


def test_residual_diagnostics_end_to_end_cpu(tiny_world):
    from scfc_select_v2 import diagnostics

    tmp_path, adapters = tiny_world
    diagnostics.CACHE_DIR = tmp_path / "cache"
    diagnostics.append_run_event = lambda *args, **kwargs: None
    summary = diagnostics.run_diagnostics(
        seed=13, order="A", temp_bank=adapters,
        output_dir=tmp_path / "diag", run_id="diag_smoke",
        scenes_subset=["conll2003", "scierc"], device="cpu", dtype="float32",
    )
    assert summary["status"] == "complete_dev_only"
    assert set(summary["scenes"]) == {"conll2003", "scierc"}
    assert (tmp_path / "diag" / "residual_diagnostics.json").exists()
