"""CPU regressions for supplemental training identities and resumable evaluation."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from scfc_lora.lora_composition import ComposedLM
from scfc_lora.span_data import SpanEntity, SpanExample
from scfc_lora.supplement import run as worker
from scfc_lora.supplement import runtime
from scfc_lora.supplement.packages import load_package


class ToyEncoding(dict):
    def to(self, device):
        return ToyEncoding({key: value.to(device) for key, value in self.items()})


class ToyTokenizer:
    """Reversible ASCII tokenizer implementing the production tokenizer interface."""

    pad_token_id = 0
    eos_token_id = 1
    padding_side = "right"

    def __call__(self, text, *, add_special_tokens=False, padding=False,
                 truncation=False, max_length=None, return_tensors=None):
        single = isinstance(text, str)
        rows = [[ord(char) + 2 for char in value] for value in ([text] if single else text)]
        if truncation:
            rows = [row[:max_length] for row in rows]
        masks = [[1] * len(row) for row in rows]
        if padding:
            width = max(map(len, rows))
            for index, row in enumerate(rows):
                pads = [self.pad_token_id] * (width - len(row))
                zeros = [0] * len(pads)
                if self.padding_side == "left":
                    rows[index], masks[index] = pads + row, zeros + masks[index]
                else:
                    rows[index], masks[index] = row + pads, masks[index] + zeros
        if return_tensors == "pt":
            return ToyEncoding(input_ids=torch.tensor(rows), attention_mask=torch.tensor(masks))
        return {"input_ids": rows[0] if single else rows,
                "attention_mask": masks[0] if single else masks}

    def decode(self, ids, *, skip_special_tokens=True):
        return "".join(chr(value - 2) for value in ids if value > self.eos_token_id)


class ToyCausalLM(nn.Module):
    """Small real causal loss; generation records actual padded input batches."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(130, 8)
        self.q_proj = nn.Linear(8, 8, bias=False)
        self.v_proj = nn.Linear(8, 8, bias=False)
        self.lm_head = nn.Linear(8, 130, bias=False)
        self.training_parameter_names = []
        self.generated_batches = []

    def forward(self, input_ids, attention_mask, labels):
        self.training_parameter_names.append(
            [name for name, value in self.named_parameters() if value.requires_grad]
        )
        hidden = self.embedding(input_ids)
        logits = self.lm_head(torch.tanh(self.q_proj(hidden) + self.v_proj(hidden)))
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                               labels[:, 1:].reshape(-1), ignore_index=-100)
        return SimpleNamespace(loss=loss, logits=logits)

    def generate(self, input_ids, attention_mask, **kwargs):
        self.generated_batches.append((input_ids.clone(), attention_mask.clone()))
        completion = torch.tensor([ord(char) + 2 for char in '{"entities":[]}'] + [1],
                                  device=input_ids.device)
        return torch.cat([input_ids, completion.expand(len(input_ids), -1)], dim=1)


@pytest.fixture(autouse=True)
def cpu_runtime(monkeypatch):
    # Prevent runtime instrumentation from touching CUDA on GPU-equipped test hosts.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        yield
    torch.set_num_threads(previous_threads)


def toy_composed():
    torch.manual_seed(73)
    model = ToyCausalLM()
    model.requires_grad_(False)
    return ComposedLM(model, ToyTokenizer(), device="cpu")


def examples(count=2):
    rows = []
    for index in range(count):
        tokens = ("Alice", *(["runs"] * (index + 1)))
        rows.append(SpanExample(f"toy/{index}", tokens, " ".join(tokens),
                                (SpanEntity("Alice", "person", 0, 1),), "toy"))
    return rows


@pytest.fixture
def completed_training(tmp_path):
    composed = toy_composed()
    initial_base = {name: value.clone() for name, value in composed.model.state_dict().items()}
    cfg = dict(worker.DEFAULT_CONFIG, model_path="cpu-toy", dropout=0.0, lr=0.01,
               train_batch=2, max_length=1024, crossner_steps=2)
    scenes = {"toy": {"train": examples(), "types": ["person"]}}
    seed_dir = tmp_path / "seed_13"
    worker.train_candidate(composed, seed_dir, "toy", "i8", scenes, cfg, "crossner", 13)
    return SimpleNamespace(composed=composed, cfg=cfg, scenes=scenes, seed_dir=seed_dir,
                           output=seed_dir / "toy" / "i8", initial_base=initial_base)


def test_train_candidate_registers_fit_adapter_and_updates_real_cpu_parameters(completed_training):
    case = completed_training
    names = {f"{key}.slots.fit_adapter.{factor}"
             for key in ("q_proj", "v_proj") for factor in ("A", "B")}
    assert len(case.composed.model.training_parameter_names) == 2
    assert all(set(observed) == names for observed in case.composed.model.training_parameter_names)
    # The candidate worker clears the slot after exporting it and preserves the base.
    assert all(not module.slots for module in case.composed.modules.values())
    for name, original in case.initial_base.items():
        torch.testing.assert_close(case.composed.model.state_dict()[name], original, rtol=0, atol=0)
    trained = load_package(case.output / "train_fp32.pt")
    deployed = load_package(case.output / "deploy.pt")
    assert trained["metadata"]["slot"] == "fit_adapter"
    for key, values in trained["modules"].items():
        assert torch.count_nonzero(values["B"]) > 0
        for factor in ("A", "B"):
            assert values[factor].dtype == torch.float32
            assert deployed["modules"][key][factor].dtype == torch.bfloat16
            assert torch.equal(deployed["modules"][key][factor], values[factor].bfloat16())
    metrics = json.loads((case.output / "train_metrics.json").read_text())
    assert metrics["steps"] == 2
    assert metrics["usable_samples"] == 2
    assert torch.isfinite(torch.tensor([metrics["loss_start"], metrics["loss_end"]])).all()


def fail_if_retrained(*args, **kwargs):
    pytest.fail("A completed or incompatible training cache must not start training")


@pytest.mark.parametrize("changed", ["steps", "seed", "data", "prompt"])
def test_training_cache_rejects_changed_identity(completed_training, monkeypatch, changed):
    case = completed_training
    steps, seed = 2, 13
    if changed == "steps":
        steps = 3
    elif changed == "seed":
        seed = 42
    elif changed == "data":
        original = case.scenes["toy"]["train"][0]
        case.scenes["toy"]["train"][0] = replace(
            original, tokens=("Alice", "walks"), text="Alice walks"
        )
    else:
        actual_hash = worker.file_hash
        monkeypatch.setattr(worker, "file_hash", lambda path: (
            "0" * 64 if path.name == "span_prompt.py" else actual_hash(path)
        ))
    before = {path.name: path.read_bytes() for path in case.output.iterdir() if path.is_file()}
    monkeypatch.setattr(worker, "train", fail_if_retrained)
    with pytest.raises(ValueError, match="Training cache identity differs"):
        worker.train_candidate(case.composed, case.seed_dir, "toy", "i8", case.scenes,
                               case.cfg, "crossner", seed, steps=steps)
    assert {path.name: path.read_bytes() for path in case.output.iterdir() if path.is_file()} == before


def test_complete_fp32_cache_reexports_bf16_without_retraining(completed_training, monkeypatch):
    case = completed_training
    raw = load_package(case.output / "train_fp32.pt")
    preserved = {name: (case.output / name).read_bytes() for name in
                 ("train_fp32.pt", "train_config.json", "train_metrics.json", "train.jsonl")}
    (case.output / "deploy.pt").unlink()
    (case.output / "deployment.json").unlink()
    monkeypatch.setattr(worker, "train", fail_if_retrained)
    worker.train_candidate(case.composed, case.seed_dir, "toy", "i8", case.scenes,
                           case.cfg, "crossner", 13)
    deployed = load_package(case.output / "deploy.pt")
    assert deployed["metadata"]["factor_dtype"] == "torch.bfloat16"
    for key, values in raw["modules"].items():
        assert deployed["modules"][key]["scale"] == values["scale"]
        for factor in ("A", "B"):
            assert deployed["modules"][key][factor].dtype == torch.bfloat16
            assert torch.equal(deployed["modules"][key][factor], values[factor].bfloat16())
    receipt = json.loads((case.output / "deployment.json").read_text())
    assert receipt["sha256"] == runtime.file_hash(case.output / "deploy.pt")
    assert receipt["file_bytes"] == (case.output / "deploy.pt").stat().st_size
    assert all((case.output / name).read_bytes() == value for name, value in preserved.items())
    assert not list(case.output.glob("incomplete_attempt_*"))
    # The completed deployment must also be reusable without training or rewriting.
    before = (case.output / "deploy.pt").read_bytes()
    worker.train_candidate(case.composed, case.seed_dir, "toy", "i8", case.scenes,
                           case.cfg, "crossner", 13)
    assert (case.output / "deploy.pt").read_bytes() == before


@pytest.mark.parametrize("changed", ["text", "gold"])
def test_evaluation_cache_rejects_content_changes_with_identical_ids(tmp_path, changed):
    composed, rows = toy_composed(), examples()
    output = tmp_path / "eval"
    runtime.evaluate(composed, rows, ["person"], output, batch_size=2, max_length=1024)
    if changed == "text":
        rows[0] = replace(rows[0], tokens=("Alice", "walks"), text="Alice walks")
    else:
        rows[0] = replace(rows[0], entities=())
    before = (output / "predictions.jsonl").read_bytes()
    count = len(composed.model.generated_batches)
    with pytest.raises(ValueError, match="incompatible evaluation cache"):
        runtime.evaluate(composed, rows, ["person"], output, batch_size=2, max_length=1024)
    assert len(composed.model.generated_batches) == count
    assert (output / "predictions.jsonl").read_bytes() == before


@pytest.mark.parametrize("complete_rows", [1, 3, 5])
def test_partial_prediction_resume_preserves_original_batch_boundaries(tmp_path, complete_rows):
    composed, rows = toy_composed(), examples(5)
    output = tmp_path / "eval"
    runtime.evaluate(composed, rows, ["person"], output, batch_size=2, max_length=1024)
    expected_batches = composed.model.generated_batches.copy()
    predictions = output / "predictions.jsonl"
    expected_rows = [json.loads(line) for line in predictions.read_text().splitlines()]
    interrupted_rows = [dict(row) for row in expected_rows[:complete_rows]]
    if complete_rows < len(rows):
        # A valid row from an unfinished batch must be regenerated with its partner.
        interrupted_rows[-1]["raw_generation"] = "partial batch sentinel"
    predictions.write_text("".join(json.dumps(row) + "\n" for row in interrupted_rows)
                           + '{"example_id":')
    (output / "metrics.json").unlink()
    composed.model.generated_batches.clear()
    metrics = runtime.evaluate(composed, rows, ["person"], output, batch_size=2, max_length=1024)
    retained = complete_rows if complete_rows == len(rows) else complete_rows // 2 * 2
    batches_to_repeat = expected_batches[retained // 2:] if retained < len(rows) else []
    assert len(composed.model.generated_batches) == len(batches_to_repeat)
    for actual, expected in zip(composed.model.generated_batches, batches_to_repeat):
        for actual_tensor, expected_tensor in zip(actual, expected):
            assert torch.equal(actual_tensor, expected_tensor)
    assert [json.loads(line) for line in predictions.read_text().splitlines()] == expected_rows
    assert metrics["last_segment_samples"] == len(rows) - retained
    assert metrics["samples"] == len(rows)
    assert composed.tokenizer.padding_side == "right"


@pytest.fixture
def frozen_campaign(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "REPO_ROOT", tmp_path)
    campaign = tmp_path / "campaign"
    protocol = campaign / "protocol.json"
    relative = tmp_path / "data.jsonl"
    absolute = tmp_path / "plan.txt"
    runtime.atomic_json(protocol, {"steps": 2, "seed": 13})
    relative.write_text('{"id":"frozen-example"}\n')
    absolute.write_text("frozen analysis plan\n")
    frozen = {"ready_for_formal_runs": True, "protocol_sha256": runtime.file_hash(protocol),
              "frozen_files": {"data.jsonl": runtime.file_hash(relative),
                               str(absolute): runtime.file_hash(absolute)}}
    runtime.atomic_json(campaign / "m0_frozen.json", frozen)
    return SimpleNamespace(campaign=campaign, frozen=frozen, protocol=protocol,
                           relative=relative, absolute=absolute)


def test_require_frozen_accepts_current_protocol_and_relative_and_absolute_files(frozen_campaign):
    assert runtime.require_frozen(frozen_campaign.campaign) == frozen_campaign.frozen


@pytest.mark.parametrize("changed", ["protocol", "relative", "absolute", "missing"])
def test_require_frozen_rechecks_actual_files_after_freeze(frozen_campaign, changed):
    case = frozen_campaign
    assert runtime.require_frozen(case.campaign) == case.frozen
    if changed == "missing":
        case.relative.unlink()
    else:
        path = getattr(case, changed)
        path.write_text(path.read_text() + "changed after freeze\n")
    message = "Frozen protocol differs" if changed == "protocol" else "Frozen file changed"
    with pytest.raises(ValueError, match=message):
        runtime.require_frozen(case.campaign)


@pytest.mark.parametrize("invalid", ["not_ready", "no_file_records", "no_freeze"])
def test_require_frozen_rejects_incomplete_freeze_records(frozen_campaign, invalid):
    case = frozen_campaign
    path = case.campaign / "m0_frozen.json"
    if invalid == "no_freeze":
        path.unlink()
        message = "M0 not frozen"
    else:
        if invalid == "not_ready":
            case.frozen["ready_for_formal_runs"] = False
            message = "M0 not ready"
        else:
            case.frozen["frozen_files"] = {}
            message = "records missing"
        runtime.atomic_json(path, case.frozen)
    with pytest.raises(ValueError, match=message):
        runtime.require_frozen(case.campaign)


@pytest.fixture
def simulated_cuda(monkeypatch):
    """Exercise CUDA control flow with real CPU tensors and a deterministic clock."""
    state = SimpleNamespace(now=0.0, sleeps=[], free_mib=[16], reserved_mib=8,
                            total_mib=64, checks=0, resets=[], cleanup=[])
    monkeypatch.setattr(runtime, "_is_cuda_device", lambda device: True)
    for name, value in {"PEAK_MIB": "20", "MARGIN_MIB": "4", "WAIT_SECONDS": "10",
                        "POLL_SECONDS": "2", "OOM_RETRIES": "2", "RETRY_SECONDS": "1"}.items():
        monkeypatch.setenv(f"SCFC_CUDA_{name}", value)
    for stage in ("TRAIN", "EVAL"):
        monkeypatch.delenv(f"SCFC_CUDA_{stage}_PEAK_MIB", raising=False)

    def mem_get_info(device):
        state.checks += 1
        free = state.free_mib[0]
        if len(state.free_mib) > 1:
            state.free_mib.pop(0)
        return free * 2**20, state.total_mib * 2**20

    def sleep(seconds):
        state.sleeps.append(seconds)
        state.now += seconds

    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: state.reserved_mib * 2**20)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", state.resets.append)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 10 * 2**20)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 12 * 2**20)
    monkeypatch.setattr(runtime, "_empty_cuda_cache", state.cleanup.append)
    monkeypatch.setattr(runtime.time, "monotonic", lambda: state.now)
    monkeypatch.setattr(runtime.time, "sleep", sleep)
    return state


def test_cuda_admission_counts_own_reserved_and_waits_for_external_memory(simulated_cuda, capsys):
    state = simulated_cuda
    state.free_mib = [7, 16]
    policy = runtime._cuda_memory_policy("cuda:1", "eval")
    runtime._wait_for_cuda_memory("cuda:1", policy, {"stage": "eval", "batch_size": 256})
    assert state.sleeps == [2]
    assert state.checks == 2
    event = json.loads(capsys.readouterr().out)
    assert event["event"] == "cuda_memory_wait"
    assert event["free_bytes"] == 7 * 2**20
    assert event["own_reserved_bytes"] == 8 * 2**20
    assert event["required_bytes"] == 24 * 2**20
    # Free memory alone is below the required process peak on the successful read.
    assert state.free_mib[0] < 24


def test_cuda_admission_timeout_is_bounded(simulated_cuda, monkeypatch, capsys):
    state = simulated_cuda
    state.free_mib = [0]
    monkeypatch.setenv("SCFC_CUDA_WAIT_SECONDS", "3")
    policy = runtime._cuda_memory_policy("cuda:0", "train")
    with pytest.raises(TimeoutError, match="memory admission timed out"):
        runtime._wait_for_cuda_memory("cuda:0", policy, {"stage": "train"})
    assert state.sleeps == [2, 1]
    assert state.checks == 3
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["event"] == "cuda_memory_timeout"


def test_cuda_peak_stage_override_and_capacity_fail_fast(simulated_cuda, monkeypatch):
    monkeypatch.setenv("SCFC_CUDA_TRAIN_PEAK_MIB", "61")
    train_policy = runtime._cuda_memory_policy("cuda:0", "train")
    assert train_policy["peak_bytes"] == 61 * 2**20
    assert train_policy["oom_retries"] == 0
    assert runtime._cuda_memory_policy("cuda:0", "eval")["peak_bytes"] == 20 * 2**20
    with pytest.raises(ValueError, match="exceeds device capacity"):
        runtime._wait_for_cuda_memory("cuda:0", train_policy, {"stage": "train"})
    assert not simulated_cuda.sleeps


@pytest.mark.parametrize("name,value", [
    ("PEAK_MIB", "nan"), ("MARGIN_MIB", "-1"), ("WAIT_SECONDS", "inf"),
    ("POLL_SECONDS", "0"), ("POLL_SECONDS", "61"), ("OOM_RETRIES", "1.5"),
    ("OOM_RETRIES", "11"), ("RETRY_SECONDS", "61"),
])
def test_cuda_memory_policy_rejects_unbounded_or_invalid_settings(simulated_cuda, monkeypatch, name, value):
    monkeypatch.setenv(f"SCFC_CUDA_{name}", value)
    with pytest.raises(ValueError, match="SCFC_CUDA"):
        runtime._cuda_memory_policy("cuda:0", "eval")


def test_cpu_evaluation_ignores_cuda_policy_and_never_queries_cuda(tmp_path, monkeypatch):
    monkeypatch.setenv("SCFC_CUDA_PEAK_MIB", "invalid CUDA-only setting")
    monkeypatch.setenv("SCFC_CUDA_OOM_RETRIES", "invalid CUDA-only setting")

    def forbidden(*args, **kwargs):
        pytest.fail("CPU evaluation must not query or manipulate CUDA memory")

    for name in ("mem_get_info", "memory_reserved", "reset_peak_memory_stats", "max_memory_allocated",
                 "max_memory_reserved", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, forbidden)
    composed = toy_composed()
    metrics = runtime.evaluate(composed, examples(), ["person"], tmp_path, batch_size=2, max_length=1024)
    assert metrics["peak_allocated_bytes"] == metrics["peak_reserved_bytes"] == 0
    assert metrics["cuda_memory_policy"] is None


def test_eval_oom_retries_same_padded_batch_without_duplicate_predictions(tmp_path, simulated_cuda, monkeypatch):
    composed, rows = toy_composed(), examples(5)
    baseline = tmp_path / "baseline"
    runtime.evaluate(composed, rows, ["person"], baseline, batch_size=2, max_length=1024)
    composed.model.generated_batches.clear()
    original_generate = composed.model.generate
    attempts = []

    def competing_process_oom(**kwargs):
        attempts.append(kwargs["input_ids"].clone())
        result = original_generate(**kwargs)
        if len(attempts) == 2:
            raise torch.cuda.OutOfMemoryError("another process consumed memory during generation")
        return result

    monkeypatch.setattr(composed.model, "generate", competing_process_oom)
    simulated_cuda.checks = 0
    output = tmp_path / "retried"
    metrics = runtime.evaluate(composed, rows, ["person"], output, batch_size=2, max_length=1024)
    assert [len(batch) for batch in attempts] == [2, 2, 2, 1]
    assert torch.equal(attempts[1], attempts[2])
    assert simulated_cuda.checks == 4  # Admission is repeated for every attempt.
    assert len(simulated_cuda.cleanup) == 1
    assert simulated_cuda.sleeps == [1]
    assert (output / "predictions.jsonl").read_bytes() == (baseline / "predictions.jsonl").read_bytes()
    assert metrics["samples"] == metrics["last_segment_samples"] == 5


def test_eval_exhausted_oom_keeps_only_completed_batches_and_can_resume(tmp_path, simulated_cuda, monkeypatch):
    composed, rows = toy_composed(), examples(5)
    original_generate = composed.model.generate
    attempts = []

    def persistent_oom(**kwargs):
        attempts.append(kwargs["input_ids"].clone())
        if len(attempts) > 1:
            raise torch.cuda.OutOfMemoryError("persistent contention")
        return original_generate(**kwargs)

    monkeypatch.setattr(composed.model, "generate", persistent_oom)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="3 attempts with unchanged batch size 2"):
        runtime.evaluate(composed, rows, ["person"], tmp_path, batch_size=2, max_length=1024)
    assert len(attempts) == 4  # One completed batch, then exactly three attempts.
    assert all(torch.equal(attempts[1], retry) for retry in attempts[2:])
    assert len(simulated_cuda.cleanup) == 3
    assert simulated_cuda.sleeps == [1, 1]
    persisted = [json.loads(line) for line in (tmp_path / "predictions.jsonl").read_text().splitlines()]
    assert [row["example_id"] for row in persisted] == [row.example_id for row in rows[:2]]
    assert not (tmp_path / "metrics.json").exists()
    assert composed.tokenizer.padding_side == "right"
    monkeypatch.setattr(composed.model, "generate", original_generate)
    result = runtime.evaluate(composed, rows, ["person"], tmp_path, batch_size=2, max_length=1024)
    assert result["last_segment_samples"] == 3
    persisted = [json.loads(line) for line in (tmp_path / "predictions.jsonl").read_text().splitlines()]
    assert [row["example_id"] for row in persisted] == [row.example_id for row in rows]


def test_eval_non_oom_error_is_not_retried(tmp_path, simulated_cuda, monkeypatch):
    composed = toy_composed()
    calls = []

    def broken_generation(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("invalid generation configuration")

    monkeypatch.setattr(composed.model, "generate", broken_generation)
    with pytest.raises(RuntimeError, match="invalid generation"):
        runtime.evaluate(composed, examples(), ["person"], tmp_path, batch_size=2, max_length=1024)
    assert len(calls) == 1
    assert not simulated_cuda.cleanup
    assert not simulated_cuda.sleeps


def test_training_records_process_peaks_and_checks_each_step(tmp_path, simulated_cuda):
    composed = toy_composed()
    cfg = dict(worker.DEFAULT_CONFIG, train_batch=2, max_length=1024, dropout=0.0)
    result = runtime.train(composed, examples(), slot="fit_adapter", rank=2, steps=2,
                           seed=13, config=cfg, output=tmp_path)
    assert simulated_cuda.checks == 3  # Before adapter setup and before each fixed batch.
    assert len(simulated_cuda.resets) == 1
    assert result["peak_allocated_bytes"] == 10 * 2**20
    assert result["peak_reserved_bytes"] == 12 * 2**20
    memory = json.loads((tmp_path / "train_memory.json").read_text())
    assert memory["status"] == "completed"
    assert memory["completed_steps"] == 2
    assert memory["automatic_step_retry"] is False
    assert memory["peak_reserved_bytes"] == result["peak_reserved_bytes"]


def test_training_oom_after_optimizer_mutation_is_not_retried(tmp_path, simulated_cuda, monkeypatch):
    composed = toy_composed()
    cfg = dict(worker.DEFAULT_CONFIG, train_batch=2, max_length=1024, dropout=0.0)
    original_step = torch.optim.AdamW.step
    calls = []

    def partially_applied_step(optimizer, *args, **kwargs):
        calls.append(1)
        original_step(optimizer, *args, **kwargs)
        raise torch.cuda.OutOfMemoryError("OOM after optimizer state was modified")

    monkeypatch.setattr(torch.optim.AdamW, "step", partially_applied_step)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="state was modified"):
        runtime.train(composed, examples(), slot="fit_adapter", rank=2, steps=2,
                      seed=13, config=cfg, output=tmp_path)
    assert len(calls) == 1
    assert any(torch.count_nonzero(module.slots["fit_adapter"].B) > 0
               for module in composed.modules.values())
    assert not (tmp_path / "train_metrics.json").exists()
    memory = json.loads((tmp_path / "train_memory.json").read_text())
    assert memory["status"] == "failed"
    assert memory["completed_steps"] == 0
    assert memory["automatic_step_retry"] is False
    assert memory["peak_reserved_bytes"] == 12 * 2**20
    assert not simulated_cuda.cleanup  # The caller must discard this partially mutated training run.
    assert not simulated_cuda.sleeps
