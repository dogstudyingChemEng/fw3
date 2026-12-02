> 仓库阅读副本：内容来自已完成的本地实验；路径已转换。JSON为精选统计视图，逐句数据、预测、权重与完整审计输入未提交，详见 [记录说明](../README.md)。

# Supplemental experiment environment

## Environment and authorization

Reuse the existing environment without installing packages or rebuilding. Python: `python`; model: `<LOCAL_MODEL_DIR>/Llama-3.2-1B`. Recorded versions are Python 3.13.9, PyTorch 2.8.0+cu128, Transformers 4.57.3 and PEFT 0.18.0; see `environment_spec.json` and `environment_witness.json`. Base weights use BF16; adapter arithmetic and coefficients use FP32, with TF32 disabled.

The user authorized physical GPUs **0–3**, including busy cards and multiple workers on one card when memory permits. This supersedes the earlier GPU3 exclusion, static 20 GiB admission threshold and single-worker restriction. Use current free memory, measured workload peaks and explicit headroom; preserve other processes. The selected launch estimate is 15,360 MiB plus 1,024 MiB headroom per worker, subject to observed workload updates. Memory availability can change after admission. GPU access uses approved host execution because the restricted process cannot access the NVIDIA driver.

## Profiling decision and scope

Use inference batch **256** and training effective batch **8**. On 640 development examples, batch 256 delivered 26.836 examples/s for smoke I8 and 25.336 for smoke r2, with peak reserved memory 13.854/14.047 GiB. Batch 512 improved throughput by only 4.77%/7.02% while raising reserved peaks to 18.939/19.133 GiB. Selection used throughput and memory, not F1.

Across batches, outputs differed: batch 256 versus 128 changed 135/640 I8 and 126/640 r2 token sequences. Freeze batch, example order and generation settings for formal evaluation; do not silently lower batch after an OOM. A single batch-256 repeat on busy GPU3 matched GPU1 on all 640 I8 sequences, but throughput fell to 10.495 examples/s. These checks use two-step smoke weights and do not establish reproducibility for every formal candidate or device. The GPU0 repeat failed after another process increased occupancy; its failed output directory is retained and not reused. See `m0_profile_summary.md` and its JSON evidence ledger.

## Launch commands

Run from `<REPOSITORY_ROOT>`. Check device occupancy immediately before launch:

```bash
nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader,nounits
```

The seeded kernel witness command, already validated, is:

```bash
CUDA_VISIBLE_DEVICES=0 python -c 'import torch; torch.manual_seed(20261201); x=torch.randn(8,8,device="cuda"); y=x@x; assert torch.isfinite(y).all(); print("WITNESS", tuple(y.shape), torch.cuda.get_device_name(0), float(y.sum()))'
```

Example worker commands (replace GPU 0 with an admitted GPU 0–3):

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m scfc_lora.supplement.run --campaign artifacts/supplement_20261201_v1 --stage sanity
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m scfc_lora.supplement.run --campaign artifacts/supplement_20261201_v1 --stage seed-dev --dataset crossner --seed 13
```

The first command performs two-step smoke training and development inference. The second requires a valid `m0_frozen.json`; use separate seed/workload output paths for concurrent workers. At this document's pre-freeze snapshot, **M0 is not frozen and formal training has not started**. These commands are documentation, not a launch record. Formal test inference additionally requires the all-seed validation decision freeze.
