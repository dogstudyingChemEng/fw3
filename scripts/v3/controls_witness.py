#!/usr/bin/env python3
"""Seeded CUDA dispatch witness restricted to the three authorized devices."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scfc_select_v3.controls_train import guard_single_gpu  # noqa: E402

gpu = guard_single_gpu()
import torch  # noqa: E402

torch.set_num_threads(8)
torch.manual_seed(13)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
assert torch.cuda.device_count() == 1
props = torch.cuda.get_device_properties(0)
assert str(props.uuid).removeprefix("GPU-").lower() == gpu["uuid"].removeprefix("GPU-").lower()
x = torch.randn(64, 64, device="cuda:0", dtype=torch.bfloat16)
y = x @ x.T
assert y.numel() == 4096 and torch.isfinite(y).all() and y.abs().sum() > 0
torch.cuda.synchronize()
print("SCFC_CONTROL_CUDA_WITNESS " + json.dumps({"gpu": gpu, "device": props.name,
      "shape": list(y.shape), "dtype": str(y.dtype), "finite": True,
      "absolute_sum": float(y.float().abs().sum().item()), "torch": torch.__version__}))
