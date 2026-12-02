"""Initialize CUDA before the frozen DARE worker resets allocator statistics.

Execution-only correction: no change to masks, matrices, SVD, numerical settings,
seed selection or evaluation. The uninitialized allocator API in torch2.8 rejects
reset_peak_memory_stats before the first CUDA context is created.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402
from scfc_lora.review_supplement.worker import main  # noqa: E402

if __name__ == '__main__':
    torch.cuda.init()
    torch.cuda.set_device(0)
    print('execution_amendment_R203A: CUDA context initialized before frozen DARE worker', flush=True)
    main()
