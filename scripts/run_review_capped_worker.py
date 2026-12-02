"""R203C: bound the CUDA caching allocator; run the unchanged evaluation worker."""
from pathlib import Path
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402
from scfc_lora.review_supplement import worker  # noqa: E402
from scfc_lora.review_supplement.common import read, now  # noqa: E402
from scfc_lora.supplement.runtime import atomic_json, file_hash  # noqa: E402


def main():
    argv = sys.argv[1:]
    campaign = Path(argv[argv.index('--campaign')+1]).resolve()
    stage = argv[argv.index('--stage')+1]
    if stage not in {'rank-test', 'dare-dev', 'dare-test', 'gap-test'}:
        raise ValueError('R203C allocator cap is registered only for inference')
    amendment = read(campaign/'execution_amendments/R203C.json')
    witness = campaign/'preflight_memory_cap/summary.json'
    expected = amendment['resource_override']
    if (amendment['id'] != 'R203C' or expected['allocator_cap_mib'] != 12032
        or amendment['new_file_sha256'][str(Path(__file__).resolve())] != file_hash(Path(__file__))
        or amendment['original_protocol_sha256'] != file_hash(campaign/'protocol.json')
        or amendment['original_m0_sha256'] != file_hash(campaign/'m0_frozen.json')
        or amendment['engineering_witness_sha256'] != file_hash(witness)
        or not read(witness)['passed']):
        raise ValueError('Allocator amendment or witness mismatch')
    torch.cuda.init()
    torch.cuda.set_device(0)
    cap_bytes = 12032 * 2**20
    torch.cuda.set_per_process_memory_fraction(cap_bytes/torch.cuda.get_device_properties(0).total_memory,0)
    os.environ['SCFC_CUDA_EVAL_PEAK_MIB'] = '12032'
    record = {'started_at_utc': now(), 'pid': os.getpid(), 'argv': sys.argv,
              'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
              'allocator_cap_bytes': cap_bytes, 'stage': stage,
              'amendment_sha256': file_hash(campaign/'execution_amendments/R203C.json'),
              'scope': 'Allocation/cache capacity only; frozen model, precision, batch256 and decoding unchanged'}
    atomic_json(campaign/'resource_runs'/f'pid_{os.getpid()}.json',record)
    print('R203C allocator cap bytes:',cap_bytes,flush=True)
    worker.main()


if __name__=='__main__':
    main()
