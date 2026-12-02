#!/usr/bin/env python3
"""Bind only completed fresh training runs into an immutable control input map."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root, out = args.campaign.resolve(), args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    if (root / "adapters.json").exists():
        raise FileExistsError(root / "adapters.json")
    ref = json.loads((root / "data_manifest_ref.json").read_text())
    # The reference field is resolved by content rather than a guessed schema.
    paths = [Path(v) for v in ref.values() if isinstance(v, str) and v.endswith("manifest.json")]
    if len(paths) != 1:
        raise ValueError("expected exactly one immutable data manifest reference")
    manifest_path = paths[0]
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    manifest = json.loads(manifest_path.read_text())
    adapters, evidence = {}, {}
    for scene in sorted(manifest["scenes"]):
        train = root / "training" / scene
        result_path = train / "evaluation.json"
        result = json.loads(result_path.read_text())
        if (result["status"] != "complete_fresh_control_train_dev_only"
                or result["manifest_sha256"] != manifest_hash
                or result["test_read"] or result["test_evaluated"]):
            raise ValueError(f"training did not satisfy the frozen holdout protocol: {scene}")
        audit_path = train / "bf16_conversion_audit.json"
        audit = json.loads(audit_path.read_text())
        if not all(audit[k] for k in ("all_stored_tensors_bf16", "exact_direct_cast_verified",
                                      "config_bytes_unchanged", "source_files_unchanged")):
            raise ValueError(f"BF16 audit failed: {scene}")
        adapter = Path(result["best_adapter_bf16"]).resolve()
        if not adapter.is_relative_to(train.resolve()):
            raise ValueError("historical adapter reuse forbidden")
        for name, digest in audit["output_sha256"].items():
            if hashlib.sha256((adapter / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"adapter changed: {scene}/{name}")
        adapters[scene] = str(adapter)
        evidence[scene] = {"training_result": str(result_path),
                           "training_result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
                           "conversion_audit": str(audit_path),
                           "conversion_audit_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
                           "adapter_sha256": audit["output_sha256"]}
    out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(adapters, indent=2) + "\n"
    (out / "adapters.json").write_text(payload)
    (root / "adapters.json").write_text(payload)
    result = {"status": "complete_controls_adapters", "manifest_sha256": manifest_hash,
              "adapters": adapters, "training_evidence": evidence, "test_read": False}
    (out / "prepare_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "scenes": sorted(adapters)}))


if __name__ == "__main__":
    main()
