# SCFC-Select v3 artifact field contract

## Accuracy–storage comparison

Use `candidate_results.json[*].vector.deployment_bytes` as B(c): the actual serialized bytes of the entire prospective deployment, including all earlier scene bindings, new dictionary if needed, router, schema registry and active version state. The same number is also recorded in `parameters.global_deployment_bytes`. Pareto construction, policy selection, report tables and plots consume the vector field.

The historical top-level `candidate_results.json[*].deployment_bytes` is a candidate-local serialized payload measurement from candidate construction. For D it is the adapter payload alone; for A/B/C it is the standalone coefficients/residual/family metadata serialization. It excludes the complete surrounding deployment and is **not** B(c), incremental cost, or a sum-ready component of the deployed archive. `coefficient_bytes` and `residual_bytes` are likewise standalone serialization diagnostics; their independent archive overheads must not be added to reconstruct whole-bundle bytes.

The first CoNLL2003 admission in `campaign_jvp_20261112T1012Z/orderA_storage` illustrates the distinction: local D payload is 3,417,252 bytes, while B(c) is 3,427,558 bytes. The saved deployment files total 3,427,558 bytes. Existing run artifacts remain unchanged; consumers must use the explicit vector/global field.

## Evaluation scopes

- Every candidate vector and the complete per-admission Frontier use the same deterministic dev screening policy (up to 2,048 examples).
- `full_dev_evaluation` records the explicit-policy selected candidate's complete-dev recheck. It does not replace the screening vector or imply that all candidates were evaluated on complete dev.
- `old_scene_f1` and signed `old_scene_delta` are per-scene maximizing coordinates. They refer to actual old bindings under the matching screening or full-dev policy.
- The Frontier is complete over the evaluated candidates for the committed parent state. It is not an enumeration of every possible multi-admission history.

## Storage and status scopes

`storage_accounting.json` reports actual whole-bundle `steady_bytes`, `before_bytes`, `after_bytes`, `incremental_bytes = after - before`, and update `peak_bytes`. Peak includes the parent, temporary adapter and simultaneously staged candidate bundles, counting the chosen bundle once. Common frozen model/runtime, historical audit archives, predictions and reusable analysis caches are outside this deployment-lifecycle ledger. The optional projection cache is reported separately in run provenance and campaign reports (2,684,367,908 serialized bytes for this campaign).

A step is not complete merely because seven JSON names exist: `routing_results.json` is initially a pending marker. A complete run requires `run_summary.json.status == "complete"`, all step routing complete, bundle/Frontier validation, candidate/analysis coverage checks and raw-prediction audit. A queue state of `all_jobs_launched` only confirms scheduling.

The current resource policy allows physical GPU0, GPU1 and GPU2 only. GPU3 is disabled. The fourth order/policy job uses the first allowed GPU whose predecessor has successfully completed and whose current memory budget is sufficient. The active queue configuration is `launch_ready_available_gpu.json`; earlier queue files are preserved history.

New runs may explicitly import completed dense-update extraction results from matching JVP runs with `--reuse-dense-cache`. This happens only before the new evaluator starts work. A hit requires the same actual dense tensor digest, base/model/JVP provenance, evaluator implementation, data/schema, split, sampling and batch policy; partial or OOM-adapted results are excluded. Imported prediction files retain origin hashes in `cache_import`, and `dense_cache_import.json` records the preflight. Candidate generation, deployment serialization and Pareto evaluation still run normally. Reused evaluation timings describe the source computation, so update wall times must be interpreted with this cache policy.
