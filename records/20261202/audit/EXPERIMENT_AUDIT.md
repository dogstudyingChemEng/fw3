> 仓库阅读副本：内容来自已完成的本地实验；路径已转换。JSON为精选统计视图，逐句数据、预测、权重与完整审计输入未提交，详见 [记录说明](../../README.md)。

# Terminal experiment audit

**Date:** 2026-12-02. **Overall verdict: WARN. Integrity status: warn.**

No unresolved numerical mismatch, fabricated ground truth, missing registered evaluation, or test-driven DARE selection was found in the audited terminal evidence. Deterministic checks pass. WARN preserves the scientific and assurance limits below; it does **not** mean that registered predictions remain pending.

**Reviewer:** fresh native Codex task `/root/terminal_integrity_review`; requested `gpt-6-astra`, reasoning `ultra`. The tool returned a task identity, not a model or effort attestation, so actual model/effort are unknown. The routing helper was unavailable after the caller's documented resolver search; the native reviewer did run. Conservatively classified **same-family / provisional**, never cross-family acceptance. No GPU was used and no scientific artifact or code was modified by this reviewer.

**Binding:** final manuscript SHA-256 `dba05613a044ec7ded325555b0c051c9159b0bf51470607a7ca764879c255014`; application record `20f8cc767d04faa49c15badee1ebc7dc5d62d4dcdf19fd37f4b900af2527bd07`. The authoritative input manifest is `authoritative_input_hashes.json`, SHA-256 `1269f55731a1d92a327edc5f879c4f42a626eed459782d4005dc7e898e450754`: 6,625 files / 5,194,846,404 bytes rehashed, no missing files or changes since their checks. Hashing a historical file establishes its identity, not renewed semantic certification of every historical claim.

## Scope and terminal coverage

Read the listed execution, data, metrics, composition, selection, reporting, cost and plotting code directly. Reconstructed primary raw outputs and inspected receipts, freezes, retry archives, packages, manifests, tables and statistics. Read `FINAL_REPORT.md`, `claim_evidence.md`, all 25 response-map items, the completed manuscript's abstract/new §5.11/discussion/conclusion/limitations, and its application record. All three recommended `figures/r240_layout_v2` PNGs were opened and visually inspected; PDF/SVG identities were hashed but their rendered content was not independently opened.

Coverage is 1,583 complete evaluation units and 735,629 generated rows: 1,016 relevant OLD campaign units plus all 567 NEW units. NEW consists of 155 rank test units, 360 DARE dev units, 45 selected DARE test units and seven counterfactual gap units, totaling 256,320 formal generated rows. Nothing was imputed. The OLD campaign's still earlier historical manuscript tables and bibliographic authenticity are outside renewed semantic scope. The 143 prior Markdown table lines are preserved, which is a preservation check rather than authenticity certification.

`deterministic_snapshot.json` inherits the copied verifier's literal `scope="snapshot; terminal coverage pending"` and original `command` string. Those are static script metadata, not this run's completion verdict. It was actually run as `audit/terminal/check_snapshot.py`; its own current output has zero pending units and zero errors. `terminal_checks.json`, `final_artifact_checks.json`, `manuscript_checks.json` and this final report establish terminal coverage. Preliminary evidence was not overwritten. The earlier manuscript check is retained as `.pre_final_author_update`; all 64 new table rows were rerun against the final manuscript hash above.

## A. Ground truth provenance — PASS

Ground truth comes from dataset annotations through `scfc_lora/supplement/data.py:50,137,213`, `scfc_lora/span_data.py:81`, and `scfc_lora/supplement/runtime.py:370`, not model generations. Rebuilt both normalized manifests from source data and independently reconstructed all local Few-NERD supervised-parquet coarse-label rows: 131,767 train, 18,824 validation and 37,648 test; no mismatch. Every audited prediction's gold labels, example identity, scene/schema and row order agree with the frozen dataset manifest.

These are custom generative extraction evaluations, **not official benchmark evaluation equivalence**. Few-NERD is a coarse-type, positive-sentence scene construction; its 5,500 scene-test instances contain 5,055 unique normalized texts. CrossNER normalized text overlaps across train/validation, train/test and validation/test are respectively 5, 8 and 38; Few-NERD has none across these splits. These facts are disclosed in the final manuscript and must remain attached to its claims.

## B. Score normalization — PASS

`scfc_lora/span_metrics.py:9,35` computes raw TP/FP/FN and F1. The entity-set metric ignores repeated positions; the span-multiset metric retains position and multiplicity and counts invalid predictions as false positives. Independently parsed each raw generation, checked stored parsing and flags, and reconstructed both sets of counts/F1 across all 735,629 rows. No normalization by a prediction maximum or mean was found.

`scfc_lora/review_supplement/analysis.py:52` separately defines recovery as candidate F1 divided by the frozen I8 reference F1. Raw scores are also reported, and zero reference gives undefined recovery rather than a fabricated success. Gate fallbacks for undefined/failed source metrics and deterministic DARE tie ordering were exercised. Recovery is a relative comparison, not an absolute accuracy or reliability guarantee.

## C. Result existence, identity and completeness — PASS

All current claimed new outputs exist and match their primary evidence. Checked 714 evaluated package hashes, 38 OLD freeze entries and 1,005 NEW freeze entries. Verified all 155 trained model units and 42,000 contiguous finite logged updates, fixed-step configurations, frozen checkpoint hashes and evaluated package identities. Deployment tensor ranks, 32 q/v modules, BF16 factors, scale 16/r, tensor payload and physical files were checked; counterfactual inventories include routes and actual package sizes. Training/base-model caches are excluded from deployment storage, not silently claimed as eliminated compute.

All six calibrated DARE choices were independently recovered from all registered dev scores under `campaign.py:140,149`, rather than accepted from the freeze's conclusions. There were no exact winner ties; the specified smallest-p/then-lambda tie rule was separately tested:

| Seed | r16 winner (p, lambda) | r18 winner (p, lambda) |
| --- | --- | --- |
| 13 | (0.5, 1) | (0.5, 1) |
| 42 | (0.3, 1) | (0.3, 1) |
| 123 | (0.1, 1) | (0.3, 1) |

r8 remains the fixed (0.5, 1) anchor. All 360 dev units and 45 selected-test units are present; no unselected test candidate was substituted. Latest all-seed dev receipt/completion was **13:04:59.753659 UTC**; global freeze file mtime **13:05:31.974539 UTC**; earliest selected-test worker start **13:05:34.584942 UTC**. Checkpoint/package/source identities and logs are consistent with this ordering. This is local receipt/filesystem chronology, not an externally attested preregistration.

Inspected 12 retry/archive records and their hashes. Preserved failed work includes 75 known completed training updates and 768 written prediction rows; partially failed evaluation units were regenerated rather than mixed into formal metrics. Unflushed generation and failed-backward work remain unknown. Checked every NEW formal evaluation config uses batch 256, max length 384, max new tokens 160, highest matmul precision, TF32 off and autocast off.

All rebuilt report JSON matches (excluding reporting provenance timestamps). Every cell in all 3,776 CSV data rows matches the recomputed report structures; 50 numerical rows in `FINAL_REPORT.md`, 64 new manuscript data rows and 298 seed/metric figure-data records per layout were checked. Independent SciPy seed-paired t intervals/p-values and the two-primary-entity Holm adjustment match. The final abstract's 356 Han characters / 446 total characters and all 21 application-record source hashes also check.

**Resolved cost finding:** original `scripts/review_cost_ledger.py:85,117,254` misclassified `jobs/r203c_allocator_witness/receipt.json` (83.15395212173462 seconds) as unknown/formal and incorrectly said that witness lacked a wrapper receipt. The preserved original ledger is not authoritative for purpose subtotals. Inspected `scripts/correct_review_cost_classification.py:25` and verified the correction changes only classification/derived subtotals/coverage explanation, preserving every scientific count, prediction, receipt and timing. Canonical `cost_ledger_corrected.json` independently yields 65 formal attempts / 27,892.05216884613 worker-seconds and three engineering attempts / 163.31327319145203 worker-seconds; 55 receipts completed and 13 failed. Future reuse of the original ledger generator still needs this explicit correction. Worker durations can overlap and are not exclusive GPU-hours.

## D. Executed metric paths — PASS

The claimed metric path is live: `worker.py:19,25,40,109` calls `runtime.evaluate` (`runtime.py:298`), which writes dataset-grounded prediction rows and calls `compute_span_metrics`; those persisted counts feed `analysis.py` and `reporting.py`. Raw-to-summary replay proves the claimed outputs are produced by that path. Serialization roundtrip/invalid-output diagnostics are engineering checks, not scientific performance. No phantom metric claim was found in the current scoped reports.

## E. Scientific scope — WARN, qualifications retained

All registered units are complete, but completeness does not remove these limitations:

1. Three CrossNER seeds and five Few-NERD seeds, five domains and 11 constructed scenes, one fixed base model and the declared budgets do not establish general deployment reliability. Historical test exposure and known scene construction remain; the threshold timeline proves local ordering only.
2. Rank sweeps fix alpha at 16, so rank and alpha/r scaling change together. They are external baselines, not a pure-rank causal intervention or newly selected internal actions for P.
3. DARE is the recorded dense drop/rescale task-vector mean with CUDA FP32 SVD and BF16 low-rank deployment, not universal evidence about DARE or merging. Near-payload pairs differ by 5,120 payload bytes, differ in physical package size, and do not equalize representation, training or calibration cost. F2 and F2-src0 themselves have entity feasibility only 2/3 and span 0/3.
4. Replayed all three 10,000-replicate statistical outputs exactly. Text-cluster weights are shared across methods/scenes/seeds, preserving duplicate-text dependence. These intervals condition on trained models and frozen choices; they are not joint training/data guarantees, equivalence tests or reliability lower bounds. Tiny-seed t intervals remain descriptive and assumption-dependent; validation candidate-percentile summaries are not a mean confidence interval.
5. P remains Few-NERD entity 3/5, with P span 0/3 and 0/5. Few-NERD I2 entity is 5/5 with 74.1540% actual-package savings, but span is 0/5. J's Few-NERD span passes (seeds 123, 3407) are all-I8/zero-savings; positive-saving span-feasible seeds are 0/5. No source-gate failure explains these two all-I8 choices. CrossNER rank performance is nonmonotonic. These negative results remain in the manuscript, claims and figures.

The final scoped prose does not claim official-score equivalence, universal sharing superiority, positive-saving span reliability, pure-rank causality, or continuous-learning retention. WARN therefore records the evidence's limits, not an unresolved overclaim in the current new text.

## F. Evaluation classification — PASS

Formal train/dev/test and counterfactual evaluations are **real_gt** (dataset-provided annotations under the custom task/metrics). Counterfactuals reuse audited raw predictions with validation-frozen choices; they are not additional independent model runs. Profiling, target-roundtrip, random-matrix/SVD and allocator witnesses are engineering diagnostics; synthetic numerical witnesses are **simulation_only**, not performance evidence. No model-generated reference, self-supervised proxy or human evaluation is asserted.

## Claim impact and follow-through

**Supported within scope:** exact registered inventories/counts; actual package accounting; the recorded validation choices and pre-selected-test ordering; bounded macro-F1 comparisons; and the negative/failed-feasibility findings above. **Needs the existing qualifiers:** custom task/metric interpretation, frozen post-review comparisons, rank/scale sweeps, adapted near-payload DARE comparisons, conditional uncertainty and all finite-seed acceptance counts. **Unsupported:** universal superiority, official benchmark parity, strict-span reliability with savings, continual-learning retention, externally attested preregistration, or cross-family review acceptance.

No additional scientific repair is required for the audited artifacts. Keep the corrected cost ledger canonical and preserve the stated qualifications. A future artifact or manuscript change needs a new identity/check; later completion records may link this verdict but cannot upgrade it to cross-family acceptance. The reviewed manuscript's “await fresh reviewer” header records submission state; this hash-bound report supplies the subsequent audit state without rewriting that manuscript.

Reproduction evidence: `check_snapshot.py`, `check_statistics.py`, `check_terminal.py`, `check_final_artifacts.py`, `check_manuscript.py`, their stdout/JSON outputs, and `final_input_recheck.json`. The first `check_final_artifacts` attempt failed on the reviewer's mistaken timestamp key and is preserved as `check_final_artifacts_attempt1.py`/stdout; fixing that verifier key and rerunning produced zero errors. `trace/001-terminal.request.json`, supplementary requests, `trace/001-terminal.response.md` and `trace/run.meta.json` retain the reviewer request, full final response, route and completion metadata.
