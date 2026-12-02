> 仓库阅读副本：内容来自已完成的本地实验；路径已转换。JSON为精选统计视图，逐句数据、预测、权重与完整审计输入未提交，详见 [记录说明](../../README.md)。

# R240 Visual Review

Reviewed at 2026-12-02T14:10:02.652654+00:00.

## Outcome

Completed the requested PNG visual inspection and deterministic data checks. Use `r240_layout_v2/` as the reviewed layout. The original `r240/` render is preserved unchanged. Three figure sets are available in vector PDF, editable-text SVG, and 300-dpi PNG. No training, inference, frozen code, scientific report, or policy definition was changed.

## Render inspection

- `rank_recovery`: opened both versions. The revised version moves all seed legends outside the plotting regions; four panels retain the 0.95 line, discrete tested ranks, and complete seed inventory (CrossNER n=3; Few-NERD n=5). No clipped axis labels, legend/data overlap, or scene-level error bars.
- `sensitivity_risk_package`: opened both versions. Original dense parameter labels were replaced only in the new version by letter callouts and a parameter key. All six panels are readable and unclipped; pale points are seeds and solid points are seed means. The callouts below zero are annotations, not negative risk observations. Use this wide figure at full width / landscape appendix size; do not shrink it into one column.
- `dare_near_payload`: opened both versions. All four panels show the same three paired seeds. Tensor-payload and actual-package decimal MB labels are readable and distinct; captions state that near payload does not equal identical representation or training/calibration budget.

## Data and format checks

- The complete reporting manifest, protocol and M0 identities, and all three report SHA-256 values passed the plotting entry point checks before rendering and again after visual inspection.
- All rank/risk/DARE scientific arrays in the original render, layout revision and freshly loaded frozen reports are exactly equal after JSON normalization.
- All 70 rank recovery observations, all risk mean coordinates from 192 seed/metric observations, and 12 DARE seed trajectories were checked against Matplotlib artist coordinates. Each rank panel retains its 0.95 reference line.
- All nine output file hashes match `figure_data.json`; PDFs each contain one vector page with extractable text and no raster images; SVGs contain text and no raster images; PNGs decode successfully.
- Figure scripts, data, captions, validation JSON, a repeatable validation script and LaTeX includes are stored beside the reviewed output.

## Provenance

- Reporting manifest SHA-256: `3023bd520a3535cb33518f95688f8e1d20dd08baeda560370751d226b625fe47`.
- Layout script: `scripts/plot_review_supplement_layout_v2.py`; SHA-256 `1d6776ad0906ce6cf43b7449cdf14ed2215311a5022687a09c2701332dc7c93d`.
- Reviewed `figure_data.json` SHA-256: `c07d7c2cde0a2e28dd203aa7a42f304a5d0e594cfd4b07d83c9b107afb7fe6ff`.

## Reviewed figure files

| File | SHA-256 |
| --- | --- |
| [rank_recovery.pdf](rank_recovery.pdf) | `130a24fde8063ffdda7f5acc17cecaef60c542a00764e1e6e158a0227626eca5` |
| [rank_recovery.svg](rank_recovery.svg) | `ae9cfe034c259d0ff905fc08e467f35b2d313e6313e61f8960eac59acedbf659` |
| [rank_recovery.png](rank_recovery.png) | `2c627a64581ed169bde5331a0df9d722644a2ef78567ca5e2905b019bbf7ef82` |
| [sensitivity_risk_package.pdf](sensitivity_risk_package.pdf) | `c08b38609ce5c688d79dcbcae66f6777296fb2ac664ac5b584a35b3140fdce8e` |
| [sensitivity_risk_package.svg](sensitivity_risk_package.svg) | `269ddf14a8c3c0a3e9a3f670935c540be7c52720c665fb057e988aa6eebf7bf4` |
| [sensitivity_risk_package.png](sensitivity_risk_package.png) | `54a0b02d1a05ca1eb606d2c24fda38500114d78bec980654375fdb782bbe9ef3` |
| [dare_near_payload.pdf](dare_near_payload.pdf) | `c51851210575ca09bdec9cef9f3d6d463061e5f8e72a49bf1a1b8c1f2e81a8e6` |
| [dare_near_payload.svg](dare_near_payload.svg) | `1a6f02094ec8986212baed04c02f480679b359c46d7a4d8531353626fcb73887` |
| [dare_near_payload.png](dare_near_payload.png) | `59f03b292e9baec43147131c0db5b205c868e4a9fd9bed6fe88fd7b489d35f66` |

## Source report files

| Source | SHA-256 |
| --- | --- |
| [rank_sweep.json](../tables/rank_sweep.json) | `2f356095570403da3ec67ceeb34241ac3c1832d6c070bb7473be0745102125d8` |
| [dare.json](../tables/dare.json) | `c5f226dbe92d716b6a2e731ee752f7bbea51509b29b002093d7d93590112f534` |
| [counterfactuals.json](../statistics/counterfactuals.json) | `630b59baa3a55573bcef0efd68710e663aa57f18748adc5382411addc62a5732` |

## Review scope

This records actual image inspection by the plotting agent and executable consistency checks. It is not an independent scientific-result audit or a claim of conference acceptance. The optional skill reviewer-routing helper was not installed at any canonical resolution path; that separate reviewer slot is `REVIEW_UNAVAILABLE`, and no independent figure-review verdict is fabricated. Final manuscript placement should preserve the readable sizing noted above.
