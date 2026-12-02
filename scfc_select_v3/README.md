# SCFC-Select v3

The v3 entry point is `scfc_select_v3.run.run_stream`. It accepts independently
trained temporary adapters and reuses the v2 FISTA, per-module SVD and joint
rank-r residual construction, block-sparse residuals, and extraction evaluator.
Every admission evaluates all supplied reusable groups plus a first-class
isolation candidate using the same deterministic screening subset of at most
2,048 dev examples per scene, including all previously admitted scenes. The
complete Pareto frontier for the candidate grid uses these screening results
and actual serialized deployment bytes. The explicitly selected candidate is
then evaluated on complete dev, with its full-dev results recorded separately.
Each admission writes the seven JSON artifacts under `step<N>_<scene>/`.

The real JVP campaign explicitly selects the validated `jvp` signature backend.
Its derivative scope is the local attention output at frozen base-model inputs;
it is not an end-to-end logit Jacobian. Function responses support projection
and compatibility analysis. Candidate comparison uses actual extraction
metrics and deployment bytes without a fixed F1 acceptance threshold.

`V3Config(deployment_policy=None)` retains the complete frontier without
silently choosing a deployment state; the streaming driver returns
`frontier_pending` at that admission. Set `deployment_policy` to
`"storage_first"` or `"accuracy_first"` only when a deployment preference is
known. Each new run requires a new, empty output directory. Dictionary
consolidation is exposed by `consolidation.py` and is never required by the
admission path.
