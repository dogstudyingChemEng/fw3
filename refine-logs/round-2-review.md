# Round 2 Method Review

- Problem Fidelity: 9.2/10
- Method Specificity: 7.3/10
- Contribution Quality: 7.1/10
- Frontier Leverage: 7.3/10
- Feasibility: 6.4/10
- Validation Focus: 7.6/10
- Venue Readiness: 7.0/10
- Weighted overall score: 7.53/10
- Verdict: REVISE

## Required fixes

1. Choose a linear function-space signature or a fully nonlinear projection; do not mix nonlinear Φ with linear dictionary reconstruction.
2. Define a common cross-scene signature space for residual promotion.
3. Correct old-scene constraints: fixed-dictionary onboarding does not alter old codes; consolidation evaluates refitted old codes under the new dictionary.
4. Add an explicit symbolic new-scene target constraint before minimizing cost.
5. Count dictionary versions, affected codes, metadata, snapshots and garbage collection in persistent cost; separate bytes from management operations.
6. Normalize both rank-1 factors and move all scale/sign to coefficients.
7. Use a full-vector or layer-tagged dictionary notation so projection dimensions are unambiguous.
8. Treat full temporary-LoRA fallback as a persistent, fully counted exception state.
9. Close the versioning and rollback lifecycle.
