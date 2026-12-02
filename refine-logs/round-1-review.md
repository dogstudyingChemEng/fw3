# Round 1 Method Review

## Reviewer Scores

- Problem Fidelity: 9.0/10
- Method Specificity: 6.5/10
- Contribution Quality: 6.5/10
- Frontier Leverage: 7.0/10
- Feasibility: 5.5/10
- Validation Focus: 6.5/10
- Venue Readiness: 6.0/10
- Weighted overall score: 6.90/10
- Verdict: REVISE
- Anchor drift: low, but the Schema/text encoder must not become an unknown-scene router and basis promotion must remain tied to known-Schema IE functional preservation.

## Main Concerns

1. The projection metric was parameter-space based and did not guarantee functional compatibility.
2. Residual selection, stopping, and cost accounting were underspecified.
3. Basis promotion risked becoming an expensive, contamination-prone continual adapter loop.
4. The proposal had too many parallel loss terms and mechanisms.
5. Rank-1 factor scale ambiguity, dictionary versioning, deployment state, and old-data update cost were not defined.

## Simplification and Required Changes

- Remove pooled text encoder from the core; keep Schema-only conditioning for support/initialization.
- Use one constrained objective: minimize new loss plus persistent parameter cost subject to an old-scenario loss constraint.
- Make fixed dictionary + residual allocation the main algorithm; make basis promotion optional and infrequent.
- Reuse one function-space projection/compatibility metric for projection, residual selection, and promotion.
- Normalize rank-1 atoms and absorb scale into scene coefficients.
- Define versioning, rollback, persistent state, and full cost accounting.
