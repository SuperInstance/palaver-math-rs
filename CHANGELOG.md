# Changelog

## 0.2.0

Breaking:

- `add_proposal`, `find_coalitions` and `coalition_strength` return `Result`; `convergence_rate` and `is_converging` return `Option`.
- `ConsensusResult` has a `converged` field, and its `position` is now the influence-weighted centre (also in `predict_consensus`).
- Licence is MIT only.

Fixed:

- `build_dialogue_tree` lost replies to replies.
- Mismatched dimensions could panic; non-finite input was accepted.
- Very long reply chains could overflow the stack; they are now refused above 1000.
- The history of one consensus run is bounded.
