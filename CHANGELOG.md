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
- The history of one consensus run is bounded; the run itself still goes on to `max_rounds`.

## [0.1.1] - 2026-12-26

### Fixed

- `build_dialogue_tree` silently dropped every level below depth 1:
  children were cloned into their parent at insertion time, so
  grandchildren attached to the flat-list copy instead of the tree
  copy. A 4-statement chain returned depth 1 and a truncated
  consensus path. Construction now assembles subtrees bottom-up by
  index order, moving each node exactly once. Regression tests pin
  the deep-chain and nested-branch shapes.
- `find_consensus_path_nodes` queued a cloned path (subtrees
  included) per BFS frontier node — quadratic on wide trees. It now
  walks references with parent pointers and clones only the winning
  path.
- `DialogueNode::depth` is iterative; deep chains no longer risk
  call-stack overflow.

### Changed

- License metadata aligned to the shipped `LICENSE` file: MIT
  (0.1.0 declared `MIT OR Apache-2.0` but shipped only the MIT text).

### Added

- `examples/thor_proving_ground.rs` + `docs/THOR-PROVING-GROUND.md`:
  the math exercised at scale on a Jetson AGX Thor (100k-participant
  consensus, coalition-detection scaling, 1M×16 primitives, 262k-node
  dialogue trees), with deterministic inputs and reproduction steps.

## [0.1.0]

- Initial release: pure-Rust port of the PyPI `palaver-math` package —
  consensus primitives, `PalaverSession` iterative convergence,
  coalition detection, convergence analysis, dialogue trees.
