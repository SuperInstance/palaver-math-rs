# palaver-math

> Dialogue and consensus mathematics — West African palaver tradition as iterative
> convergence, coalition formation, and dialogue trees. Began as a pure-Rust port of the
> [PyPI `palaver-math`](https://pypi.org/project/palaver-math/) package.

![Crates.io](https://img.shields.io/crates/v/palaver-math.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## What This Does

`palaver-math` models group decision-making as iterative consensus convergence,
inspired by the West African *palaver* — a community dialogue under a baobab
tree. It provides sessions where participants hold position vectors, vote on
proposals, and gradually converge toward consensus. It detects convergence
rates, predicts final consensus positions, finds coalitions (clusters of nearby
positions), and builds dialogue trees.

Use it for multi-agent consensus, deliberative democracy simulations,
collaborative filtering, or any scenario where distributed actors need to agree.

## The Cultural Root

In many West African traditions, a *palaver* is a community gathering under a
tree where disputes are resolved through dialogue until consensus is reached.
There is no vote — discussion continues until everyone agrees. The
mathematical insight: **consensus is an iterative convergence process** where
each participant's position drifts toward the group center weighted by
influence. This is identical to distributed averaging algorithms in computer
science and opinion dynamics in statistical physics.

## Install

Add to your `Cargo.toml`:

```toml
[dependencies]
palaver-math = "0.2"
```

Or fetch from the command line:

```bash
cargo add palaver-math
```

## Quick Start

```rust
use palaver_math::{
    build_dialogue_tree, coalition_strength, compute_center,
    find_coalitions, find_consensus_path_nodes, StatementRecord,
};
use palaver_math::PalaverSession;

// Start a consensus session
let mut session = PalaverSession::with_params(0.5, 100);

// Add participants with positions (e.g., 2D policy space)
session.add_participant(&[1.0, 0.0], Some("conservative"), 1.0).unwrap();
session.add_participant(&[0.0, 1.0], Some("progressive"), 1.0).unwrap();
session.add_participant(&[0.5, 0.5], Some("moderate"),    1.0).unwrap();

// Add a proposal and accept it
let prop = session.add_proposal(&[0.4, 0.4], None).unwrap();
session.vote(0, prop).unwrap();

// Run the full consensus loop
let result = session.compute_consensus();
println!("Center: {:?}", result.position);
println!("Confidence: {}", result.confidence);
println!("Rounds: {} (converged: {})", result.rounds, result.converged);

let spread = coalition_strength(&[[0.0, 0.0], [1.0, 0.0]]).unwrap();
println!("Strength: {spread:.2}");

// Find coalitions
let coalitions = find_coalitions(
    &[
        &[1.0_f64, 0.0][..],
        &[1.05, 0.0][..],
        &[0.0, 1.0][..],
    ],
    0.5,
)
.unwrap();
for c in &coalitions {
    println!("Coalition of participants {c:?}");
}

// Dialogue tree
let stmts = vec![
    StatementRecord { statement: "We should build the road".into(),  speaker: Some("A".into()), parent: None },
    StatementRecord { statement: "But what about the river?".into(),  speaker: Some("B".into()), parent: Some(0) },
    StatementRecord { statement: "We can build a bridge".into(),      speaker: Some("C".into()), parent: Some(1) },
];
let tree = build_dialogue_tree(&stmts).unwrap();
let path = find_consensus_path_nodes(&tree);
for node in &path {
    println!("→ {} (by {:?})", node.statement, node.speaker);
}

// Geometric consensus primitives
let center = compute_center(&[
    &[0.0_f64, 0.0][..],
    &[2.0, 2.0][..],
]).unwrap();
println!("Geometric center: {:?}", center); // [1.0, 1.0]
```

## API Reference

### Consensus primitives (`consensus` module)

| Function | Description |
|----------|-------------|
| `compute_center(participants)`                       | Geometric centroid of participant positions. |
| `consensus_distance(participants)`                  | Mean Euclidean distance to the center. `0.0` = perfect agreement. |
| `influence_weighted_center(participants, weights)`  | Weighted centroid (uniform weights when `None`). |

All return `Result<_, PalaverError>` and reject non-finite input.

### Session (`session` module)

| Item | Description |
|------|-------------|
| `PalaverSession::new()` / `with_params(threshold, max_rounds)` | Construct a session. |
| `add_participant(position, name, influence)` | Register a participant; returns index. |
| `add_proposal(position, proposer)`          | Add a proposal; returns index. |
| `vote(participant_idx, proposal_idx)`       | Accept a proposal — participant's position shifts toward it. |
| `compute_consensus()`                       | Run the iterative loop; returns `ConsensusResult { position, confidence, rounds, converged }`. `position` is the influence-weighted centre. |
| `participants_snapshot()` / `history()` / `round()` / `threshold()` | Inspectors. |

### Coalitions (`coalition` module)

| Function | Description |
|----------|-------------|
| `find_coalitions(participants, threshold)`  | Greedy clustering where every pair is within `threshold`. |
| `coalition_strength(participants)`         | Cohesion score in `[0, 1]` via `1 / (1 + avg_distance)`. |
| `merge_adjacent(coalitions, threshold)`     | Union coalitions whose members are within `threshold` index-distance. |

### Convergence (`convergence` module)

| Function | Description |
|----------|-------------|
| `convergence_rate(history)`                  | Mean step-to-step change in `consensus_distance`. Negative ⇒ converging. `None` if not known. |
| `predict_consensus(session, max_rounds)`     | Run the convergence loop on a copy and return the predicted center. |
| `is_converging(history)`                     | `Some(true)` when the final distance is ≤ the first. |

### Dialogue (`dialogue` module)

| Item | Description |
|------|-------------|
| `DialogueNode { statement, speaker, responses }` | Single statement in a tree. |
| `StatementRecord { statement, speaker, parent }` | Input record for `build_dialogue_tree`. |
| `build_dialogue_tree(records)`                | Construct a tree from a flat list. Exactly one root, first; chains up to 1000 deep. |
| `find_consensus_path(tree)` / `find_consensus_path_nodes(tree)` | BFS shortest root-to-leaf path. |

### Errors

A crate-local `PalaverError` enum (`Validation`, `Index`) is used as the
return type of fallible APIs. It implements `Display`, `Error`, `Clone`,
`PartialEq`, and `Debug`.

## The Math

**Consensus distance:**
`D = (1/n) Σᵢ ||pᵢ − c||` where `c = (1/n) Σᵢ pᵢ`.

**Weighted center:**
`c = (Σᵢ wᵢ pᵢ) / (Σᵢ wᵢ)`.

**Position update on vote:**
`pᵢ(t+1) = pᵢ(t) + αᵢ · (q − pᵢ(t))` where `αᵢ = 1 / (1 + influenceᵢ)`
and `q` is the accepted proposal.

**Coalition strength:**
`s = 1 / (1 + D)`, with `D` the consensus distance of the group.

**Convergence rate:**
`r = (1/T) Σₜ (D(t+1) − D(t))`. Negative `r` ⇒ the group is converging.

## Relationship to PyPI `palaver-math`

This crate began as a port of the `palaver-math` Python package. From 0.2.0 it
differs: results are influence-weighted, bad input is an error and some
signatures changed. The Python source lives at
<https://github.com/SuperInstance/palaver-math-pypi>.

## Proving ground

The math is exercised at scale on a Jetson AGX Thor (100k-participant
consensus, coalition-detection scaling, 262k-node dialogue trees) in
[`examples/thor_proving_ground.rs`](examples/thor_proving_ground.rs);
measured results and reproduction steps live in
[`docs/THOR-PROVING-GROUND.md`](docs/THOR-PROVING-GROUND.md).

## License

MIT.

## Limitations

Positions are dense `f64` vectors in a shared coordinate space; the crate
does not learn that space, weight dimensions, or handle missing data.
Consensus/coalition results are geometric summaries of the inputs, not
evidence that real participants agree. Invalid input (empty, ragged, or
non-finite positions) is rejected with an error rather than repaired.

## Related crates

[qprobe](https://crates.io/crates/qprobe) (calibration receipts for the
judges whose answers feed a session) ·
[training-throttle](https://crates.io/crates/training-throttle)
(backpressure when consensus rounds run hot).
