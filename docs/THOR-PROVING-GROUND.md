# Thor proving ground — palaver-math

The figures below were measured with 0.1.1. In 0.2.0 `find_coalitions` no longer
builds a distance matrix, dialogue chains deeper than 1000 are refused (the
chain experiment now uses 1001 statements), and nothing here was measured again.

Measured 2026-12-26 on the fleet's Jetson AGX Thor, exercising the
crate's public API at scale through
[`examples/thor_proving_ground.rs`](../examples/thor_proving_ground.rs).
Every input is deterministic (SplitMix64, fixed seeds in the harness),
so counts, rounds, and distances reproduce exactly on any machine;
only the timings move. Three consecutive runs agreed within ~2% on
every timing below; the table shows the middle run.

## Hardware / toolchain

- NVIDIA Jetson AGX Thor, 14-core Arm (aarch64), 122 GiB RAM
- Linux 6.8.12-1029-tegra, rustc/cargo 1.100.1, `--release`
- Single-threaded (the crate has no parallelism); build capped at
  `CARGO_BUILD_JOBS=4`

## Reproduce

```bash
cargo run --release --example thor_proving_ground
```

Total harness runtime on the Thor: ~1.7 s.

## Exp 1 — Consensus convergence vs participant count

Positions uniform in [-1, 1]^8, influence uniform in [0.5, 1.5),
`PalaverSession::with_params(threshold = 0.01, max_rounds = 200)`.

| participants | setup | `compute_consensus` | rounds | initial dist | final dist | confidence |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.03 ms | 0.27 ms | 9 | 1.5533 | 0.009399 | 0.9906 |
| 1,000 | 0.15 ms | 2.66 ms | 9 | 1.6168 | 0.008863 | 0.9911 |
| 10,000 | 1.84 ms | 24.5 ms | 9 | 1.6116 | 0.008854 | 0.9911 |
| 100,000 | 6.9 ms | 105 ms | 9 | 1.6104 | 0.008852 | 0.9911 |

What it proves:

- **Rounds are population-independent** (9 at every scale): each round
  contracts mean distance by a factor set by the openness distribution
  `1/(1+influence)`, not by headcount. Wall time is linear in n
  (~1 µs/participant for the whole 9-round run at n = 100k).
- **Distance history is monotone non-increasing** at every scale
  (checked snapshot by snapshot), and `convergence_rate` ≈ −0.200/round
  matches the geometric contraction.
- **Center drift shrinks with n**: final center vs the initial
  influence-weighted center drifts 0.0168 (n=100) → 0.00094 (n=100k).
  The drift is real — heterogeneous openness means the weighted center
  is not an exact fixed point — and it averages out as predicted.
- **`predict_consensus` is exact**: predicted vs actual final position
  differed by 0.0 at every scale (it replays the same update rule on a
  snapshot).

## Exp 2 — Coalition detection scaling (the quadratic wall, honestly)

8 planted clusters in 4D (centers on a radius-5 circle, σ≈0.04 spread),
threshold 0.5. `find_coalitions` precomputes an n×n distance matrix.

| participants | time | coalitions found | sizes | scaling exponent vs previous |
|---:|---:|---:|---:|---:|
| 500 | 0.89 ms | 8 | 62–63 | — |
| 1,000 | 3.5 ms | 8 | 125 | 1.99 |
| 2,000 | 14.6 ms | 8 | 250 | 2.04 |
| 4,000 | 58 ms | 8 | 500 | 2.00 |
| 8,000 | 356 ms | 8 | 1,000 | 2.65 |

- Planted clusters recovered exactly at every scale; result verified
  to be a partition (disjoint, covers everyone).
- Scaling is cleanly quadratic (exponent ≈ 2.0) until n = 8,000,
  where the 512 MiB distance matrix leaves cache and the exponent
  jumps to ~2.65. Practical guidance: this API is comfortable to
  ~4k participants (58 ms); beyond that, pre-cluster or subsample.
- Threshold sweep at n = 2,000 (same population): coalition count
  799 @ 0.05 → 252 @ 0.1 → 25 @ 0.25 → **8 @ 0.5–2.0** (the planted
  truth, stable across a 4× threshold range) → 14 @ 4.0 → 3 @ 8.0.
  The non-monotonic bump at 4.0 is greedy complete-linkage behavior:
  an over-wide radius absorbs cross-cluster members early, after which
  the diameter constraint rejects the rest of their home cluster.
  Worth knowing before trusting a single threshold on real data.

## Exp 3 — Primitives on 1M participants, 16D

| function | time | value |
|---|---:|---:|
| `compute_center` | 90 ms | center[0] = −0.000187 |
| `influence_weighted_center` | 61 ms | center[0] = −0.000068 |
| `consensus_distance` | 148 ms | 2.2949 |
| `coalition_strength` | 60 ms | 0.3035 |

16M coordinates processed in 60–150 ms per call (~100–270M
coordinates/sec). Mean distance 2.2949 for uniform [-1,1]^16 sits where
theory puts it (≈ √(16/3) · c with c ≈ 0.99), and both centers land
within 2×10⁻⁴ of the true origin.

## Exp 4 — Dialogue trees at scale

| shape | nodes | build | depth | shortest path | path time |
|---|---:|---:|---:|---:|---:|
| balanced binary tree | 262,143 | 17 ms | 17 | 18 nodes | 21 ms |
| wide root | 100,001 | 4.3 ms | 1 | 2 nodes | 2.9 ms |
| deep chain | 2,000 | 0.14 ms | 1,999 | 2,000 nodes | 68 ms |

This experiment caught a real bug, fixed in 0.1.1: the original
`build_dialogue_tree` cloned each child into its parent at insertion
time, so grandchildren attached to the flat-list copy instead of the
tree copy — **every level below depth 1 was silently dropped** (a
4-statement chain returned depth 1 and a 2-node "consensus path").
The fix assembles subtrees bottom-up by index order (parents always
precede children in the input), moving each node exactly once, and
`find_consensus_path_nodes` now BFS-walks references with parent
pointers instead of queueing a cloned path per frontier node.
Regression tests pin the chain and nested-branch shapes.

Known remaining cost, by API design: the path returns owned
`DialogueNode`s including their subtrees, so cloning the root of a
262k tree dominates the 21 ms path time, and a 2,000-deep chain path
is O(depth²) in cloned subtree bytes (68 ms). Callers who only need
statements should read `.statement` and drop the nodes promptly.

## Cross-device stub (ProArt / RTX 4050 lane)

To fill in on the ProArt (x86-64, RTX 4050 — CPU numbers only; this
crate is CPU math): clone, `cargo run --release --example
thor_proving_ground`, and append a column. Inputs are seed-identical,
so every count/round/distance must match the tables above exactly;
any mismatch is a bug report, not noise.

| measurement | Thor (aarch64) | ProArt (x86-64) |
|---|---:|---:|
| exp1 n=100,000 run | 105 ms | 154 ms |
| exp2 n=8,000 | 356 ms | 664 ms |
| exp3 consensus_distance 1M×16 | 148 ms | 132 ms |
| exp4 binary tree build+path | 38 ms | 34 ms |

Measured 2026-12-26 on the ProArt (x86-64, RTX 4050 host, CPU side) under fleet load; deterministic counts/checksums matched the Thor run exactly, only rates moved.

## GPU arm (Thor, 2026-12-26 evening)

Mass-conserving gossip consensus at population scale, PyTorch float64 on
the Jetson AGX Thor GPU (98% util during the run), harness
`thor_math_queue.py` in freecps-rs `gpu/` (`exp_palaver`), receipts in
`~/thor-gpu-math/results.jsonl` on the Thor. Ring averaging
`x_i <- (x_{i-1}+2x_i+x_{i+1})/4`, initial positions N(0,1).

| participants | steps | wall | participant-steps/s | mass drift (rel) | final std |
|---:|---:|---:|---:|---:|---:|
| 1,000,000 | 2,000 | 0.55 s | 3.66e9 | 3.5e-15 | 0.0945 |
| 4,000,000 | 1,000 | 1.85 s | 2.17e9 | 2.3e-16 | 0.1123 |

Mass/mean conservation holds to float64 roundoff at 4M participants.
Honest note: ring gossip contracts slowly (std 1 -> 0.09 in 2000 steps);
this proves the invariant and throughput at scale, not fast consensus —
the crate's influence-weighted update above contracts far faster per round.
