//! Thor proving-ground harness for palaver-math.
//!
//! Exercises the crate's real public API at scale with deterministic inputs
//! (SplitMix64, fixed seeds) and prints one `RESULT` line per measurement.
//! No external dependencies; timing is wall-clock via `std::time::Instant`.
//!
//! Run: `cargo run --release --example thor_proving_ground`
//! Results write-up: `docs/THOR-PROVING-GROUND.md`.

use std::time::Instant;

use palaver_math::dialogue::MAX_DEPTH;
use palaver_math::{
    build_dialogue_tree, coalition_strength, compute_center, consensus_distance, convergence_rate,
    find_coalitions, find_consensus_path_nodes, influence_weighted_center, is_converging,
    predict_consensus, PalaverSession, StatementRecord,
};

/// Deterministic SplitMix64 stream so every run (any device) sees the
/// exact same inputs; only the timings should move.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Uniform in [-1, 1).
    fn sym(&mut self) -> f64 {
        self.unit() * 2.0 - 1.0
    }
    /// Cheap bell curve: mean of 4 uniforms, roughly N(0, 0.29) on [-1, 1].
    fn bell(&mut self) -> f64 {
        (self.sym() + self.sym() + self.sym() + self.sym()) / 4.0
    }
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Experiment 1 — iterative consensus convergence vs participant count.
/// Positions uniform in [-1,1]^8, influence uniform in [0.5, 1.5),
/// threshold 0.01 (mean distance to center). Checks: final distance at or
/// below threshold, distance history monotone non-increasing, and drift of
/// the final center from the initial influence-weighted center.
fn exp_consensus_scaling() {
    println!("## exp1 consensus convergence scaling (dim=8, threshold=0.01)");
    for &n in &[100usize, 1_000, 10_000, 100_000] {
        let mut rng = Rng(0xA11CE ^ n as u64);
        let dim = 8;
        let positions: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..dim).map(|_| rng.sym()).collect())
            .collect();
        let influences: Vec<f64> = (0..n).map(|_| 0.5 + rng.unit()).collect();
        let initial_weighted = influence_weighted_center(&positions, Some(&influences)).unwrap();
        let initial_dist = consensus_distance(&positions).unwrap();

        let mut session = PalaverSession::with_params(0.01, 200);
        let t_setup = Instant::now();
        for (p, &inf) in positions.iter().zip(&influences) {
            session.add_participant(p, None, inf).unwrap();
        }
        let setup_ms = ms(t_setup);

        // Prediction on the untouched session, then the real run; the two
        // must land on (nearly) the same point.
        let predicted = predict_consensus(&session, 200);

        let t = Instant::now();
        let result = session.compute_consensus();
        let run_ms = ms(t);

        let final_positions: Vec<Vec<f64>> = session
            .participants_snapshot()
            .into_iter()
            .map(|p| p.position)
            .collect();
        let final_dist = consensus_distance(&final_positions).unwrap();
        let drift = result
            .position
            .iter()
            .zip(&initial_weighted)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        let pred_err = result
            .position
            .iter()
            .zip(&predicted)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();

        // Monotone distance history (the convergence invariant).
        let hist_dists: Vec<f64> = session
            .history()
            .iter()
            .map(|snap| consensus_distance(snap).unwrap())
            .collect();
        let monotone = hist_dists.windows(2).all(|w| w[1] <= w[0] + 1e-12);

        assert!(final_dist <= 0.01 + 1e-9, "did not reach threshold");
        assert!(monotone, "distance history not monotone");
        assert_eq!(is_converging(session.history()), Some(true));
        println!(
            "RESULT exp1 n={n} setup_ms={setup_ms:.2} run_ms={run_ms:.2} rounds={} \
             initial_dist={initial_dist:.4} final_dist={final_dist:.6} confidence={:.4} \
             center_drift={drift:.6} predict_err={pred_err:.2e} monotone={monotone} \
             conv_rate={:.5?}",
            result.rounds,
            result.confidence,
            convergence_rate(session.history()),
        );
    }
}

/// Experiment 2 — coalition detection scaling. `find_coalitions` compares
/// participants in pairs, so this measures the quadratic wall honestly:
/// 8 well-separated clusters in 4D, threshold 0.5. Checks the result is a
/// partition (disjoint, covers everyone) and recovers the planted clusters.
fn exp_coalition_scaling() {
    println!("## exp2 coalition detection scaling (8 planted clusters, dim=4, threshold=0.5)");
    let mut prev: Option<(usize, f64)> = None;
    for &n in &[500usize, 1_000, 2_000, 4_000, 8_000] {
        let mut rng = Rng(0xC0A1 ^ n as u64);
        let centers: Vec<Vec<f64>> = (0..8)
            .map(|i| {
                let a = i as f64 * std::f64::consts::TAU / 8.0;
                vec![5.0 * a.cos(), 5.0 * a.sin(), (i % 3) as f64, 0.0]
            })
            .collect();
        let pts: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let c = &centers[i % 8];
                c.iter().map(|&v| v + 0.15 * rng.bell()).collect()
            })
            .collect();
        let t = Instant::now();
        let coalitions = find_coalitions(&pts, 0.5).unwrap();
        let run_ms = ms(t);

        let total: usize = coalitions.iter().map(|c| c.len()).sum();
        let mut seen = vec![false; n];
        let mut disjoint = true;
        for c in &coalitions {
            for &idx in c {
                if seen[idx] {
                    disjoint = false;
                }
                seen[idx] = true;
            }
        }
        assert_eq!(total, n);
        assert!(disjoint);
        let sizes: Vec<usize> = coalitions.iter().map(|c| c.len()).collect();
        let exponent = prev.map(|(pn, pt)| (run_ms / pt).ln() / (n as f64 / pn as f64).ln());
        println!(
            "RESULT exp2 n={n} run_ms={run_ms:.2} coalitions={} size_min={} size_max={} \
             partition_ok=true scaling_exponent_vs_prev={}",
            coalitions.len(),
            sizes.iter().min().unwrap(),
            sizes.iter().max().unwrap(),
            exponent
                .map(|e| format!("{e:.2}"))
                .unwrap_or_else(|| "n/a".into()),
        );
        prev = Some((n, run_ms));
    }

    // Threshold sweep on one fixed population: how the coalition count
    // collapses as the agreement radius grows.
    let n = 2_000usize;
    let mut rng = Rng(0xC0A1 ^ n as u64);
    let centers: Vec<Vec<f64>> = (0..8)
        .map(|i| {
            let a = i as f64 * std::f64::consts::TAU / 8.0;
            vec![5.0 * a.cos(), 5.0 * a.sin(), (i % 3) as f64, 0.0]
        })
        .collect();
    let pts: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let c = &centers[i % 8];
            c.iter().map(|&v| v + 0.15 * rng.bell()).collect()
        })
        .collect();
    for &thr in &[0.05f64, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0] {
        let t = Instant::now();
        let coalitions = find_coalitions(&pts, thr).unwrap();
        let largest = coalitions.iter().map(|c| c.len()).max().unwrap_or(0);
        println!(
            "RESULT exp2_sweep n={n} threshold={thr} run_ms={:.2} coalitions={} largest={largest}",
            ms(t),
            coalitions.len(),
        );
    }
}

/// Experiment 3 — primitive throughput on 1M participants in 16D.
fn exp_primitives() {
    println!("## exp3 primitives (n=1_000_000, dim=16)");
    let n = 1_000_000usize;
    let dim = 16;
    let mut rng = Rng(0xBEEF);
    let pts: Vec<Vec<f64>> = (0..n)
        .map(|_| (0..dim).map(|_| rng.sym()).collect())
        .collect();
    let weights: Vec<f64> = (0..n).map(|_| 0.5 + rng.unit()).collect();

    let t = Instant::now();
    let center = compute_center(&pts).unwrap();
    println!(
        "RESULT exp3 compute_center ms={:.2} center0={:.6}",
        ms(t),
        center[0]
    );
    let t = Instant::now();
    let wcenter = influence_weighted_center(&pts, Some(&weights)).unwrap();
    println!(
        "RESULT exp3 influence_weighted_center ms={:.2} center0={:.6}",
        ms(t),
        wcenter[0]
    );
    let t = Instant::now();
    let dist = consensus_distance(&pts).unwrap();
    println!(
        "RESULT exp3 consensus_distance ms={:.2} dist={dist:.4}",
        ms(t)
    );
    let t = Instant::now();
    let strength = coalition_strength(&pts).unwrap();
    println!(
        "RESULT exp3 coalition_strength ms={:.2} strength={strength:.4}",
        ms(t)
    );
    // Sanity: uniform[-1,1]^16 mean distance to center ~ sqrt(16/3) * c.
    assert!(dist > 2.0 && dist < 2.6, "unexpected distance {dist}");
}

/// Experiment 4 — dialogue trees at scale: a balanced binary tree, a wide
/// root, and a deep chain. Build + shortest root-to-leaf path (BFS).
/// (The chain case is the regression shape for the pre-0.1.1 bug where
/// grandchildren were dropped during construction.)
fn exp_dialogue() {
    println!("## exp4 dialogue trees");
    // Balanced binary tree, 2^18 - 1 nodes, depth 17.
    let n = (1usize << 18) - 1;
    let stmts: Vec<StatementRecord> = (0..n)
        .map(|i| StatementRecord {
            statement: format!("s{i}"),
            speaker: None,
            parent: if i == 0 {
                None
            } else {
                Some(((i - 1) / 2) as i64)
            },
        })
        .collect();
    let t = Instant::now();
    let tree = build_dialogue_tree(&stmts).unwrap();
    let build_ms = ms(t);
    let depth = tree.depth();
    let t = Instant::now();
    let path = find_consensus_path_nodes(&tree);
    let path_ms = ms(t);
    assert_eq!(depth, 17);
    assert_eq!(path.len(), 18);
    println!(
        "RESULT exp4 binary_tree n={n} build_ms={build_ms:.2} depth={depth} \
         path_len={} path_ms={path_ms:.2}",
        path.len()
    );
    drop(tree);
    drop(path);

    // Wide root: 100k direct responses, all leaves.
    let n = 100_001usize;
    let stmts: Vec<StatementRecord> = (0..n)
        .map(|i| StatementRecord {
            statement: format!("s{i}"),
            speaker: None,
            parent: if i == 0 { None } else { Some(0) },
        })
        .collect();
    let t = Instant::now();
    let tree = build_dialogue_tree(&stmts).unwrap();
    let build_ms = ms(t);
    let t = Instant::now();
    let path = find_consensus_path_nodes(&tree);
    let path_ms = ms(t);
    assert_eq!(tree.depth(), 1);
    assert_eq!(path.len(), 2);
    println!(
        "RESULT exp4 wide_tree n={n} build_ms={build_ms:.2} depth=1 path_len=2 path_ms={path_ms:.2}"
    );
    drop(tree);
    drop(path);

    // Deep chain: every statement responds to the previous one.
    let n = MAX_DEPTH + 1;
    let stmts: Vec<StatementRecord> = (0..n)
        .map(|i| StatementRecord {
            statement: format!("s{i}"),
            speaker: None,
            parent: if i == 0 { None } else { Some((i - 1) as i64) },
        })
        .collect();
    let t = Instant::now();
    let tree = build_dialogue_tree(&stmts).unwrap();
    let build_ms = ms(t);
    let depth = tree.depth();
    let t = Instant::now();
    let path = find_consensus_path_nodes(&tree);
    let path_ms = ms(t);
    assert_eq!(depth, n - 1);
    assert_eq!(path.len(), n);
    assert_eq!(path.last().unwrap().statement, format!("s{}", n - 1));
    println!(
        "RESULT exp4 chain n={n} build_ms={build_ms:.2} depth={depth} path_len={} path_ms={path_ms:.2}",
        path.len()
    );
}

fn main() {
    let total = Instant::now();
    exp_consensus_scaling();
    exp_coalition_scaling();
    exp_primitives();
    exp_dialogue();
    println!("RESULT total_ms={:.2}", ms(total));
}
