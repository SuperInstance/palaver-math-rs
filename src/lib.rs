//! Palaver Math — Consensus mathematics from West African dialogue traditions.
//!
//! `palaver-math` models group decision-making as iterative consensus
//! convergence, inspired by the West African *palaver* (community dialogue
//! under a baobab tree).  It exposes:
//!
//! - [`compute_center`], [`consensus_distance`], [`influence_weighted_center`]
//!   — pure-math consensus primitives.
//! - [`PalaverSession`] — an iterative session that converges toward consensus.
//! - [`find_coalitions`], [`coalition_strength`], [`merge_adjacent`] —
//!   coalition detection / merging.
//! - [`convergence_rate`], [`predict_consensus`], [`is_converging`] —
//!   convergence analysis over session history.
//! - [`DialogueNode`], [`build_dialogue_tree`], [`find_consensus_path`] —
//!   dialogue tree modelling with BFS short-path search.
//!
//! This is a 1:1 Rust port of the `palaver-math` package on PyPI,
//! semantically equivalent and free of unsafe code.

pub mod coalition;
pub mod consensus;
pub mod convergence;
pub mod dialogue;
pub mod session;

pub use coalition::{coalition_strength, find_coalitions, merge_adjacent};
pub use consensus::{
    compute_center, consensus_distance, influence_weighted_center, PalaverError,
};
pub use convergence::{convergence_rate, is_converging, predict_consensus};
pub use dialogue::{
    build_dialogue_tree, find_consensus_path, find_consensus_path_nodes, DialogueNode,
    StatementRecord,
};
pub use session::{ConsensusResult, PalaverSession, Participant, Proposal};

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: &[f64], b: &[f64], eps: f64) -> bool {
        a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() <= eps)
    }

    #[test]
    fn compute_center_simple() {
        let c = compute_center(&[&[0.0_f64, 0.0][..], &[2.0, 2.0][..]]).unwrap();
        assert!(approx_eq(&c, &[1.0, 1.0], 1e-12));
    }

    #[test]
    fn compute_center_requires_uniform_dimensionality() {
        let err = compute_center(&[&[1.0_f64, 2.0][..], &[3.0][..]]);
        assert!(err.is_err());
    }

    #[test]
    fn consensus_distance_zero_for_identical_participants() {
        let d = consensus_distance(&[&[1.0_f64, 1.0][..], &[1.0, 1.0][..], &[1.0, 1.0][..]]).unwrap();
        assert_eq!(d, 0.0);
    }

    #[test]
    fn consensus_distance_known_value() {
        let d = consensus_distance(&[&[0.0_f64, 0.0][..], &[2.0, 2.0][..]]).unwrap();
        let expected = 2.0_f64.sqrt();
        assert!((d - expected).abs() < 1e-12);
    }

    #[test]
    fn influence_weighted_center_with_uniform_weights_matches_compute_center() {
        let a = compute_center(&[&[0.0_f64, 0.0][..], &[2.0, 2.0][..]]).unwrap();
        let b = influence_weighted_center(
            &[&[0.0_f64, 0.0][..], &[2.0, 2.0][..]],
            Some(&[1.0, 1.0]),
        )
        .unwrap();
        assert!(approx_eq(&a, &b, 1e-12));
    }

    #[test]
    fn influence_weighted_center_known_value() {
        // Weighted average should pull toward the higher-weight participant.
        // weights = [3, 1]; positions [0, 0] and [3, 3] => center = (3 + 9)/4 = (12,12)/4 = (3,3)
        // Actually: 3*0 + 1*3 = 3; total weight 4 → 0.75
        let c = influence_weighted_center(
            &[&[0.0_f64, 0.0][..], &[3.0, 3.0][..]],
            Some(&[3.0, 1.0]),
        )
        .unwrap();
        assert!(approx_eq(&c, &[0.75, 0.75], 1e-12));
    }

    #[test]
    fn influence_weighted_center_rejects_zero_total_weight() {
        let err = influence_weighted_center(
            &[&[0.0_f64, 0.0][..], &[1.0, 1.0][..]],
            Some(&[0.0, 0.0]),
        );
        assert!(err.is_err());
    }

    #[test]
    fn find_coalitions_groups_nearby_participants() {
        let pts: Vec<Vec<f64>> = vec![
            vec![0.0, 0.0],
            vec![0.1, 0.0],
            vec![5.0, 5.0],
            vec![5.1, 5.1],
        ];
        let cs = find_coalitions(&pts, 0.5);
        // Two coalitions: {0,1} and {2,3}.  Greedy seed order produces that.
        assert_eq!(cs.len(), 2);
        assert!(cs.iter().any(|c| c == &vec![0_usize, 1]));
        assert!(cs.iter().any(|c| c == &vec![2_usize, 3]));
    }

    #[test]
    fn coalition_strength_one_for_identical() {
        let s = coalition_strength(&[&[1.0_f64, 1.0][..], &[1.0, 1.0][..]]);
        assert!((s - 1.0).abs() < 1e-12);
    }

    #[test]
    fn coalition_strength_decays_with_distance() {
        let s_close = coalition_strength(&[&[0.0_f64, 0.0][..], &[0.01, 0.0][..]]);
        let s_far = coalition_strength(&[&[0.0_f64, 0.0][..], &[10.0, 0.0][..]]);
        assert!(s_close > s_far);
    }

    #[test]
    fn merge_adjacent_unions_close_coalitions() {
        let cs = vec![vec![1_i64], vec![2_i64], vec![10_i64]];
        let m = merge_adjacent(&cs, 1.0);
        // 1 and 2 should merge; 10 stays alone.
        assert_eq!(m.len(), 2);
        let mut sizes: Vec<usize> = m.iter().map(|c| c.len()).collect();
        sizes.sort();
        assert_eq!(sizes, vec![1, 2]);
    }

    #[test]
    fn dialogue_tree_root_only_is_a_leaf_path() {
        let stmts = vec![StatementRecord {
            statement: "hello".into(),
            speaker: Some("alpha".into()),
            parent: None,
        }];
        let tree = build_dialogue_tree(&stmts).unwrap();
        let path = find_consensus_path_nodes(&tree);
        assert_eq!(path.len(), 1);
        assert_eq!(path[0].statement, "hello");
        assert!(path[0].is_leaf());
    }

    #[test]
    fn dialogue_tree_branches_then_bfs_finds_shortest_path() {
        let stmts = vec![
            StatementRecord {
                statement: "root".into(),
                speaker: None,
                parent: None,
            },
            // child-A is itself a leaf (no children below it).
            StatementRecord {
                statement: "child-A".into(),
                speaker: None,
                parent: Some(0),
            },
            // child-B has one grandchild beneath it, so its root-to-leaf
            // path (root -> child-B -> leaf-B) is depth 2, while
            // root -> child-A is depth 1 (the shorter path).
            StatementRecord {
                statement: "child-B".into(),
                speaker: None,
                parent: Some(0),
            },
            StatementRecord {
                statement: "leaf-B".into(),
                speaker: None,
                parent: Some(2),
            },
        ];
        let tree = build_dialogue_tree(&stmts).unwrap();
        let path = find_consensus_path_nodes(&tree);
        let statements: Vec<&str> = path.iter().map(|n| n.statement.as_str()).collect();
        // BFS pops the shorter root -> child-A path first (length 2)
        // because child-A is itself a leaf.
        assert_eq!(statements, vec!["root", "child-A"]);
    }

    #[test]
    fn build_dialogue_tree_rejects_multiple_roots() {
        let stmts = vec![
            StatementRecord {
                statement: "a".into(),
                speaker: None,
                parent: None,
            },
            StatementRecord {
                statement: "b".into(),
                speaker: None,
                parent: None,
            },
        ];
        let err = build_dialogue_tree(&stmts);
        assert!(err.is_err());
    }

    #[test]
    fn convergence_rate_is_negative_for_converging_history() {
        // Two snapshots: spread shrinks between them.
        let h = vec![
            vec![vec![0.0_f64, 0.0], vec![2.0, 2.0]],
            vec![vec![0.5_f64, 0.5], vec![1.5, 1.5]],
            vec![vec![0.9_f64, 0.9], vec![1.1, 1.1]],
        ];
        let r = convergence_rate(&h);
        assert!(r < 0.0);
    }

    #[test]
    fn is_converging_true_when_final_distance_smaller() {
        let h = vec![
            vec![vec![0.0_f64, 0.0], vec![10.0, 10.0]],
            vec![vec![4.0_f64, 4.0], vec![6.0, 6.0]],
        ];
        assert!(is_converging(&h));
    }

    #[test]
    fn is_converging_false_when_distance_grew() {
        let h = vec![
            vec![vec![4.0_f64, 4.0], vec![6.0, 6.0]],
            vec![vec![0.0_f64, 0.0], vec![10.0, 10.0]],
        ];
        assert!(!is_converging(&h));
    }

    #[test]
    fn palaver_session_converges_participants_toward_center() {
        let mut s = PalaverSession::with_params(0.5, 50);
        s.add_participant(&[0.0_f64, 0.0], Some("a"), 1.0).unwrap();
        s.add_participant(&[2.0_f64, 2.0], Some("b"), 1.0).unwrap();
        s.add_participant(&[4.0_f64, 4.0], Some("c"), 1.0).unwrap();

        let res = s.compute_consensus();
        assert!(res.rounds > 0);
        // Final center should sit roughly between the extremes.
        for v in &res.position {
            assert!(*v >= 0.0 && *v <= 4.0 + 1e-9);
        }
        // Confidence should be high (low distance).
        assert!(res.confidence > 0.5);
        assert!(!s.history().is_empty());
        assert!(s.round() >= res.rounds);
    }

    #[test]
    fn palaver_session_proposals_and_votes_shift_position() {
        let mut s = PalaverSession::with_params(0.001, 200);
        s.add_participant(&[10.0_f64, 10.0], None, 1.0).unwrap();
        s.add_participant(&[10.0_f64, 10.0], None, 1.0).unwrap();
        let original = s.participants_snapshot()[0].position.clone();
        let proposal = s.add_proposal(&[0.0_f64, 0.0], None);
        s.vote(0, proposal).unwrap();
        let moved = s.participants_snapshot()[0].position.clone();
        // Position should shift toward the proposal.
        assert!(moved[0] < original[0]);
        assert!(moved[1] < original[1]);
    }

    #[test]
    fn palaver_session_vote_rejects_bad_indices() {
        let mut s = PalaverSession::new();
        s.add_participant(&[1.0_f64], None, 1.0).unwrap();
        s.add_proposal(&[0.0_f64], None);
        let err = s.vote(5, 0);
        assert!(err.is_err());
        let err = s.vote(0, 99);
        assert!(err.is_err());
    }

    #[test]
    fn predict_consensus_returns_center() {
        let mut s = PalaverSession::with_params(0.001, 200);
        s.add_participant(&[0.0_f64, 0.0], Some("a"), 1.0).unwrap();
        s.add_participant(&[2.0_f64, 2.0], Some("b"), 1.0).unwrap();
        let predicted = predict_consensus(&s, 50);
        assert_eq!(predicted.len(), 2);
        // Should sit near ~[1, 1]
        assert!((predicted[0] - 1.0).abs() < 0.2);
        assert!((predicted[1] - 1.0).abs() < 0.2);
    }
}
