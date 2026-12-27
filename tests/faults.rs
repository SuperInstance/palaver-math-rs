use palaver_math::*;

fn rec(parent: Option<i64>, s: &str) -> StatementRecord {
    StatementRecord {
        statement: s.into(),
        speaker: None,
        parent,
    }
}

fn count(n: &DialogueNode) -> usize {
    1 + n.responses.iter().map(count).sum::<usize>()
}

#[test]
fn replies_to_replies_are_kept_in_order() {
    let mut x = 9u64;
    for _ in 0..300 {
        let mut records = vec![rec(None, "0")];
        for i in 1..1 + x % 30 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            records.push(rec(Some((x % i) as i64), &i.to_string()));
        }
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
        let tree = build_dialogue_tree(&records).unwrap();
        assert_eq!(count(&tree), records.len());
        let ids: Vec<usize> = tree
            .responses
            .iter()
            .map(|r| r.statement.parse().unwrap())
            .collect();
        assert!(ids.windows(2).all(|w| w[0] < w[1]));
    }
}

#[test]
fn a_very_long_chain_is_refused_not_a_crash() {
    let records: Vec<_> = (0..200_000i64)
        .map(|i| rec((i > 0).then(|| i - 1), "s"))
        .collect();
    assert!(build_dialogue_tree(&records).is_err());
}

#[test]
fn reported_position_uses_influence() {
    let mut s = PalaverSession::with_params(10.0, 100);
    s.add_participant(&[0.0], None, 3.0).unwrap();
    s.add_participant(&[4.0], None, 1.0).unwrap();
    let r = s.compute_consensus();
    assert_eq!(r.position, vec![1.0]);
    assert!(r.converged);
    assert_eq!(predict_consensus(&s, 100), vec![1.0]);
}

#[test]
fn not_converged_is_said() {
    let mut s = PalaverSession::with_params(0.0, 3);
    s.add_participant(&[0.0], None, 3.0).unwrap();
    s.add_participant(&[4.0], None, 1.0).unwrap();
    assert!(!s.compute_consensus().converged);
}

#[test]
fn mismatched_and_impossible_input_is_an_error() {
    let mut s = PalaverSession::new();
    s.add_participant(&[0.0, 1.0], None, 1.0).unwrap();
    assert!(s.add_participant(&[0.0], None, 1.0).is_err());
    assert!(s.add_participant(&[0.0, f64::NAN], None, 1.0).is_err());
    assert!(s.add_participant(&[0.0, 1.0], None, -1.0).is_err());
    assert!(s.add_proposal(&[1.0], None).is_err());
    assert!(compute_center(&[[f64::NAN]]).is_err());
    assert!(influence_weighted_center(&[[0.0], [1.0]], Some(&[-1.0, 1.0])).is_err());
    assert!(find_coalitions(&[vec![0.0], vec![0.0, 9.0]], 1.0).is_err());
    assert!(coalition_strength(&[vec![0.0, 9.0], vec![0.0]]).is_err());
    assert_eq!(convergence_rate(&[vec![vec![0.0]]]), None);
    assert_eq!(is_converging(&[]), None);
    assert_eq!(
        merge_adjacent(&[vec![i64::MIN], vec![i64::MAX]], 1.0).len(),
        2
    );
}

#[test]
fn a_large_session_still_converges_when_its_history_is_full() {
    // A million coordinates a round: only five rounds of history are kept.
    let mut session = palaver_math::PalaverSession::with_params(0.01, 200);
    let mut position = vec![0.0; 500_000];
    session.add_participant(&position, None, 1.0).unwrap();
    position[0] = 8.0;
    session.add_participant(&position, None, 1.0).unwrap();
    let result = session.compute_consensus();
    assert!(result.converged, "stopped after {} rounds", result.rounds);
    assert!(session.history().len() <= 5);
}
