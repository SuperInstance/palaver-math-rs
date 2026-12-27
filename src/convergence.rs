//! Convergence analysis — rate measurement and prediction.
//!
//! Functions here operate on *history* — a sequence of snapshots where each
//! snapshot is a list of participant positions.

use crate::consensus::consensus_distance;

/// Return the average per-step change in consensus distance.
///
/// A negative value means the group is converging; positive means diverging.
/// `None` when there are fewer than two snapshots or one of them is empty,
/// ragged or not finite.
pub fn convergence_rate(history: &[Vec<Vec<f64>>]) -> Option<f64> {
    let distances = history
        .iter()
        .map(|snap| consensus_distance(snap.as_slice()).ok())
        .collect::<Option<Vec<f64>>>()?;
    let steps = distances.len().checked_sub(1).filter(|n| *n > 0)?;
    Some((distances[steps] - distances[0]) / steps as f64)
}

/// Predict where a [`PalaverSession`](crate::PalaverSession) will converge:
/// the position [`compute_consensus`](crate::PalaverSession::compute_consensus)
/// would report after up to `max_rounds`, computed on a copy.
pub fn predict_consensus(session: &crate::PalaverSession, max_rounds: usize) -> Vec<f64> {
    let mut copy = session.clone();
    copy.max_rounds = max_rounds;
    copy.compute_consensus().position
}

/// Whether the consensus distance in the last snapshot is no larger than in the
/// first. `None` under the same conditions as [`convergence_rate`].
pub fn is_converging(history: &[Vec<Vec<f64>>]) -> Option<bool> {
    convergence_rate(history).map(|r| r <= 0.0)
}
