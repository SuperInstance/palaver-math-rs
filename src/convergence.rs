//! Convergence analysis — rate measurement and prediction.
//!
//! Functions here operate on *history* — a sequence of snapshots where each
//! snapshot is a list of participant positions.

use crate::consensus::{compute_center, consensus_distance, PalaverError};

/// Return the average per-step change in consensus distance.
///
/// A negative value means the group is converging; positive means diverging.
/// Zero means no movement.
pub fn convergence_rate(history: &[Vec<Vec<f64>>]) -> f64 {
    if history.len() < 2 {
        return 0.0;
    }

    let distances: Vec<f64> = history
        .iter()
        .map(|snap| consensus_distance(snap.as_slice()))
        .collect::<Result<Vec<f64>, _>>()
        .unwrap_or_else(|_| vec![0.0; history.len()]);
    let n = distances.len().saturating_sub(1);
    if n == 0 {
        return 0.0;
    }
    let sum: f64 = distances.windows(2).map(|w| w[1] - w[0]).sum();
    sum / n as f64
}

/// Predict where a [`PalaverSession`](crate::PalaverSession) will converge.
///
/// Returns the predicted consensus position by running the session's
/// convergence loop (up to `max_rounds`) on a snapshot of the participant
/// data.
pub fn predict_consensus(
    session: &crate::PalaverSession,
    max_rounds: usize,
) -> Vec<f64> {
    // Work on a snapshot to avoid mutating the real session.
    let mut participants = session.participants_snapshot();
    if participants.is_empty() {
        return Vec::new();
    }
    let threshold = session.threshold();

    for _ in 0..max_rounds {
        // Weighted center.
        let positions: Vec<Vec<f64>> =
            participants.iter().map(|p| p.position.clone()).collect();
        let dim = positions[0].len();
        let total_inf: f64 = participants.iter().map(|p| p.influence).sum();
        if total_inf <= 0.0 {
            break;
        }
        let mut center = vec![0.0_f64; dim];
        for i in 0..participants.len() {
            for d in 0..dim {
                center[d] += participants[i].influence * positions[i][d];
            }
        }
        for v in &mut center {
            *v /= total_inf;
        }

        // Average distance.
        let n = participants.len() as f64;
        let avg_dist = positions
            .iter()
            .map(|p| {
                let mut s = 0.0;
                for d in 0..dim {
                    let diff = p[d] - center[d];
                    s += diff * diff;
                }
                s.sqrt()
            })
            .sum::<f64>()
            / n;

        if avg_dist <= threshold {
            break;
        }

        // Nudge.
        for p in &mut participants {
            let openness = 1.0 / (1.0 + p.influence);
            let mut new_pos = vec![0.0_f64; dim];
            for d in 0..dim {
                new_pos[d] = p.position[d] + openness * (center[d] - p.position[d]);
            }
            p.position = new_pos;
        }
    }

    let final_positions: Vec<Vec<f64>> =
        participants.iter().map(|p| p.position.clone()).collect();
    compute_center(&final_positions).unwrap_or_default()
}

/// Return `true` if the group is trending toward consensus.
///
/// The check is simple: the consensus distance in the last snapshot must be
/// less than or equal to that in the first snapshot.
pub fn is_converging(history: &[Vec<Vec<f64>>]) -> bool {
    if history.len() < 2 {
        return true;
    }
    let first = match consensus_distance(&history[0]) {
        Ok(v) => v,
        Err(_) => return true,
    };
    let last = match consensus_distance(history.last().expect(">=2 history")) {
        Ok(v) => v,
        Err(_) => return true,
    };
    last <= first
}

/// Silence the unused-import warning for `PalaverError` (re-exported via API).
#[allow(dead_code)]
fn _link_palaver_error(_: PalaverError) {}
