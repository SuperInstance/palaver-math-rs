//! Coalition detection — find clusters of agreement among participants.
//!
//! A *coalition* is a group of participants whose positions are within a
//! given distance *threshold* of every other member (i.e. the group diameter
//! is below the threshold).

use crate::PalaverError;

/// Rejects ragged or non-finite input.
fn check<P: AsRef<[f64]>>(participants: &[P]) -> Result<(), PalaverError> {
    let dim = participants.first().map_or(0, |p| p.as_ref().len());
    if participants
        .iter()
        .any(|p| p.as_ref().len() != dim || p.as_ref().iter().any(|x| !x.is_finite()))
    {
        return Err(PalaverError::Validation(
            "Participants must be finite and of one dimension".into(),
        ));
    }
    Ok(())
}

/// Euclidean distance between two equal-length coordinate slices.
fn euclidean(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .fold(0.0_f64, |acc, (x, y)| acc.hypot(x - y))
}

/// Return coalitions — groups where every pair is within `threshold`.
///
/// Fails on ragged or non-finite positions or a NaN threshold.
///
/// Uses a greedy complete-linkage approach: for each unassigned participant,
/// start a new coalition and greedily absorb others that are within
/// `threshold` of **all** current members.
pub fn find_coalitions<P>(
    participants: &[P],
    threshold: f64,
) -> Result<Vec<Vec<usize>>, PalaverError>
where
    P: AsRef<[f64]>,
{
    check(participants)?;
    if threshold.is_nan() {
        return Err(PalaverError::Validation("Threshold is NaN".into()));
    }
    let n = participants.len();
    let mut assigned = vec![false; n];
    let mut coalitions: Vec<Vec<usize>> = Vec::new();
    for seed in 0..n {
        if assigned[seed] {
            continue;
        }
        let mut coalition = vec![seed];
        assigned[seed] = true;
        for candidate in seed + 1..n {
            let near = |&member: &usize| {
                euclidean(
                    participants[candidate].as_ref(),
                    participants[member].as_ref(),
                ) <= threshold
            };
            if !assigned[candidate] && coalition.iter().all(near) {
                coalition.push(candidate);
                assigned[candidate] = true;
            }
        }
        coalitions.push(coalition);
    }
    Ok(coalitions)
}

/// Return a scalar in `[0, 1]` indicating overall group cohesion.
///
/// `1.0` means all participants share the same position; lower values
/// indicate more spread.
pub fn coalition_strength<P>(participants: &[P]) -> Result<f64, PalaverError>
where
    P: AsRef<[f64]>,
{
    check(participants)?;
    if participants.is_empty() {
        return Err(PalaverError::Validation(
            "At least one participant is required".into(),
        ));
    }
    let n = participants.len() as f64;
    let mut center = vec![0.0_f64; participants[0].as_ref().len()];
    for p in participants {
        for (c, x) in center.iter_mut().zip(p.as_ref()) {
            *c += x / n;
        }
    }
    let avg_dist: f64 = participants
        .iter()
        .map(|p| euclidean(p.as_ref(), &center))
        .sum::<f64>()
        / n;
    Ok(1.0 / (1.0 + avg_dist))
}

/// Merge coalitions whose members are within `threshold` index distance of
/// each other.
///
/// Mirrors the Python source's behavior, which interprets `threshold` as a
/// maximum index gap between any two members of the merged groups.  This is
/// a structural merge — the caller controls semantics via the threshold
/// they pass.
pub fn merge_adjacent(coalitions: &[Vec<i64>], threshold: f64) -> Vec<Vec<i64>> {
    if coalitions.is_empty() {
        return Vec::new();
    }

    let mut merged: Vec<std::collections::BTreeSet<i64>> = coalitions
        .iter()
        .map(|c| c.iter().copied().collect())
        .collect();

    let mut changed = true;
    while changed {
        changed = false;
        let mut new_merged: Vec<std::collections::BTreeSet<i64>> = Vec::new();
        let mut used = vec![false; merged.len()];
        for i in 0..merged.len() {
            if used[i] {
                continue;
            }
            let mut group = merged[i].clone();
            for j in (i + 1)..merged.len() {
                if used[j] {
                    continue;
                }
                let close = group
                    .iter()
                    .any(|a| merged[j].iter().any(|b| a.abs_diff(*b) as f64 <= threshold));
                if close {
                    group.extend(merged[j].iter().copied());
                    used[j] = true;
                    changed = true;
                }
            }
            new_merged.push(group);
            used[i] = true;
        }
        merged = new_merged;
    }

    merged
        .into_iter()
        .map(|s| s.into_iter().collect())
        .collect()
}
