//! Coalition detection — find clusters of agreement among participants.
//!
//! A *coalition* is a group of participants whose positions are within a
//! given distance *threshold* of every other member (i.e. the group diameter
//! is below the threshold).

/// Euclidean distance between two equal-length coordinate slices.
fn euclidean(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

/// Return coalitions — groups where every pair is within `threshold`.
///
/// Uses a greedy single-linkage approach: for each unassigned participant,
/// start a new coalition and greedily absorb others that are within
/// `threshold` of **all** current members.
pub fn find_coalitions<P>(participants: &[P], threshold: f64) -> Vec<Vec<usize>>
where
    P: AsRef<[f64]>,
{
    if participants.is_empty() {
        return Vec::new();
    }

    let n = participants.len();
    let pts: Vec<Vec<f64>> = participants.iter().map(|p| p.as_ref().to_vec()).collect();
    let mut assigned = vec![false; n];
    let mut coalitions: Vec<Vec<usize>> = Vec::new();

    // Pre-compute distance matrix.
    let mut dist = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            dist[i][j] = euclidean(&pts[i], &pts[j]);
        }
    }

    for seed in 0..n {
        if assigned[seed] {
            continue;
        }
        let mut coalition = vec![seed];
        assigned[seed] = true;
        for candidate in 0..n {
            if assigned[candidate] {
                continue;
            }
            let within = coalition
                .iter()
                .all(|&member| dist[candidate][member] <= threshold);
            if within {
                coalition.push(candidate);
                assigned[candidate] = true;
            }
        }
        coalitions.push(coalition);
    }

    coalitions
}

/// Return a scalar in `[0, 1]` indicating overall group cohesion.
///
/// `1.0` means all participants share the same position; lower values
/// indicate more spread.
pub fn coalition_strength<P>(participants: &[P]) -> f64
where
    P: AsRef<[f64]>,
{
    if participants.len() < 2 {
        return 1.0;
    }

    let pts: Vec<Vec<f64>> = participants.iter().map(|p| p.as_ref().to_vec()).collect();
    let n = pts.len();
    let dim = pts[0].len();
    if dim == 0 {
        return 1.0;
    }

    let mut center = vec![0.0_f64; dim];
    for p in &pts {
        for d in 0..dim {
            center[d] += p[d];
        }
    }
    for v in &mut center {
        *v /= n as f64;
    }

    let avg_dist: f64 = pts.iter().map(|p| euclidean(p, &center)).sum::<f64>() / n as f64;
    if avg_dist == 0.0 {
        return 1.0;
    }
    1.0 / (1.0 + avg_dist)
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
                    .any(|a| merged[j].iter().any(|b| (a - b).abs() as f64 <= threshold));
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
