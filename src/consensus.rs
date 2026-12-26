//! Consensus computation — geometric center and weighted aggregation.
//!
//! Participants are expressed as sequences of float coordinates.  A
//! *participant* is any slice of floats whose length equals the number of
//! dimensions.  All participants in a single call must share the same
//! dimensionality.

/// Convert to a uniform `Vec<Vec<f64>>` and validate uniform dimensionality.
///
/// On success returns `(participants, dim)`.
fn validate_participants<P>(participants: &[P]) -> Result<(Vec<Vec<f64>>, usize), PalaverError>
where
    P: AsRef<[f64]>,
{
    if participants.is_empty() {
        return Err(PalaverError::Validation(
            "At least one participant is required".into(),
        ));
    }
    let pts: Vec<Vec<f64>> = participants.iter().map(|p| p.as_ref().to_vec()).collect();
    let dim = pts[0].len();
    if dim == 0 {
        return Err(PalaverError::Validation(
            "Participants must have at least one dimension".into(),
        ));
    }
    if pts.iter().flatten().any(|x| !x.is_finite()) {
        return Err(PalaverError::Validation(
            "Coordinates must be finite numbers".into(),
        ));
    }
    for (i, p) in pts.iter().enumerate() {
        if p.len() != dim {
            return Err(PalaverError::Validation(format!(
                "Participant {} has {} dimensions, expected {}",
                i,
                p.len(),
                dim
            )));
        }
    }
    Ok((pts, dim))
}

/// Return the geometric centroid (unweighted mean) of `participants`.
///
/// # Examples
///
/// ```
/// use palaver_math::compute_center;
/// assert_eq!(compute_center(&[&[0.0, 0.0][..], &[2.0, 2.0][..]]).unwrap(),
///            vec![1.0, 1.0]);
/// ```
pub fn compute_center<P>(participants: &[P]) -> Result<Vec<f64>, PalaverError>
where
    P: AsRef<[f64]>,
{
    let (pts, dim) = validate_participants(participants)?;
    let n = pts.len() as f64;
    let mut out = vec![0.0_f64; dim];
    for p in &pts {
        for d in 0..dim {
            out[d] += p[d];
        }
    }
    for v in &mut out {
        *v /= n;
    }
    finite(out)
}

/// Return the average Euclidean distance from each participant to the center.
///
/// Lower values indicate stronger consensus.
///
/// # Examples
///
/// ```
/// use palaver_math::consensus_distance;
/// let d = consensus_distance(&[&[0.0, 0.0][..], &[2.0, 2.0][..]]).unwrap();
/// assert!((d - std::f64::consts::SQRT_2).abs() < 1e-12);
/// ```
pub fn consensus_distance<P>(participants: &[P]) -> Result<f64, PalaverError>
where
    P: AsRef<[f64]>,
{
    let (pts, _) = validate_participants(participants)?;
    let center = compute_center(&pts)?;
    let dim = center.len();
    let n = pts.len();
    let total: f64 = pts
        .iter()
        .map(|p| -> f64 {
            let mut s = 0.0;
            for d in 0..dim {
                let diff = p[d] - center[d];
                s += diff * diff;
            }
            s.sqrt()
        })
        .sum();
    Ok(finite(vec![total / n as f64])?[0])
}

/// Return a weighted centroid where each participant may carry influence.
///
/// If `weights` is `None`, every participant receives equal weight
/// (equivalent to [`compute_center`]).
pub fn influence_weighted_center<P>(
    participants: &[P],
    weights: Option<&[f64]>,
) -> Result<Vec<f64>, PalaverError>
where
    P: AsRef<[f64]>,
{
    let (pts, dim) = validate_participants(participants)?;
    let n = pts.len();
    let ws: Vec<f64> = match weights {
        Some(w) => {
            if w.len() != n {
                return Err(PalaverError::Validation(format!(
                    "weights must match the number of participants (got {}, expected {})",
                    w.len(),
                    n
                )));
            }
            w.to_vec()
        }
        None => vec![1.0; n],
    };
    if ws.iter().any(|&x| !x.is_finite() || x < 0.0) || ws.iter().all(|&x| x == 0.0) {
        return Err(PalaverError::Validation(
            "Weights must be finite, not negative, and not all zero".into(),
        ));
    }
    let total_w: f64 = ws.iter().sum();
    let mut out = vec![0.0_f64; dim];
    for i in 0..n {
        for d in 0..dim {
            out[d] += ws[i] * pts[i][d];
        }
    }
    for v in &mut out {
        *v /= total_w;
    }
    finite(out)
}

fn finite(out: Vec<f64>) -> Result<Vec<f64>, PalaverError> {
    if out.iter().all(|x| x.is_finite()) {
        Ok(out)
    } else {
        Err(PalaverError::Validation(
            "Values are too large to average".into(),
        ))
    }
}

/// Crate-local error type returned by fallible math APIs.
#[derive(Debug, Clone, PartialEq)]
pub enum PalaverError {
    /// Bad inputs (empty, wrong dimensions, bad weights, etc.).
    Validation(String),
    /// Index out of range.
    Index(String),
}

impl std::fmt::Display for PalaverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PalaverError::Validation(s) => write!(f, "validation error: {}", s),
            PalaverError::Index(s) => write!(f, "index error: {}", s),
        }
    }
}

impl std::error::Error for PalaverError {}
