//! Palaver session — iterative convergence toward consensus.
//!
//! A [`PalaverSession`] models a deliberative process in which participants
//! propose positions, vote on them, and iteratively converge toward a shared
//! consensus point.

use crate::PalaverError;

/// A single participant in a [`PalaverSession`].
#[derive(Debug, Clone, PartialEq)]
pub struct Participant {
    /// Optional human-readable label.
    pub name: String,
    /// Current coordinate position.
    pub position: Vec<f64>,
    /// Relative influence weight.
    pub influence: f64,
}

/// A proposed position within a [`PalaverSession`].
#[derive(Debug, Clone, PartialEq)]
pub struct Proposal {
    /// The proposed coordinate position.
    pub position: Vec<f64>,
    /// Optional index of the participant who proposed it.
    pub proposer: Option<i64>,
}

/// Result of a [`PalaverSession::compute_consensus`] run.
#[derive(Debug, Clone, PartialEq)]
pub struct ConsensusResult {
    /// The final consensus coordinate.
    pub position: Vec<f64>,
    /// `1` minus the final consensus distance, clamped to `[0, 1]`. It depends on
    /// the scale of the coordinates and is not a probability.
    pub confidence: f64,
    /// Number of iterations performed by this call.
    pub rounds: usize,
    /// Whether the average distance to the centre reached the threshold.
    pub converged: bool,
}

/// Most coordinates one call to `compute_consensus` will add to the history.
const MAX_HISTORY_VALUES: usize = 5_000_000;

/// Iterative consensus session with configurable convergence threshold.
#[derive(Debug, Clone)]
pub struct PalaverSession {
    /// Maximum average distance from center to consider consensus reached.
    pub threshold: f64,
    /// Safety cap on iteration count.
    pub max_rounds: usize,

    participants: Vec<Participant>,
    proposals: Vec<Proposal>,
    votes: Vec<Vec<usize>>,
    round: usize,
    history: Vec<Vec<Vec<f64>>>,
}

impl Default for PalaverSession {
    fn default() -> Self {
        Self::new()
    }
}

impl PalaverSession {
    /// Construct a session with default parameters
    /// (`threshold = 0.01`, `max_rounds = 100`).
    pub fn new() -> Self {
        Self {
            threshold: 0.01,
            max_rounds: 100,
            participants: Vec::new(),
            proposals: Vec::new(),
            votes: Vec::new(),
            round: 0,
            history: Vec::new(),
        }
    }

    /// Construct a session with explicit parameters.
    pub fn with_params(threshold: f64, max_rounds: usize) -> Self {
        Self {
            threshold,
            max_rounds,
            participants: Vec::new(),
            proposals: Vec::new(),
            votes: Vec::new(),
            round: 0,
            history: Vec::new(),
        }
    }

    /// Register a participant and return their index.
    ///
    /// # Errors
    ///
    /// [`PalaverError::Validation`] if `position` is empty, not finite, or of a
    /// different dimension from the others, or if `influence` is negative or
    /// not finite.
    pub fn add_participant(
        &mut self,
        position: &[f64],
        name: Option<&str>,
        influence: f64,
    ) -> Result<usize, PalaverError> {
        self.check(position)?;
        if !influence.is_finite() || influence < 0.0 {
            return Err(PalaverError::Validation(
                "Influence must be finite and not negative".into(),
            ));
        }
        let idx = self.participants.len();
        let name = name
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("participant_{}", idx));
        self.participants.push(Participant {
            name,
            position: position.to_vec(),
            influence,
        });
        // keep votes vec aligned with participants
        self.votes.push(Vec::new());
        Ok(idx)
    }

    /// Positions and proposals share one dimension and are finite.
    fn check(&self, position: &[f64]) -> Result<(), PalaverError> {
        let dim = self
            .participants
            .first()
            .map(|p| p.position.len())
            .or_else(|| self.proposals.first().map(|p| p.position.len()));
        if position.is_empty()
            || position.iter().any(|x| !x.is_finite())
            || dim.is_some_and(|d| d != position.len())
        {
            return Err(PalaverError::Validation(
                "Position must be non-empty, finite and of the session's dimension".into(),
            ));
        }
        Ok(())
    }

    /// Add a proposal position and return its index.
    ///
    /// # Errors
    ///
    /// Same conditions on `position` as [`add_participant`](Self::add_participant).
    pub fn add_proposal(
        &mut self,
        position: &[f64],
        proposer: Option<i64>,
    ) -> Result<usize, PalaverError> {
        self.check(position)?;
        let idx = self.proposals.len();
        self.proposals.push(Proposal {
            position: position.to_vec(),
            proposer,
        });
        Ok(idx)
    }

    /// Record that `participant_idx` accepts `proposal_idx`.
    ///
    /// On acceptance the participant's position shifts toward the proposal
    /// by a factor proportional to their openness (`1 / (1 + influence)`).
    pub fn vote(
        &mut self,
        participant_idx: usize,
        proposal_idx: usize,
    ) -> Result<(), PalaverError> {
        if participant_idx >= self.participants.len() {
            return Err(PalaverError::Index(format!(
                "Participant {} out of range",
                participant_idx
            )));
        }
        if proposal_idx >= self.proposals.len() {
            return Err(PalaverError::Index(format!(
                "Proposal {} out of range",
                proposal_idx
            )));
        }

        self.votes[participant_idx].push(proposal_idx);

        let prop_pos = self.proposals[proposal_idx].position.clone();
        let influence = self.participants[participant_idx].influence;
        let openness = 1.0 / (1.0 + influence);
        let dim = prop_pos.len();
        let new_pos: Vec<f64> = (0..dim)
            .map(|d| {
                self.participants[participant_idx].position[d]
                    + openness * (prop_pos[d] - self.participants[participant_idx].position[d])
            })
            .collect();
        self.participants[participant_idx].position = new_pos;
        Ok(())
    }

    /// Run the iterative convergence loop and return the result. `position` is
    /// the influence-weighted centre the rounds pull toward.
    ///
    /// Stops after `max_rounds` or when nothing moves any more; `converged` says
    /// whether the threshold was reached. Only the first rounds of a call are
    /// added to the history, up to five million coordinates.
    pub fn compute_consensus(&mut self) -> ConsensusResult {
        let mut result = ConsensusResult {
            position: Vec::new(),
            confidence: 0.0,
            rounds: 0,
            converged: false,
        };
        let Some(first) = self.participants.first() else {
            return result;
        };
        let dim = first.position.len();
        let per_round = dim.saturating_mul(self.participants.len()).max(1);
        let recorded = MAX_HISTORY_VALUES / per_round;
        let total: f64 = self.participants.iter().map(|p| p.influence).sum();

        while result.rounds < self.max_rounds {
            result.rounds += 1;
            self.round = result.rounds;
            let positions = self.positions();
            let dist = avg_distance(&positions);
            if result.rounds <= recorded {
                self.history.push(positions);
            }
            if dist <= self.threshold || total <= 0.0 {
                break;
            }
            let center = self.weighted_center();
            let mut moved = false;
            for p in &mut self.participants {
                let openness = 1.0 / (1.0 + p.influence);
                for (x, c) in p.position.iter_mut().zip(&center) {
                    let next = *x + openness * (c - *x);
                    moved |= next != *x;
                    *x = next;
                }
            }
            if !moved {
                break;
            }
        }

        let dist = avg_distance(&self.positions());
        result.converged = dist <= self.threshold;
        result.confidence = if dist.is_finite() {
            (1.0 - dist).clamp(0.0, 1.0)
        } else {
            0.0
        };
        result.position = self.weighted_center();
        result
    }

    fn positions(&self) -> Vec<Vec<f64>> {
        self.participants
            .iter()
            .map(|p| p.position.clone())
            .collect()
    }

    /// Influence-weighted centre; the plain mean when every influence is zero.
    fn weighted_center(&self) -> Vec<f64> {
        let total: f64 = self.participants.iter().map(|p| p.influence).sum();
        let dim = self.participants.first().map_or(0, |p| p.position.len());
        let mut center = vec![0.0_f64; dim];
        for p in &self.participants {
            let share = if total > 0.0 {
                p.influence / total
            } else {
                1.0 / self.participants.len() as f64
            };
            for (c, x) in center.iter_mut().zip(&p.position) {
                *c += share * x;
            }
        }
        center
    }

    /// Snapshot of current participant data.
    pub fn participants_snapshot(&self) -> Vec<Participant> {
        self.participants.clone()
    }

    /// Position history: `history[round][participant][dim]`.
    pub fn history(&self) -> &[Vec<Vec<f64>>] {
        &self.history
    }

    /// Rounds completed so far.
    pub fn round(&self) -> usize {
        self.round
    }

    /// Returns the configured convergence threshold.
    pub fn threshold(&self) -> f64 {
        self.threshold
    }
}

/// Average distance to the plain mean.
fn avg_distance(positions: &[Vec<f64>]) -> f64 {
    let n = positions.len() as f64;
    let dim = positions.first().map_or(0, Vec::len);
    let mut center = vec![0.0_f64; dim];
    for p in positions {
        for (c, x) in center.iter_mut().zip(p) {
            *c += x / n;
        }
    }
    let total: f64 = positions
        .iter()
        .map(|p| {
            p.iter()
                .zip(&center)
                .fold(0.0_f64, |acc, (x, c)| acc.hypot(x - c))
        })
        .sum();
    total / n
}
