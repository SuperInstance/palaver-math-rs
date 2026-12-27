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
    /// `1` minus the final consensus distance, clamped to `[0, 1]`.
    pub confidence: f64,
    /// Number of iterations performed.
    pub rounds: usize,
}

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
    /// [`PalaverError::Validation`] if `position` is empty.
    pub fn add_participant(
        &mut self,
        position: &[f64],
        name: Option<&str>,
        influence: f64,
    ) -> Result<usize, PalaverError> {
        if position.is_empty() {
            return Err(PalaverError::Validation(
                "Participant position must be non-empty".into(),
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

    /// Add a proposal position and return its index.
    pub fn add_proposal(&mut self, position: &[f64], proposer: Option<i64>) -> usize {
        let idx = self.proposals.len();
        self.proposals.push(Proposal {
            position: position.to_vec(),
            proposer,
        });
        idx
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

    /// Run the iterative convergence loop and return the result.
    pub fn compute_consensus(&mut self) -> ConsensusResult {
        if self.participants.is_empty() {
            return ConsensusResult {
                position: Vec::new(),
                confidence: 0.0,
                rounds: 0,
            };
        }

        for round_idx in 0..self.max_rounds {
            self.round = round_idx + 1;
            let positions: Vec<Vec<f64>> = self
                .participants
                .iter()
                .map(|p| p.position.clone())
                .collect();
            self.history.push(positions.clone());

            let dist = self.avg_distance(&positions);
            if dist <= self.threshold {
                break;
            }

            let dim = positions[0].len();
            let total_inf: f64 = self.participants.iter().map(|p| p.influence).sum();
            if total_inf <= 0.0 {
                break;
            }
            let mut center = vec![0.0_f64; dim];
            for i in 0..self.participants.len() {
                for d in 0..dim {
                    center[d] += self.participants[i].influence * positions[i][d];
                }
            }
            for v in &mut center {
                *v /= total_inf;
            }

            for p in &mut self.participants {
                let openness = 1.0 / (1.0 + p.influence);
                let new_pos: Vec<f64> = (0..dim)
                    .map(|d| p.position[d] + openness * (center[d] - p.position[d]))
                    .collect();
                p.position = new_pos;
            }
        }

        let final_positions: Vec<Vec<f64>> = self
            .participants
            .iter()
            .map(|p| p.position.clone())
            .collect();
        let final_center = weighted_center(&final_positions);
        let final_dist = avg_distance_st(&final_positions);
        let confidence = (1.0 - final_dist).clamp(0.0, 1.0);

        ConsensusResult {
            position: final_center,
            confidence,
            rounds: self.round,
        }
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

    /// Internal: average distance to geometric center.
    fn avg_distance(&self, positions: &[Vec<f64>]) -> f64 {
        avg_distance_st(positions)
    }
}

// ----------------------------------------------------------------------
// Free-function helpers matching the Python static-method API.
// ----------------------------------------------------------------------

fn weighted_center(positions: &[Vec<f64>]) -> Vec<f64> {
    if positions.is_empty() {
        return Vec::new();
    }
    let n = positions.len();
    let dim = positions[0].len();
    let mut center = vec![0.0_f64; dim];
    for p in positions {
        for d in 0..dim {
            center[d] += p[d];
        }
    }
    for v in &mut center {
        *v /= n as f64;
    }
    center
}

fn avg_distance_st(positions: &[Vec<f64>]) -> f64 {
    if positions.len() < 2 {
        return 0.0;
    }
    let n = positions.len();
    let dim = positions[0].len();
    let mut center = vec![0.0_f64; dim];
    for p in positions {
        for d in 0..dim {
            center[d] += p[d];
        }
    }
    for v in &mut center {
        *v /= n as f64;
    }
    let total: f64 = positions
        .iter()
        .map(|p| {
            let mut s = 0.0;
            for d in 0..dim {
                let diff = p[d] - center[d];
                s += diff * diff;
            }
            s.sqrt()
        })
        .sum();
    total / n as f64
}
