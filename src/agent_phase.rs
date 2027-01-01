//! **Teaching toy:** symplectic vocabulary applied to a vector of agent
//! state numbers. A state is a point of `(R²ⁿ, ω₀)` (first half
//! "position", second half "momentum"); "reachable" means inside the
//! Euclidean ball of radius `energy_bound`. No dynamics of any real agent
//! are modelled, and none of the outputs is a measured property of one.

use crate::capacity::SymplecticCapacity;
use crate::lagrangian::LagrangianSubmanifold;
use crate::symplectic_form::SymplecticForm;
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// An agent's state in phase space.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentState {
    /// State vector in R^{2n}: first n components are "position" (current state),
    /// last n are "momentum" (direction of change).
    pub phase_vector: Vec<f64>,
    /// Name/label
    pub label: String,
}

impl AgentState {
    /// Concatenate `position` and `momentum`. Lengths are not checked; if
    /// they differ, [`Self::position`]/[`Self::momentum`] split at the
    /// midpoint and will not return the inputs.
    pub fn new(label: &str, position: &[f64], momentum: &[f64]) -> Self {
        let mut pv = position.to_vec();
        pv.extend_from_slice(momentum);
        Self {
            phase_vector: pv,
            label: label.to_string(),
        }
    }

    /// Position components.
    pub fn position(&self) -> &[f64] {
        &self.phase_vector[..self.phase_vector.len() / 2]
    }

    /// Momentum components.
    pub fn momentum(&self) -> &[f64] {
        &self.phase_vector[self.phase_vector.len() / 2..]
    }

    /// Phase space dimension.
    pub fn dim(&self) -> usize {
        self.phase_vector.len()
    }
}

/// The agent phase space: a symplectic manifold of possible states.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentPhaseSpace {
    /// Number of degrees of freedom (half-dimension)
    pub n_dof: usize,
    /// The symplectic form
    pub form: SymplecticForm,
    /// Energy bound (the agent operates within a ball of this radius in phase space)
    pub energy_bound: f64,
    /// Name
    pub name: String,
}

impl AgentPhaseSpace {
    /// `None` unless `1 <= n_dof <= MAX_HALF_DIM` and the bound is finite and >= 0.
    pub fn new(name: &str, n_dof: usize, energy_bound: f64) -> Option<Self> {
        if !energy_bound.is_finite() || energy_bound < 0.0 {
            return None;
        }
        Some(Self {
            n_dof,
            form: SymplecticForm::standard(n_dof)?,
            energy_bound,
            name: name.to_string(),
        })
    }

    /// Gromov width `π·energy_bound²` of the reachable ball.
    pub fn reachable_capacity(&self) -> f64 {
        SymplecticCapacity::ball_gromov_width(self.n_dof, self.energy_bound).value
    }

    /// `|state| ≤ energy_bound` (Euclidean norm of the phase vector).
    pub fn is_reachable(&self, state: &AgentState) -> bool {
        let v = DVector::from_vec(state.phase_vector.clone());
        v.len() == self.form.dimension() && v.norm() <= self.energy_bound
    }

    /// `possible` iff both states are reachable. (Inside a ball any two
    /// points are joined by a compactly supported Hamiltonian flow, so this
    /// is the right test for the ball model.) Also reports `ω₀(from, to)`
    /// and the Euclidean distance as `energy_cost` — a label, not an energy.
    ///
    /// # Panics
    /// If a phase vector length differs from `2·n_dof`.
    pub fn can_transition(&self, from: &AgentState, to: &AgentState) -> TransitionResult {
        let from_reach = self.is_reachable(from);
        let to_reach = self.is_reachable(to);
        let v_from = DVector::from_vec(from.phase_vector.clone());
        let v_to = DVector::from_vec(to.phase_vector.clone());
        let symplectic_area = self.form.apply(&v_from, &v_to);

        TransitionResult {
            possible: from_reach && to_reach,
            from_reachable: from_reach,
            to_reachable: to_reach,
            symplectic_area,
            energy_cost: if v_from.len() == v_to.len() {
                (v_to - v_from).norm()
            } else {
                f64::NAN
            },
        }
    }

    /// `n_dof` modes, each with constant `frequency = 1.0` and capacity
    /// `π·energy_bound²/n_dof` (the ball's width shared equally). Fixed
    /// values, not computed from any Hamiltonian.
    pub fn accessible_modes(&self) -> Vec<ModeInfo> {
        (0..self.n_dof.min(crate::MAX_HALF_DIM))
            .map(|i| ModeInfo {
                mode_index: i,
                frequency: 1.0, // Standard harmonic oscillator
                capacity: SymplecticCapacity::ball_gromov_width(
                    1,
                    self.energy_bound / (self.n_dof as f64).sqrt(),
                )
                .value,
            })
            .collect()
    }

    /// Labels for the zero section and a fibre (no computation).
    pub fn consistent_state_manifolds(&self) -> Vec<LagrangianSubmanifold> {
        vec![
            LagrangianSubmanifold::zero_section(self.n_dof),
            LagrangianSubmanifold::fiber(self.n_dof),
        ]
    }
}

/// Result of a transition check.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransitionResult {
    /// Both endpoints reachable.
    pub possible: bool,
    /// Source within the bound.
    pub from_reachable: bool,
    /// Target within the bound.
    pub to_reachable: bool,
    /// `ω₀(from, to)`.
    pub symplectic_area: f64,
    /// Euclidean distance `|to − from|`.
    pub energy_cost: f64,
}

/// Information about an accessible mode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModeInfo {
    /// `0..n_dof`.
    pub mode_index: usize,
    /// Always 1.0.
    pub frequency: f64,
    /// `π·energy_bound²/n_dof`.
    pub capacity: f64,
}

/// Analyze the phase space structure for an agent with given state dimension.
pub fn analyze_agent_phase_space(n_dof: usize, energy_bound: f64) -> Option<AgentAnalysis> {
    let ps = AgentPhaseSpace::new("agent", n_dof, energy_bound)?;
    let cap = ps.reachable_capacity();
    let modes = ps.accessible_modes();
    let lagrangians = ps.consistent_state_manifolds();

    // Check non-squeezing: what's the maximum "focused" state reachable?
    let max_focus_radius = (cap / std::f64::consts::PI).sqrt();

    Some(AgentAnalysis {
        n_dof,
        energy_bound,
        total_capacity: cap,
        accessible_modes: modes,
        lagrangian_structures: lagrangians,
        max_focus_radius,
    })
}

/// Complete analysis of an agent's phase space.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentAnalysis {
    /// Degrees of freedom.
    pub n_dof: usize,
    /// Ball radius.
    pub energy_bound: f64,
    /// `π·energy_bound²`.
    pub total_capacity: f64,
    /// See [`AgentPhaseSpace::accessible_modes`].
    pub accessible_modes: Vec<ModeInfo>,
    /// Zero section and fibre labels.
    pub lagrangian_structures: Vec<LagrangianSubmanifold>,
    /// `√(total_capacity/π) = energy_bound`.
    pub max_focus_radius: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_agent_state_creation() {
        let s = AgentState::new("idle", &[1.0, 2.0], &[0.5, -0.3]);
        assert_eq!(s.dim(), 4);
        assert_eq!(s.position(), &[1.0, 2.0]);
        assert_eq!(s.momentum(), &[0.5, -0.3]);
    }

    #[test]
    fn test_phase_space_creation() {
        let ps = AgentPhaseSpace::new("test", 3, 10.0).unwrap();
        assert_eq!(ps.n_dof, 3);
        assert_eq!(ps.form.dimension(), 6);
    }

    #[test]
    fn test_reachable_state() {
        let ps = AgentPhaseSpace::new("test", 2, 5.0).unwrap();
        let s = AgentState::new("in", &[1.0, 0.0], &[0.0, 1.0]);
        assert!(ps.is_reachable(&s));
    }

    #[test]
    fn test_unreachable_state() {
        let ps = AgentPhaseSpace::new("test", 2, 1.0).unwrap();
        let s = AgentState::new("out", &[5.0, 5.0], &[5.0, 5.0]);
        assert!(!ps.is_reachable(&s));
    }

    #[test]
    fn test_transition_possible() {
        let ps = AgentPhaseSpace::new("test", 1, 5.0).unwrap();
        let s1 = AgentState::new("a", &[1.0], &[0.0]);
        let s2 = AgentState::new("b", &[0.0], &[1.0]);
        let r = ps.can_transition(&s1, &s2);
        assert!(r.possible);
    }

    #[test]
    fn test_transition_blocked() {
        let ps = AgentPhaseSpace::new("test", 1, 0.5).unwrap();
        let s1 = AgentState::new("a", &[0.1], &[0.1]);
        let s2 = AgentState::new("b", &[5.0], &[5.0]);
        let r = ps.can_transition(&s1, &s2);
        assert!(!r.possible);
        assert!(!r.to_reachable);
    }

    #[test]
    fn test_accessible_modes() {
        let ps = AgentPhaseSpace::new("test", 3, 3.0).unwrap();
        let modes = ps.accessible_modes();
        assert_eq!(modes.len(), 3);
    }

    #[test]
    fn test_consistent_state_manifolds() {
        let ps = AgentPhaseSpace::new("test", 2, 5.0).unwrap();
        let lag = ps.consistent_state_manifolds();
        assert_eq!(lag.len(), 2);
        assert_eq!(lag[0].dimension, 2);
    }

    #[test]
    fn test_agent_analysis() {
        let a = analyze_agent_phase_space(2, 5.0).unwrap();
        assert_eq!(a.n_dof, 2);
        assert!(a.total_capacity > 0.0);
        assert!(a.max_focus_radius > 0.0);
    }

    #[test]
    fn test_symplectic_area_transition() {
        let ps = AgentPhaseSpace::new("test", 1, 10.0).unwrap();
        let s1 = AgentState::new("a", &[1.0], &[0.0]);
        let s2 = AgentState::new("b", &[0.0], &[1.0]);
        let r = ps.can_transition(&s1, &s2);
        // ω₀([1,0], [0,1]) = 1.0
        assert!((r.symplectic_area - 1.0).abs() < 1e-10);
    }
}
