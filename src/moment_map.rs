//! Moment maps and Hamiltonian group actions.

use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// A moment map μ: M → g* for a Hamiltonian G-action on (M, ω).
/// Properties:
/// 1. dμ^ξ = ι_{X_ξ} ω for all ξ ∈ g (where X_ξ is the infinitesimal generator)
/// 2. μ is G-equivariant: μ(g·x) = Ad*_g(μ(x))
/// 3. Components μ_ξ = ⟨μ, ξ⟩ satisfy {μ_ξ, μ_η} = μ_{[ξ,η]} (moment map condition)

/// A moment map for a torus action on R^{2n}.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MomentMap {
    /// Torus rank `k`.
    pub group_dim: usize,
    /// `2n`.
    pub ambient_dim: usize,
    /// Weight matrix `w` (`k` rows of `n` entries). A row of the wrong
    /// length makes [`Self::evaluate`] answer `None`.
    pub coefficients: Vec<Vec<f64>>,
    /// Name/description
    pub name: String,
}

impl MomentMap {
    /// Rotation of `C`: `μ(z) = |z|²/2`. (Earlier releases stored weight
    /// 0, so `evaluate` returned 0 everywhere.)
    pub fn s1_rotation() -> Self {
        Self {
            group_dim: 1,
            ambient_dim: 2,
            coefficients: vec![vec![1.0]], // μ = (x² + y²)/2
            name: "S¹ rotation on C".into(),
        }
    }

    /// Weight 1 on every coordinate of C^n, for `1 <= n <= MAX_HALF_DIM`.
    pub fn diagonal_s1(n: usize) -> Option<Self> {
        if n == 0 || n > crate::MAX_HALF_DIM {
            return None;
        }
        Some(Self {
            group_dim: 1,
            ambient_dim: 2 * n,
            coefficients: vec![vec![1.0; n]],
            name: format!("Diagonal S¹ on C^{}", n),
        })
    }

    /// `Tᵏ` on `Cⁿ` with weight matrix `weights` (`k × n`), unvalidated.
    pub fn torus_action(n: usize, k: usize, weights: Vec<Vec<f64>>) -> Self {
        Self {
            group_dim: k,
            ambient_dim: n.saturating_mul(2),
            coefficients: weights,
            name: format!("T^{} action on C^{}", k, n),
        }
    }

    /// μⱼ = Σᵢ wⱼᵢ (xᵢ² + yᵢ²)/2 with the point ordered (x₁, …, xₙ, y₁, …, yₙ),
    /// the block convention of [`crate::SymplecticForm::standard`].
    /// `None` unless the weights are `group_dim` rows of `ambient_dim / 2`,
    /// the point has `ambient_dim` entries and the result is finite.
    pub fn evaluate(&self, point: &DVector<f64>) -> Option<DVector<f64>> {
        let n = self.ambient_dim / 2;
        if point.len() != self.ambient_dim
            || !self.ambient_dim.is_multiple_of(2)
            || self.coefficients.len() != self.group_dim
            || self.coefficients.iter().any(|row| row.len() != n)
        {
            return None;
        }
        let result: Vec<f64> = self
            .coefficients
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .map(|(i, w)| w * (point[i] * point[i] + point[n + i] * point[n + i]) / 2.0)
                    .sum()
            })
            .collect();
        result
            .iter()
            .all(|x| x.is_finite())
            .then(|| DVector::from_vec(result))
    }
}

/// Hamiltonian group action.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HamiltonianAction {
    /// Group label.
    pub group_name: String,
    /// Group dimension.
    pub group_dim: usize,
    /// Moment map.
    pub moment_map: MomentMap,
    /// Effectiveness flag (stored, not computed).
    pub effective: bool,
}

impl HamiltonianAction {
    /// The diagonal `S¹` action on `Cⁿ`, labelled `"S¹"`.
    /// `None` for `n = 0` or above `MAX_HALF_DIM`.
    pub fn standard_s1(n: usize) -> Option<Self> {
        Some(Self {
            group_name: "S¹".into(),
            group_dim: 1,
            moment_map: MomentMap::diagonal_s1(n)?,
            effective: true,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_s1_rotation() {
        let mu = MomentMap::s1_rotation();
        assert_eq!(mu.group_dim, 1);
        assert_eq!(mu.ambient_dim, 2);
    }

    #[test]
    fn test_diagonal_s1_evaluate() {
        let mu = MomentMap::diagonal_s1(2).unwrap();
        let p = DVector::from_vec(vec![1.0, 0.0, 0.0, 1.0]);
        let val = mu.evaluate(&p).unwrap();
        // μ = (|z₁|² + |z₂|²)/2 = (1 + 1)/2 = 1.0
        // Default weights are all 1.0 since coefficients are zeros
        assert!((val[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_moment_map_at_origin() {
        let mu = MomentMap::diagonal_s1(3).unwrap();
        let p = DVector::zeros(6);
        let val = mu.evaluate(&p).unwrap();
        assert!(val[0].abs() < 1e-10);
    }

    #[test]
    fn test_torus_action_evaluate() {
        let mu = MomentMap::torus_action(2, 2, vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
        let p = DVector::from_vec(vec![1.0, 0.0, 0.0, 2.0]);
        let val = mu.evaluate(&p).unwrap();
        // μ₁ = 1*(1)/2 + 0*(4)/2 = 0.5
        // μ₂ = 0*(1)/2 + 1*(4)/2 = 2.0
        assert!((val[0] - 0.5).abs() < 1e-10);
        assert!((val[1] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_hamiltonian_action_s1() {
        let action = HamiltonianAction::standard_s1(2).unwrap();
        assert!(action.effective);
        assert_eq!(action.group_dim, 1);
    }
}
