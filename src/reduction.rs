//! Symplectic reduction (Marsden-Weinstein quotient).

use crate::symplectic_form::SymplecticForm;
use serde::{Deserialize, Serialize};

/// Symplectic reduction (Marsden-Weinstein theorem):
/// Given a Hamiltonian G-action on (M, ω) with moment map μ: M → g*,
/// if a ∈ g* is a regular value and G acts freely on μ⁻¹(a),
/// then M_a = μ⁻¹(a)/G is a symplectic manifold of dimension dim(M) - 2·dim(G).

/// Result of a symplectic reduction computation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReductionResult {
    /// `dim M`.
    pub original_dim: usize,
    /// `dim G`.
    pub group_dim: usize,
    /// `dim M − 2 dim G`, or 0 when that is negative.
    pub reduced_dim: usize,
    /// Label.
    pub description: String,
    /// `true` iff `dim M − 2 dim G` is positive and even. (Zero-dimensional
    /// quotients — points — are reported as not valid by this convention.)
    pub valid: bool,
}

/// dim M - 2·dim G, assuming a free action at a regular value. `valid` is false
/// (and `reduced_dim` 0) when the numbers do not allow it.
pub fn marsden_weinstein_reduce(
    manifold_dim: usize,
    group_dim: usize,
    description: &str,
) -> ReductionResult {
    let reduced = group_dim
        .checked_mul(2)
        .and_then(|g| manifold_dim.checked_sub(g));
    ReductionResult {
        original_dim: manifold_dim,
        group_dim,
        reduced_dim: reduced.unwrap_or(0),
        description: description.to_string(),
        valid: reduced.is_some_and(|r| r > 0 && r % 2 == 0),
    }
}

/// Reduction of C^n by the diagonal circle action, giving CP^(n-1).
pub fn reduce_to_cp_n(n: usize) -> ReductionResult {
    let dim = n.checked_mul(2);
    ReductionResult {
        original_dim: dim.unwrap_or(0),
        group_dim: 1,
        reduced_dim: dim.and_then(|d| d.checked_sub(2)).unwrap_or(0),
        description: format!(
            "CP^{} (from S^1 action on R^{})",
            n.saturating_sub(1),
            n.saturating_mul(2)
        ),
        valid: n > 1 && dim.is_some(),
    }
}

/// [`marsden_weinstein_reduce`] with a fixed label.
pub fn reduce_torus_action(total_dim: usize, torus_dim: usize) -> ReductionResult {
    marsden_weinstein_reduce(total_dim, torus_dim, "Reduced torus action")
}

/// `true` iff the dimension bookkeeping of a Marsden–Weinstein reduction of
/// an `m_dim`-dimensional manifold by a `g_dim`-dimensional group is valid.
pub fn verify_reduction_dimension(m_dim: usize, g_dim: usize) -> bool {
    marsden_weinstein_reduce(m_dim, g_dim, "").valid
}

/// The **standard** form `ω₀` on `R^{dim − 2·rank}`, or `None` if that
/// dimension is negative, zero or odd. The input form's matrix is not
/// used: this is dimension bookkeeping, not a computed reduced form.
pub fn reduce_symplectic_form(
    form: &SymplecticForm,
    moment_map_rank: usize,
) -> Option<SymplecticForm> {
    let reduced_dim = form
        .dimension()
        .checked_sub(moment_map_rank.checked_mul(2)?)?;
    if reduced_dim == 0 || reduced_dim % 2 != 0 {
        return None;
    }
    SymplecticForm::standard(reduced_dim / 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_marsden_weinstein_basic() {
        let r = marsden_weinstein_reduce(4, 1, "test");
        assert_eq!(r.reduced_dim, 2);
        assert!(r.valid);
    }

    #[test]
    fn test_reduce_to_cp2() {
        let r = reduce_to_cp_n(3);
        assert_eq!(r.reduced_dim, 4); // CP^2 has real dim 4
        assert!(r.valid);
    }

    #[test]
    fn test_reduce_to_cp1() {
        let r = reduce_to_cp_n(2);
        assert_eq!(r.reduced_dim, 2); // CP^1 = S^2
        assert!(r.valid);
    }

    #[test]
    fn test_reduction_dimension_formula() {
        // dim(M_red) = dim(M) - 2*dim(G)
        assert_eq!(marsden_weinstein_reduce(6, 1, "").reduced_dim, 4);
        assert_eq!(marsden_weinstein_reduce(8, 2, "").reduced_dim, 4);
        assert_eq!(marsden_weinstein_reduce(4, 2, "").reduced_dim, 0);
    }

    #[test]
    fn test_torus_reduction() {
        let r = reduce_torus_action(4, 1);
        assert_eq!(r.reduced_dim, 2);
        assert!(r.valid);
    }

    #[test]
    fn test_verify_reduction() {
        assert!(verify_reduction_dimension(6, 2)); // 6 - 4 = 2 ✓
        assert!(!verify_reduction_dimension(4, 2)); // 4 - 4 = 0 ✗
        assert!(verify_reduction_dimension(10, 3)); // 10 - 6 = 4 ✓
    }

    #[test]
    fn test_reduce_symplectic_form() {
        let w = SymplecticForm::standard(3).unwrap(); // dim 6
        let reduced = reduce_symplectic_form(&w, 1);
        assert!(reduced.is_some());
        assert_eq!(reduced.unwrap().dimension(), 4);
    }

    #[test]
    fn test_reduce_to_zero_fails() {
        let w = SymplecticForm::standard(1).unwrap(); // dim 2
        let reduced = reduce_symplectic_form(&w, 1);
        assert!(reduced.is_none());
    }
}
