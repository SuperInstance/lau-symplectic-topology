//! Marsden–Weinstein reduction as **dimension bookkeeping**.
//!
//! Theorem (Marsden–Weinstein 1974; Meyer 1973): for a Hamiltonian
//! `G`-action on `(M, ω)` with moment map `μ`, if `a` is a regular value
//! and `G_a` acts freely and properly on `μ⁻¹(a)`, then
//! `μ⁻¹(a)/G_a` is symplectic. For `a = 0` (or abelian `G`) its dimension is
//! `dim M − 2 dim G`. Nothing here checks regularity, freeness, or builds
//! the quotient; the functions compute that dimension.

use crate::symplectic_form::SymplecticForm;
use serde::{Deserialize, Serialize};

/// Dimension count for a reduction.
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

fn reduced(m: usize, g: usize) -> Option<usize> {
    m.checked_sub(2 * g)
}

/// `dim M − 2 dim G` with the validity flag above. Never panics (earlier
/// releases overflowed when `2 dim G > dim M`).
pub fn marsden_weinstein_reduce(
    manifold_dim: usize,
    group_dim: usize,
    description: &str,
) -> ReductionResult {
    let r = reduced(manifold_dim, group_dim);
    ReductionResult {
        original_dim: manifold_dim,
        group_dim,
        reduced_dim: r.unwrap_or(0),
        description: description.to_string(),
        valid: matches!(r, Some(d) if d > 0 && d.is_multiple_of(2)),
    }
}

/// `Cⁿ // S¹ = CPⁿ⁻¹`: the diagonal circle action, `μ(z) = |z|²/2`,
/// reduced at a positive level. Dimension `2n − 2`; valid for `n ≥ 2`.
/// `n = 0` returns `valid = false` (earlier releases overflowed).
pub fn reduce_to_cp_n(n: usize) -> ReductionResult {
    ReductionResult {
        original_dim: 2 * n,
        group_dim: 1,
        reduced_dim: (2 * n).saturating_sub(2),
        description: format!(
            "CP^{} (from S^1 action on R^{})",
            n.saturating_sub(1),
            2 * n
        ),
        valid: n > 1,
    }
}

/// **Placeholder:** always `reduced_dim = 0`, `valid = false`; the
/// arguments only fill the label and the fields `2n²`, `n²`.
#[deprecated(since = "0.1.1", note = "placeholder: computes nothing")]
pub fn reduce_to_coadjoint_orbit(n: usize, k: usize) -> ReductionResult {
    ReductionResult {
        original_dim: 2 * n * n,
        group_dim: n * n,
        reduced_dim: 0,
        description: format!("Coadjoint orbit of U({}) at level {}", n, k),
        valid: false,
    }
}

/// [`marsden_weinstein_reduce`] with a fixed label.
pub fn reduce_torus_action(total_dim: usize, torus_dim: usize) -> ReductionResult {
    marsden_weinstein_reduce(total_dim, torus_dim, "Reduced torus action")
}

/// `true` iff `m_dim − 2 g_dim` is positive and even (dimension count only;
/// unrelated to "quantization commutes with reduction"). Never panics.
pub fn verify_reduction_dimension(m_dim: usize, g_dim: usize) -> bool {
    matches!(reduced(m_dim, g_dim), Some(d) if d > 0 && d.is_multiple_of(2))
}

/// The **standard** form `ω₀` on `R^{dim − 2·rank}`, or `None` if that
/// dimension is negative, zero or odd. The input form's matrix is not
/// used: this is dimension bookkeeping, not a computed reduced form.
pub fn reduce_symplectic_form(
    form: &SymplecticForm,
    moment_map_rank: usize,
) -> Option<SymplecticForm> {
    let reduced_dim = reduced(form.dimension(), moment_map_rank)?;
    if reduced_dim == 0 || !reduced_dim.is_multiple_of(2) {
        return None;
    }
    Some(SymplecticForm::standard(reduced_dim / 2))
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
        let w = SymplecticForm::standard(3); // dim 6
        let reduced = reduce_symplectic_form(&w, 1);
        assert!(reduced.is_some());
        assert_eq!(reduced.unwrap().dimension(), 4);
    }

    #[test]
    fn test_reduce_to_zero_fails() {
        let w = SymplecticForm::standard(1); // dim 2
        let reduced = reduce_symplectic_form(&w, 1);
        assert!(reduced.is_none());
    }
}
