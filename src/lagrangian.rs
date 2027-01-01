//! Lagrangian submanifolds: half-dimensional, totally isotropic submanifolds.

use crate::symplectic_form::{columns, rank, SymplecticForm};
use nalgebra::{Complex, DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// A **label** for a standard Lagrangian in `R²ⁿ = T*Rⁿ` (name, dimension,
/// kind). No geometry is stored; use [`graph_lagrangian`] or explicit bases
/// with [`verify_lagrangian`] for computation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LagrangianSubmanifold {
    /// Label.
    pub name: String,
    /// Dimension of the Lagrangian (should be half the ambient dimension)
    pub dimension: usize,
    /// The kind of Lagrangian
    pub kind: LagrangianKind,
}

/// Types of Lagrangian submanifolds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum LagrangianKind {
    /// The zero section {y = 0} in (T*X, ω_canonical)
    ZeroSection,
    /// A graph of an exact 1-form df in T*X
    ExactOneForm,
    /// The fiber {x = x₀} in T*X
    Fiber,
    /// A general linear Lagrangian subspace
    Linear,
}

impl LagrangianSubmanifold {
    /// The zero section {y = 0} in R^{2n} with the standard symplectic form.
    pub fn zero_section(n: usize) -> Self {
        Self {
            name: format!("Zero section in R^{}", n.saturating_mul(2)),
            dimension: n,
            kind: LagrangianKind::ZeroSection,
        }
    }

    /// A fiber {x = x₀} in R^{2n}.
    pub fn fiber(n: usize) -> Self {
        Self {
            name: format!("Fiber in R^{}", n.saturating_mul(2)),
            dimension: n,
            kind: LagrangianKind::Fiber,
        }
    }

    /// Graph of exact 1-form df where f is a function on R^n.
    pub fn exact_one_form(n: usize, f_name: &str) -> Self {
        Self {
            name: format!("Graph of d({}) in R^{}", f_name, n.saturating_mul(2)),
            dimension: n,
            kind: LagrangianKind::ExactOneForm,
        }
    }
}

/// Check a basis: `n` independent vectors on which ω vanishes.
pub fn verify_lagrangian(form: &SymplecticForm, basis: &[DVector<f64>]) -> LagrangianCheck {
    let is_half_dim = basis.len() == form.half_dimension();
    let is_isotropic = form.is_isotropic(basis);
    // More than 2n vectors cannot be isotropic and independent; do not list them.
    let mut pairwise_products = Vec::new();
    if basis.len() <= form.dimension() {
        for i in 0..basis.len() {
            for j in i..basis.len() {
                pairwise_products.push(form.apply(&basis[i], &basis[j]));
            }
        }
    }
    LagrangianCheck {
        is_lagrangian: form.is_lagrangian_subspace(basis),
        is_isotropic,
        is_half_dimension: is_half_dim,
        pairwise_products,
    }
}

/// Result of checking Lagrangian conditions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LagrangianCheck {
    /// `is_isotropic && is_half_dimension`.
    pub is_lagrangian: bool,
    /// All pairwise `|ω| ≤ 1e-10`.
    pub is_isotropic: bool,
    /// `basis.len() == n`.
    pub is_half_dimension: bool,
    /// `ω(bᵢ, bⱼ)` for `i ≤ j`, row-major.
    pub pairwise_products: Vec<f64>,
}

/// Basis `(eᵢ, A eᵢ)` of the graph `{(x, Ax)}` in block coordinates — a
/// Lagrangian of `(R²ⁿ, ω₀)` iff `A` is symmetric. `None` if `A` is not
/// square or `|A − Aᵀ|` has an entry `> 1e-10`.
pub fn graph_lagrangian(a: &DMatrix<f64>) -> Option<Vec<DVector<f64>>> {
    let n = a.nrows();
    if a.ncols() != n {
        return None;
    }
    // Check symmetry
    let diff = a - &a.transpose();
    if !diff.iter().all(|&x| x.abs() <= 1e-10) || n > crate::MAX_HALF_DIM {
        return None;
    }
    // Basis: standard basis vectors (e_i, A*e_i)
    let mut basis = Vec::new();
    for i in 0..n {
        let mut v = DVector::zeros(2 * n);
        v[i] = 1.0;
        for j in 0..n {
            v[n + j] += a[(j, i)]; // A*e_i
        }
        basis.push(v);
    }
    Some(basis)
}

/// The phase arg det(X + iY) of a Lagrangian basis with columns (X; Y), for the
/// standard complex structure. It depends on the orientation of the basis.
/// `None` if the basis is not Lagrangian for `form`.
pub fn lagrangian_angle(form: &SymplecticForm, basis: &[DVector<f64>]) -> Option<f64> {
    if !form.is_lagrangian_subspace(basis) {
        return None;
    }
    let n = basis.len();
    let unit: Vec<DVector<f64>> = basis.iter().map(|v| v / v.amax()).collect();
    let m = DMatrix::from_fn(n, n, |i, j| Complex::new(unit[j][i], unit[j][n + i]));
    let det = m.determinant();
    (det.re.is_finite() && det.im.is_finite() && det.norm_sqr() > 0.0).then(|| det.im.atan2(det.re))
}

/// Dimension of the intersection of two Lagrangian subspaces (0 when transverse).
/// `None` if either basis is not Lagrangian.
pub fn lagrangian_intersection_dimension(
    form: &SymplecticForm,
    basis1: &[DVector<f64>],
    basis2: &[DVector<f64>],
) -> Option<usize> {
    if !form.is_lagrangian_subspace(basis1) || !form.is_lagrangian_subspace(basis2) {
        return None;
    }
    let both: Vec<DVector<f64>> = basis1.iter().chain(basis2).cloned().collect();
    Some(both.len() - rank(columns(form.dimension(), &both)?)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_section_is_lagrangian() {
        let w = SymplecticForm::standard(2).unwrap();
        let basis = vec![
            DVector::from_vec(vec![1.0, 0.0, 0.0, 0.0]),
            DVector::from_vec(vec![0.0, 1.0, 0.0, 0.0]),
        ];
        let check = verify_lagrangian(&w, &basis);
        assert!(check.is_lagrangian);
        assert!(check.is_isotropic);
        assert!(check.is_half_dimension);
    }

    #[test]
    fn test_fiber_is_lagrangian() {
        let w = SymplecticForm::standard(2).unwrap();
        let basis = vec![
            DVector::from_vec(vec![0.0, 0.0, 1.0, 0.0]),
            DVector::from_vec(vec![0.0, 0.0, 0.0, 1.0]),
        ];
        let check = verify_lagrangian(&w, &basis);
        assert!(check.is_lagrangian);
    }

    #[test]
    fn test_non_lagrangian_wrong_dim() {
        let w = SymplecticForm::standard(2).unwrap();
        let basis = vec![DVector::from_vec(vec![1.0, 0.0, 0.0, 0.0])];
        let check = verify_lagrangian(&w, &basis);
        assert!(!check.is_lagrangian);
        assert!(!check.is_half_dimension);
    }

    #[test]
    fn test_non_isotropic() {
        let w = SymplecticForm::standard(1).unwrap();
        let basis = vec![
            DVector::from_vec(vec![1.0, 0.0]),
            DVector::from_vec(vec![1.0, 1.0]),
        ];
        let check = verify_lagrangian(&w, &basis);
        assert!(!check.is_isotropic);
    }

    #[test]
    fn test_graph_lagrangian_symmetric() {
        let a = DMatrix::from_row_slice(2, 2, &[1.0, 0.5, 0.5, 2.0]);
        let basis = graph_lagrangian(&a);
        assert!(basis.is_some());
        let basis = basis.unwrap();
        let w = SymplecticForm::standard(2).unwrap();
        let check = verify_lagrangian(&w, &basis);
        assert!(check.is_lagrangian);
    }

    #[test]
    fn test_graph_lagrangian_non_symmetric() {
        let a = DMatrix::from_row_slice(2, 2, &[0.0, 1.0, 0.0, 0.0]);
        let result = graph_lagrangian(&a);
        assert!(result.is_none());
    }

    #[test]
    fn test_lagrangian_2d_rotation() {
        // Rotated Lagrangian: {t(cos θ, sin θ)} in R^2 is Lagrangian for any θ
        let w = SymplecticForm::standard(1).unwrap();
        let basis = vec![DVector::from_vec(vec![1.0, 0.0])];
        let check = verify_lagrangian(&w, &basis);
        assert!(check.is_lagrangian);
    }
}
