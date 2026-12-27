//! Lagrangian submanifolds: half-dimensional, totally isotropic submanifolds.

use crate::symplectic_form::SymplecticForm;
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
            name: format!("Zero section in R^{}", 2 * n),
            dimension: n,
            kind: LagrangianKind::ZeroSection,
        }
    }

    /// A fiber {x = x₀} in R^{2n}.
    pub fn fiber(n: usize) -> Self {
        Self {
            name: format!("Fiber in R^{}", 2 * n),
            dimension: n,
            kind: LagrangianKind::Fiber,
        }
    }

    /// Graph of exact 1-form df where f is a function on R^n.
    pub fn exact_one_form(n: usize, f_name: &str) -> Self {
        Self {
            name: format!("Graph of d({}) in R^{}", f_name, 2 * n),
            dimension: n,
            kind: LagrangianKind::ExactOneForm,
        }
    }
}

/// Report on the Lagrangian conditions for `span(basis)`: half-dimension
/// (`basis.len() == n`) and isotropy (`|ω(bᵢ, bⱼ)| ≤ 1e-10` for all
/// `i ≤ j`, products listed in `pairwise_products`). Linear independence is
/// not checked.
///
/// # Panics
/// If a vector has length `≠ 2n`.
pub fn verify_lagrangian(form: &SymplecticForm, basis: &[DVector<f64>]) -> LagrangianCheck {
    let n = form.half_dimension();
    let is_half_dim = basis.len() == n;
    let mut pairwise_omega = Vec::new();
    let mut all_zero = true;
    for i in 0..basis.len() {
        for j in i..basis.len() {
            let val = form.apply(&basis[i], &basis[j]);
            if val.abs() > 1e-10 {
                all_zero = false;
            }
            pairwise_omega.push(val);
        }
    }
    let is_isotropic = all_zero;
    let is_lagrangian = is_half_dim && is_isotropic;
    LagrangianCheck {
        is_lagrangian,
        is_isotropic,
        is_half_dimension: is_half_dim,
        pairwise_products: pairwise_omega,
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
    if diff.iter().any(|&x| x.abs() > 1e-10) {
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

/// Lagrangian angle `θ = arg det(X + iY) ∈ (−π, π]` of a linear Lagrangian
/// `L ⊂ R²ⁿ = Cⁿ` spanned by `basis`, where column `j` of `X` (resp. `Y`)
/// is the first (resp. last) `n` entries of `basis[j]` (block convention,
/// `zₖ = xₖ + i yₖ`). Equals `arg det U` for the unitary `U` with
/// `L = U·Rⁿ`; the value is defined mod `π` as a function of `L` alone
/// (it changes by `π` when one basis vector is negated) and mod `2π` for
/// an oriented basis.
///
/// Examples: zero section `Rⁿ` → 0; graph of symmetric `A` →
/// `Σ atan λᵢ(A)` (mod 2π); fibre `iRⁿ` → `nπ/2` (mod 2π).
///
/// Returns 0.0 if `basis.len() ≠ n`, `n = 0`, or `det(X + iY) = 0` (the
/// vectors are dependent, or not Lagrangian). Earlier releases took the
/// real determinant of a non-square `2n × n` matrix and **panicked on
/// every valid input**.
///
/// # Panics
/// If a vector has length `< 2n`.
pub fn lagrangian_angle(form: &SymplecticForm, basis: &[DVector<f64>]) -> f64 {
    let n = form.half_dimension();
    if basis.len() != n || n == 0 {
        return 0.0;
    }
    let z = DMatrix::from_fn(n, n, |i, j| Complex::new(basis[j][i], basis[j][n + i]));
    let det = z.determinant();
    if det.norm() == 0.0 {
        return 0.0;
    }
    det.arg()
}

/// **Not an intersection number.** For two linear Lagrangians (n vectors
/// each) returns 1 if they meet transversally (only at the origin), else
/// `dim(L₁ ∩ L₂)`, computed as `2n − rank[B₁ | −B₂]` with SVD tolerance
/// `1e-10`. The two cases share one integer, so a return of 1 is
/// ambiguous (transverse, or a 1-dimensional intersection).
///
/// # Panics
/// If either basis has more than `n` vectors or a vector shorter than
/// `2n`.
pub fn lagrangian_intersection_number(
    form: &SymplecticForm,
    basis1: &[DVector<f64>],
    basis2: &[DVector<f64>],
) -> usize {
    // Compute dimension of intersection
    let d = form.dimension();
    let n = form.half_dimension();
    // Stack bases into matrices
    let mut m1 = DMatrix::zeros(d, n);
    for (j, v) in basis1.iter().enumerate() {
        for i in 0..d {
            m1[(i, j)] = v[i];
        }
    }
    let mut m2 = DMatrix::zeros(d, n);
    for (j, v) in basis2.iter().enumerate() {
        for i in 0..d {
            m2[(i, j)] = v[i];
        }
    }
    // Intersection = null space of [m1 | -m2]
    // For linear Lagrangians, count dimension of intersection
    let mut combined = DMatrix::zeros(d, 2 * n);
    combined.columns_range_mut(0..n).copy_from(&m1);
    for i in 0..d {
        for j in 0..n {
            combined[(i, n + j)] = -m2[(i, j)];
        }
    }
    let svd = combined.svd(true, true);
    let rank = svd.rank(1e-10);
    // Dimension of intersection = 2n - rank (kernel dimension)
    let intersection_dim = 2 * n - rank;
    // "Intersection number" for transverse case is |det(transition matrix)|
    // For simplicity return intersection dimension as the "number"
    if intersection_dim == 0 {
        1 // Transverse intersection: 1 point (generic)
    } else {
        intersection_dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_section_is_lagrangian() {
        let w = SymplecticForm::standard(2);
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
        let w = SymplecticForm::standard(2);
        let basis = vec![
            DVector::from_vec(vec![0.0, 0.0, 1.0, 0.0]),
            DVector::from_vec(vec![0.0, 0.0, 0.0, 1.0]),
        ];
        let check = verify_lagrangian(&w, &basis);
        assert!(check.is_lagrangian);
    }

    #[test]
    fn test_non_lagrangian_wrong_dim() {
        let w = SymplecticForm::standard(2);
        let basis = vec![DVector::from_vec(vec![1.0, 0.0, 0.0, 0.0])];
        let check = verify_lagrangian(&w, &basis);
        assert!(!check.is_lagrangian);
        assert!(!check.is_half_dimension);
    }

    #[test]
    fn test_non_isotropic() {
        let w = SymplecticForm::standard(1);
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
        let w = SymplecticForm::standard(2);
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
        let w = SymplecticForm::standard(1);
        let basis = vec![DVector::from_vec(vec![1.0, 0.0])];
        let check = verify_lagrangian(&w, &basis);
        assert!(check.is_lagrangian);
    }
}
