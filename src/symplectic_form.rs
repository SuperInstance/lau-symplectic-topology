//! Symplectic forms and basic manifold structure.

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// A linear symplectic form on `R²ⁿ`, stored as its `2n × 2n` matrix `Ω`
/// with `ω(u, v) = uᵀ Ω v`. Skew-symmetric and non-degenerate.
///
/// Coordinate convention of [`SymplecticForm::standard`]: **block** form
/// `(x₁, …, xₙ, y₁, …, yₙ)`, `Ω = [[0, I], [−I, 0]]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "RawForm")]
pub struct SymplecticForm {
    /// The 2n × 2n matrix representation of ω
    matrix: DMatrix<f64>,
    /// Dimension of the underlying manifold (2n)
    dimension: usize,
}

/// Largest half-dimension `n` of R^{2n} that is supported.
pub const MAX_HALF_DIM: usize = 1024;
const TOL: f64 = 1e-10;

#[derive(Deserialize)]
struct RawForm {
    matrix: DMatrix<f64>,
    dimension: usize,
}

impl TryFrom<RawForm> for SymplecticForm {
    type Error = &'static str;
    fn try_from(r: RawForm) -> Result<Self, Self::Error> {
        SymplecticForm::new(r.matrix)
            .filter(|f| f.dimension == r.dimension)
            .ok_or("not a symplectic form")
    }
}

/// Numerical rank relative to the largest singular value; `None` if it cannot be found.
pub(crate) fn rank(m: DMatrix<f64>) -> Option<usize> {
    if m.is_empty() {
        return Some(0);
    }
    if m.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let sv = m
        .try_svd(false, false, f64::EPSILON, 10_000)?
        .singular_values;
    let max = sv.iter().fold(0.0_f64, |a, &b| a.max(b));
    Some(sv.iter().filter(|&&x| x > TOL * max).count())
}

/// The same direction with largest entry 1, so that rank and isotropy tests do
/// not depend on how long a basis vector is. A zero vector is returned as is.
fn unit(v: &DVector<f64>) -> DVector<f64> {
    let max = v.amax();
    if max > 0.0 && max.is_finite() {
        v / max
    } else {
        v.clone()
    }
}

/// Vectors as matrix columns, each scaled by `unit`; `None` unless all have
/// length `d`.
pub(crate) fn columns(d: usize, basis: &[DVector<f64>]) -> Option<DMatrix<f64>> {
    if basis.iter().any(|v| v.len() != d) {
        return None;
    }
    let basis: Vec<DVector<f64>> = basis.iter().map(unit).collect();
    Some(DMatrix::from_fn(d, basis.len(), |i, j| basis[j][i]))
}

impl SymplecticForm {
    /// A skew-symmetric, non-degenerate matrix of even size up to 2048.
    pub fn new(matrix: DMatrix<f64>) -> Option<Self> {
        let n = matrix.nrows();
        if n != matrix.ncols() || !n.is_multiple_of(2) || n == 0 || n > 2 * MAX_HALF_DIM {
            return None;
        }
        let max = matrix.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
        let skew = &matrix.transpose() + &matrix;
        if !skew.iter().all(|&x| x.abs() <= TOL * max) {
            return None;
        }
        // Non-degeneracy, independent of the overall scale.
        if rank(matrix.clone())? != n {
            return None;
        }
        Some(Self {
            matrix,
            dimension: n,
        })
    }

    /// ω₀ on R^{2n}, for `1 <= n <= MAX_HALF_DIM`.
    pub fn standard(n: usize) -> Option<Self> {
        if n == 0 || n > MAX_HALF_DIM {
            return None;
        }
        let size = 2 * n;
        let mut m = DMatrix::<f64>::zeros(size, size);
        for i in 0..n {
            m[(i, n + i)] = 1.0;
            m[(n + i, i)] = -1.0;
        }
        Some(Self {
            matrix: m,
            dimension: size,
        })
    }

    /// Get the matrix representation.
    pub fn matrix(&self) -> &DMatrix<f64> {
        &self.matrix
    }

    /// Get the manifold dimension (2n).
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Half-dimension (n).
    pub fn half_dimension(&self) -> usize {
        self.dimension / 2
    }

    /// ω(u, v); NaN if a vector has the wrong length.
    pub fn apply(&self, u: &DVector<f64>, v: &DVector<f64>) -> f64 {
        if u.len() != self.dimension || v.len() != self.dimension {
            return f64::NAN;
        }
        u.dot(&(&self.matrix * v))
    }

    /// Whether ω vanishes on the span of the vectors. Wrong lengths and
    /// non-finite entries give `false`.
    pub fn is_isotropic(&self, basis: &[DVector<f64>]) -> bool {
        if basis
            .iter()
            .any(|v| v.len() != self.dimension || v.iter().any(|x| !x.is_finite()))
        {
            return false;
        }
        let scale = self.matrix.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
        let basis: Vec<DVector<f64>> = basis.iter().map(unit).collect();
        (0..basis.len()).all(|i| {
            (i..basis.len()).all(|j| {
                let tol = TOL * scale * basis[i].norm() * basis[j].norm();
                self.apply(&basis[i], &basis[j]).abs() <= tol
            })
        })
    }

    /// `n` linearly independent vectors spanning an isotropic subspace.
    pub fn is_lagrangian_subspace(&self, basis: &[DVector<f64>]) -> bool {
        let n = self.half_dimension();
        basis.len() == n
            && self.is_isotropic(basis)
            && columns(self.dimension, basis).and_then(rank) == Some(n)
    }

    /// A basis of the vectors ω-orthogonal to all of `basis`. `None` for wrong
    /// lengths or non-finite entries.
    pub fn symplectic_complement(&self, basis: &[DVector<f64>]) -> Option<Vec<DVector<f64>>> {
        let d = self.dimension;
        let pairing = columns(d, basis)?.transpose() * &self.matrix;
        if pairing.iter().any(|x| !x.is_finite()) {
            return None;
        }
        // Zero rows up to d x d or more, so the SVD returns every right vector.
        let a = pairing.resize_vertically(basis.len().max(d), 0.0);
        let svd = a.try_svd(false, true, f64::EPSILON, 10_000)?;
        let v_t = svd.v_t?;
        let max = svd.singular_values.iter().fold(0.0_f64, |a, &b| a.max(b));
        Some(
            (0..d)
                .filter(|&i| svd.singular_values[i] <= TOL * max)
                .map(|i| v_t.row(i).transpose())
                .collect(),
        )
    }
}

/// A label plus a constant (linear) symplectic form: `(R²ⁿ, ω)` only.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymplecticManifold {
    /// Name/label for the manifold
    pub name: String,
    /// The symplectic form
    pub form: SymplecticForm,
}

impl SymplecticManifold {
    /// Create a new symplectic manifold.
    pub fn new(name: impl Into<String>, form: SymplecticForm) -> Self {
        Self {
            name: name.into(),
            form,
        }
    }

    /// Standard (R^{2n}, ω₀).
    pub fn rn(n: usize) -> Option<Self> {
        let form = SymplecticForm::standard(n)?;
        Some(Self::new(format!("R^{}", 2 * n), form))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_standard_form_is_skew() {
        let w = SymplecticForm::standard(2).unwrap();
        let m = w.matrix();
        let skew = &m.transpose() + m;
        assert!(skew.iter().all(|&x| x.abs() < 1e-10));
    }

    #[test]
    fn test_standard_form_non_degenerate() {
        let w = SymplecticForm::standard(3).unwrap();
        assert!(w.matrix().determinant().abs() > 0.5);
    }

    #[test]
    fn test_standard_form_2d() {
        let w = SymplecticForm::standard(1).unwrap();
        assert_eq!(w.dimension(), 2);
        assert_eq!(w.half_dimension(), 1);
        let m = w.matrix();
        assert!((m[(0, 1)] - 1.0).abs() < 1e-10);
        assert!((m[(1, 0)] + 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_symplectic_apply() {
        let w = SymplecticForm::standard(1).unwrap();
        let u = DVector::from_vec(vec![1.0, 0.0]);
        let v = DVector::from_vec(vec![0.0, 1.0]);
        assert!((w.apply(&u, &v) - 1.0).abs() < 1e-10);
        assert!((w.apply(&v, &u) + 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_reject_non_skew() {
        let m = DMatrix::from_vec(2, 2, vec![1.0, 0.0, 0.0, 1.0]);
        assert!(SymplecticForm::new(m).is_none());
    }

    #[test]
    fn test_reject_odd_dimension() {
        let m = DMatrix::from_vec(3, 3, vec![0.0; 9]);
        assert!(SymplecticForm::new(m).is_none());
    }

    #[test]
    fn test_isotropic_x_axis_2d() {
        let w = SymplecticForm::standard(1).unwrap();
        let basis = vec![DVector::from_vec(vec![1.0, 0.0])];
        assert!(w.is_isotropic(&basis));
    }

    #[test]
    fn test_not_isotropic_xy_2d() {
        let w = SymplecticForm::standard(1).unwrap();
        let basis = vec![
            DVector::from_vec(vec![1.0, 0.0]),
            DVector::from_vec(vec![0.0, 1.0]),
        ];
        assert!(!w.is_isotropic(&basis));
    }
}
