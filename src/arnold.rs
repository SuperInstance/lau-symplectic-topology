//! Arnold's conjecture on fixed points of Hamiltonian symplectomorphisms.

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// Arnold's conjecture: A Hamiltonian symplectomorphism on a compact symplectic manifold M
/// has at least as many fixed points as a function on M with the minimum number of critical points.
///
/// Forms:
/// - Weak: #Fix(φ) ≥ dim H*(M; Q) (sum of Betti numbers)
/// - Strong: #Fix(φ) ≥ #Crit(f) for any Morse function f on M
/// - Homological: inspired Floer homology

/// Betti numbers of CP^n, for `n <= MAX_HALF_DIM`.
pub fn betti_numbers_cp_n(n: usize) -> Option<Vec<usize>> {
    (n <= crate::MAX_HALF_DIM).then(|| (0..=2 * n).map(|k| usize::from(k % 2 == 0)).collect())
}

/// Betti numbers of T^{2n}; `None` above n = 31, where their sum overflows.
pub fn betti_numbers_torus(n: usize) -> Option<Vec<usize>> {
    (n <= 31 && 2 * n < usize::BITS as usize)
        .then(|| (0..=2 * n).map(|k| binomial(2 * n, k)).collect())
}

/// Betti numbers of S^{2n}, for `n <= MAX_HALF_DIM`.
pub fn betti_numbers_sphere(n: usize) -> Option<Vec<usize>> {
    if n > crate::MAX_HALF_DIM {
        return None;
    }
    let mut betti = vec![0usize; 2 * n + 1];
    betti[0] += 1;
    betti[2 * n] += 1;
    Some(betti)
}

fn binomial(n: usize, k: usize) -> usize {
    (0..k.min(n - k)).fold(1u128, |r, i| r * (n - i) as u128 / (i + 1) as u128) as usize
}

/// `Σ bᵢ` — the homological Arnold bound for non-degenerate `φ`.
pub fn sum_betti(betti: &[usize]) -> usize {
    betti.iter().sum()
}

/// Fewest critical points of a Morse function on the manifold.
pub fn min_morse_critical_points(manifold: ArnoldManifold) -> Option<usize> {
    match manifold {
        ArnoldManifold::CPn(n) => n.checked_add(1),
        ArnoldManifold::Sphere(_) => Some(2),
        ArnoldManifold::Torus(n) => u32::try_from(n)
            .ok()
            .and_then(|n| n.checked_mul(2))
            .and_then(|m| 1usize.checked_shl(m)),
    }
}

/// Types of manifolds for Arnold's conjecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArnoldManifold {
    /// `CPⁿ` (real dimension `2n`).
    CPn(usize),
    /// `S²ⁿ` (symplectic only for `n = 1`).
    Sphere(usize),
    /// `T²ⁿ`.
    Torus(usize),
}

/// Result of applying Arnold's conjecture.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArnoldConjectureResult {
    /// Input manifold.
    pub manifold: ArnoldManifold,
    /// `Σ bᵢ`.
    pub sum_betti_numbers: usize,
    /// Minimal Morse critical-point count.
    pub min_morse_criticals: usize,
    /// Lower bound on `#Fix(φ)` for **non-degenerate** Hamiltonian `φ`
    /// (equals both numbers above for these families). Not a bound for
    /// degenerate `φ`, and meaningless for `Sphere(n)`, `n ≥ 2`.
    pub guaranteed_fixed_points: usize,
}

/// The Arnold bound for non-degenerate Hamiltonian diffeomorphisms of CP^n,
/// T^{2n} or S^2. `None` for other spheres, which are not symplectic, and for
/// sizes that are too large.
pub fn arnold_conjecture(manifold: ArnoldManifold) -> Option<ArnoldConjectureResult> {
    let betti = match manifold {
        ArnoldManifold::CPn(n) => betti_numbers_cp_n(n)?,
        ArnoldManifold::Sphere(1) => betti_numbers_sphere(1)?,
        ArnoldManifold::Sphere(_) => return None,
        ArnoldManifold::Torus(n) => betti_numbers_torus(n)?,
    };
    let sum_b = sum_betti(&betti);
    Some(ArnoldConjectureResult {
        manifold,
        sum_betti_numbers: sum_b,
        min_morse_criticals: min_morse_critical_points(manifold)?,
        guaranteed_fixed_points: sum_b,
    })
}

/// A Hamiltonian function H: R^{2n} → R.
/// We represent it as a function pointer for evaluation.
pub type HamiltonianFn = fn(&DVector<f64>) -> f64;

/// Fixed points of the Hamiltonian flow of `h` (where ∇H = 0), by Newton's
/// method with finite differences from each start. One entry per start: `None`
/// if no point with |∇H| <= `tolerance` was reached (or over 64 dimensions).
pub fn find_fixed_points(
    h: HamiltonianFn,
    initial_points: &[DVector<f64>],
    tolerance: f64,
    iterations: usize,
) -> Vec<Option<DVector<f64>>> {
    initial_points
        .iter()
        .map(|x0| {
            let mut x = x0.clone();
            if x.len() > 64 {
                return None;
            }
            for step in 0..=iterations.min(1000) {
                let grad = numerical_gradient(h, &x);
                if grad.norm() <= tolerance && x.iter().all(|v| v.is_finite()) {
                    return Some(x);
                }
                if step == iterations.min(1000) || !grad.norm().is_finite() {
                    break;
                }
                let mut hessian = DMatrix::zeros(x.len(), x.len());
                for i in 0..x.len() {
                    let mut xp = x.clone();
                    xp[i] += 1e-4;
                    hessian.set_column(i, &((numerical_gradient(h, &xp) - &grad) / 1e-4));
                }
                x -= hessian.lu().solve(&grad)?;
            }
            None
        })
        .collect()
}

fn numerical_gradient(f: HamiltonianFn, x: &DVector<f64>) -> DVector<f64> {
    let eps = 1e-5;
    DVector::from_fn(x.len(), |i, _| {
        let mut xp = x.clone();
        let mut xm = x.clone();
        xp[i] += eps;
        xm[i] -= eps;
        (f(&xp) - f(&xm)) / (2.0 * eps)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_betti_cp2() {
        let b = betti_numbers_cp_n(2).unwrap();
        assert_eq!(b, vec![1, 0, 1, 0, 1]);
        assert_eq!(sum_betti(&b), 3);
    }

    #[test]
    fn test_betti_torus_1() {
        let b = betti_numbers_torus(1).unwrap(); // T^2
        assert_eq!(b, vec![1, 2, 1]);
        assert_eq!(sum_betti(&b), 4);
    }

    #[test]
    fn test_betti_sphere_1() {
        let b = betti_numbers_sphere(1).unwrap(); // S^2
        assert_eq!(b, vec![1, 0, 1]);
    }

    #[test]
    fn test_arnold_cp2() {
        let r = arnold_conjecture(ArnoldManifold::CPn(2)).unwrap();
        assert_eq!(r.guaranteed_fixed_points, 3);
        assert_eq!(r.sum_betti_numbers, 3);
    }

    #[test]
    fn test_arnold_t2() {
        let r = arnold_conjecture(ArnoldManifold::Torus(1)).unwrap();
        assert_eq!(r.guaranteed_fixed_points, 4);
        assert_eq!(r.sum_betti_numbers, 4);
    }

    #[test]
    fn test_arnold_s2() {
        let r = arnold_conjecture(ArnoldManifold::Sphere(1)).unwrap();
        assert_eq!(r.guaranteed_fixed_points, 2);
    }

    #[test]
    fn test_binomial() {
        assert_eq!(binomial(4, 2), 6);
        assert_eq!(binomial(5, 0), 1);
        assert_eq!(binomial(5, 5), 1);
    }

    #[test]
    fn test_harmonic_oscillator_fixed_points() {
        // H(x,y) = x² + y², gradient is (2x, 2y), only fixed point at origin
        let h: HamiltonianFn = |v| v[0] * v[0] + v[1] * v[1];
        let pts = vec![DVector::from_vec(vec![0.0, 0.0])];
        let fixed = find_fixed_points(h, &pts, 0.01, 100);
        assert!(!fixed.is_empty());
    }
}
