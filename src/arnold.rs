//! Arnold's conjecture on fixed points of Hamiltonian symplectomorphisms.
//!
//! Arnold's conjecture: A Hamiltonian symplectomorphism on a compact symplectic manifold M
//! has at least as many fixed points as a function on M with the minimum number of critical points.
//!
//! Status (for closed symplectic `M` and **non-degenerate** Hamiltonian
//! diffeomorphisms `φ`): the homological bound `#Fix(φ) ≥ Σ bᵢ(M)` is a
//! theorem (Floer 1989 for monotone `M`; Fukaya–Ono, Liu–Tian 1998 in
//! general, rational coefficients). The "strong" bound by the minimal
//! number of Morse critical points is open in general; for the three
//! families here the two bounds coincide. For degenerate `φ` the known
//! bound is cup-length + 1 (Conley–Zehnder for tori: `2n + 1` on `T²ⁿ`;
//! Fortune–Weinstein: `n + 1` on `CPⁿ`), which this module does not
//! report.

use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// Betti numbers `b₀, …, b₂ₙ` of `CPⁿ`: 1 in even degrees, 0 in odd.
pub fn betti_numbers_cp_n(n: usize) -> Vec<usize> {
    // CP^n has Betti numbers 1, 0, 1, 0, ..., 1 in even dimensions 0,2,...,2n
    let mut betti = vec![0; 2 * n + 1];
    for k in (0..=2 * n).step_by(2) {
        betti[k] = 1;
    }
    betti
}

/// Betti numbers of `T²ⁿ`: `bₖ = C(2n, k)`, summing to `2²ⁿ`.
pub fn betti_numbers_torus(n: usize) -> Vec<usize> {
    // T^{2n} has Betti numbers = binomial coefficients C(2n, k)
    let mut betti = vec![0usize; 2 * n + 1];
    for (k, entry) in betti.iter_mut().enumerate().take(2 * n + 1) {
        *entry = binomial(2 * n, k);
    }
    betti
}

/// Betti numbers of `S²ⁿ`: `b₀ = b₂ₙ = 1`, others 0; `S⁰` gives `[2]`
/// (two points; earlier releases returned `[1]`). Note `S²ⁿ` carries a
/// symplectic form only for `n = 1`.
pub fn betti_numbers_sphere(n: usize) -> Vec<usize> {
    if n == 0 {
        return vec![2];
    }
    let mut betti = vec![0usize; 2 * n + 1];
    betti[0] = 1;
    betti[2 * n] = 1;
    betti
}

fn binomial(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    if k == 0 || k == n {
        return 1;
    }
    let k = k.min(n - k);
    let mut result = 1usize;
    for i in 0..k {
        result = result * (n - i) / (i + 1);
    }
    result
}

/// `Σ bᵢ` — the homological Arnold bound for non-degenerate `φ`.
pub fn sum_betti(betti: &[usize]) -> usize {
    betti.iter().sum()
}

/// Minimal number of critical points of a **Morse** function:
/// `CPⁿ`: `n + 1`; `S²ⁿ`: 2; `T²ⁿ`: `2²ⁿ` (each equals `Σ bᵢ`).
///
/// # Panics
/// `Torus(n)` with `2n ≥ 64` overflows the shift.
pub fn min_morse_critical_points(manifold: ArnoldManifold) -> usize {
    match manifold {
        ArnoldManifold::CPn(n) => n + 1,
        ArnoldManifold::Sphere(_n) => 2,
        ArnoldManifold::Torus(n) => 1 << (2 * n), // 2^{2n}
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

/// Betti sum, Morse count, and the non-degenerate fixed-point bound for
/// one of the three families.
pub fn arnold_conjecture(manifold: ArnoldManifold) -> ArnoldConjectureResult {
    let betti = match manifold {
        ArnoldManifold::CPn(n) => betti_numbers_cp_n(n),
        ArnoldManifold::Sphere(n) => betti_numbers_sphere(n),
        ArnoldManifold::Torus(n) => betti_numbers_torus(n),
    };
    let sum_b = sum_betti(&betti);
    let morse = min_morse_critical_points(manifold);
    ArnoldConjectureResult {
        manifold,
        sum_betti_numbers: sum_b,
        min_morse_criticals: morse,
        guaranteed_fixed_points: morse, // Strong form
    }
}

/// A Hamiltonian function H: R^{2n} → R.
/// We represent it as a function pointer for evaluation.
pub type HamiltonianFn = fn(&DVector<f64>) -> f64;

/// **Heuristic, teaching toy.** Flows each initial point for `iterations`
/// explicit-Euler steps of `ẋ = J∇H` (block convention, `J = [[0, I],
/// [−I, 0]]`, forward-difference gradient) and keeps the endpoint if
/// `|∇H| < 0.1` there. This finds near-critical points of `H` (which are
/// fixed points of every time-t map), not general fixed points of the
/// time-1 map. Explicit Euler is not symplectic and spirals outward.
pub fn find_fixed_points(
    h: HamiltonianFn,
    initial_points: &[DVector<f64>],
    dt: f64,
    iterations: usize,
) -> Vec<DVector<f64>> {
    let mut fixed = Vec::new();
    for x0 in initial_points {
        let mut x = x0.clone();
        for _ in 0..iterations {
            let grad = numerical_gradient(h, &x);
            // Hamiltonian flow: dx/dt = J∇H, J = [[0,I],[-I,0]]
            let n = x.len() / 2;
            let mut dx = DVector::zeros(x.len());
            for i in 0..n {
                dx[i] = grad[n + i];
                dx[n + i] = -grad[i];
            }
            x += dt * dx;
        }
        // Check if it's approximately a fixed point (period-1 orbit)
        let grad = numerical_gradient(h, &x);
        if grad.norm() < 0.1 {
            fixed.push(x);
        }
    }
    fixed
}

fn numerical_gradient(f: HamiltonianFn, x: &DVector<f64>) -> DVector<f64> {
    let eps = 1e-6;
    let fx = f(x);
    DVector::from_fn(x.len(), |i, _| {
        let mut xp = x.clone();
        xp[i] += eps;
        (f(&xp) - fx) / eps
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_betti_cp2() {
        let b = betti_numbers_cp_n(2);
        assert_eq!(b, vec![1, 0, 1, 0, 1]);
        assert_eq!(sum_betti(&b), 3);
    }

    #[test]
    fn test_betti_torus_1() {
        let b = betti_numbers_torus(1); // T^2
        assert_eq!(b, vec![1, 2, 1]);
        assert_eq!(sum_betti(&b), 4);
    }

    #[test]
    fn test_betti_sphere_1() {
        let b = betti_numbers_sphere(1); // S^2
        assert_eq!(b, vec![1, 0, 1]);
    }

    #[test]
    fn test_arnold_cp2() {
        let r = arnold_conjecture(ArnoldManifold::CPn(2));
        assert_eq!(r.guaranteed_fixed_points, 3);
        assert_eq!(r.sum_betti_numbers, 3);
    }

    #[test]
    fn test_arnold_t2() {
        let r = arnold_conjecture(ArnoldManifold::Torus(1));
        assert_eq!(r.guaranteed_fixed_points, 4);
        assert_eq!(r.sum_betti_numbers, 4);
    }

    #[test]
    fn test_arnold_s2() {
        let r = arnold_conjecture(ArnoldManifold::Sphere(1));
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
