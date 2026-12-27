//! Closed-form symplectic capacities of balls, cylinders, ellipsoids and
//! polydisks.
//!
//! **Size convention (radii).** `B²ⁿ(r) = {|z| ≤ r}`, `Z²ⁿ(r) = {|z₁| ≤ r}`,
//! ellipsoid `E(r₁,…,rₙ) = {Σ |zᵢ|²/rᵢ² ≤ 1}`, polydisk
//! `P(r₁,…,rₙ) = Π {|zᵢ| ≤ rᵢ}`, all in `Cⁿ = R²ⁿ`. Capacities are areas:
//! `c(B(r)) = c(Z(r)) = πr²`.

use crate::SymplecticForm;
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// A symplectic capacity is a map c from symplectic manifolds to [0, ∞] satisfying:
/// 1. Monotonicity: if (M₁,ω₁) symplectically embeds into (M₂,ω₂), then c(M₁) ≤ c(M₂)
/// 2. Conformality: c(M, λω) = |λ| c(M, ω)
/// 3. Normalization: c(B²ⁿ(r)) = c(Z²ⁿ(r)) = π r²
///    where B²ⁿ(r) is the ball and Z²ⁿ(r) is the cylinder of radius r.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SymplecticCapacity {
    /// The capacity value
    pub value: f64,
    /// Which capacity was computed
    pub kind: CapacityKind,
}

/// Types of symplectic capacities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapacityKind {
    /// Gromov width: sup { π r² | B(r) symplectically embeds into M }
    GromovWidth,
    /// Ekeland-Hofer capacity (via spectral methods)
    EkelandHofer,
    /// Hofer-Zehnder capacity
    HoferZehnder,
}

impl SymplecticCapacity {
    /// Gromov width of `B²ⁿ(r)`: `πr²` (independent of `n`).
    pub fn ball_gromov_width(n: usize, r: f64) -> Self {
        let _ = n;
        Self {
            value: std::f64::consts::PI * r * r,
            kind: CapacityKind::GromovWidth,
        }
    }

    /// Gromov width of `Z²ⁿ(r) = B²(r) × R²ⁿ⁻²`: `πr²` (Gromov
    /// non-squeezing).
    pub fn cylinder_gromov_width(n: usize, r: f64) -> Self {
        let _ = n;
        Self {
            value: std::f64::consts::PI * r * r,
            kind: CapacityKind::GromovWidth,
        }
    }

    /// First Ekeland–Hofer capacity of `B(r)`: `πr²`.
    pub fn ball_ekeland_hofer(r: f64) -> Self {
        Self {
            value: std::f64::consts::PI * r * r,
            kind: CapacityKind::EkelandHofer,
        }
    }

    /// First Ekeland–Hofer capacity of `Z(r)`: `πr²`.
    pub fn cylinder_ekeland_hofer(r: f64) -> Self {
        Self {
            value: std::f64::consts::PI * r * r,
            kind: CapacityKind::EkelandHofer,
        }
    }

    /// Hofer–Zehnder capacity of `B(r)`: `πr²`.
    pub fn ball_hofer_zehnder(r: f64) -> Self {
        Self {
            value: std::f64::consts::PI * r * r,
            kind: CapacityKind::HoferZehnder,
        }
    }

    /// k-th Ekeland–Hofer capacity of `E(r₁,…,rₙ)` (radii): the k-th
    /// smallest element, counted with multiplicity, of
    /// `{ m·πrᵢ² : m = 1, 2, …; i = 1..n }`.
    ///
    /// E.g. radii `(1, √2)`: areas `π, 2π`; the sequence is
    /// `π, 2π, 2π, 3π, 4π, 4π, …`. Earlier releases returned `k·π·min(rᵢ)`
    /// (wrong for `k ≥ 2` whenever another axis is smaller than `k·min`,
    /// and not squared). `k = 0` → 0; empty `semi_axes` → `+∞`.
    pub fn ellipsoid_ekeland_hofer(semi_axes: &[f64], k: usize) -> Self {
        let pi = std::f64::consts::PI;
        let value = if k == 0 {
            0.0
        } else if semi_axes.is_empty() {
            f64::INFINITY
        } else {
            let mut vals: Vec<f64> = semi_axes
                .iter()
                .flat_map(|r| (1..=k).map(move |m| m as f64 * pi * r * r))
                .collect();
            vals.sort_by(f64::total_cmp);
            vals[k - 1]
        };
        Self {
            value,
            kind: CapacityKind::EkelandHofer,
        }
    }

    /// Gromov width of `E(r₁,…,rₙ)` (radii): `π·min rᵢ²`. Earlier releases
    /// returned `π·min rᵢ` (unsquared). Empty → `+∞`.
    pub fn ellipsoid_gromov_width(semi_axes: &[f64]) -> Self {
        let min_r = semi_axes.iter().cloned().fold(f64::INFINITY, f64::min);
        Self {
            value: std::f64::consts::PI * min_r * min_r,
            kind: CapacityKind::GromovWidth,
        }
    }

    /// `c_source ≤ c_target + 1e-10` — the inequality monotonicity requires
    /// when the source embeds in the target. Compares two numbers only.
    pub fn check_monotonicity(
        c_source: &SymplecticCapacity,
        c_target: &SymplecticCapacity,
    ) -> bool {
        c_source.value <= c_target.value + 1e-10
    }

    /// Returns `|λ|·c` — the value conformality predicts for `(M, λω)`.
    pub fn check_conformality(capacity: &SymplecticCapacity, lambda: f64) -> f64 {
        lambda.abs() * capacity.value
    }

    /// Gromov width of `P(r₁,…,rₙ)` (radii): `π·min rᵢ²`. Earlier releases
    /// returned `π·min rᵢ` (unsquared). Empty → `+∞`.
    pub fn polydisk_gromov_width(radii: &[f64]) -> Self {
        let min_r = radii.iter().cloned().fold(f64::INFINITY, f64::min);
        Self {
            value: std::f64::consts::PI * min_r * min_r,
            kind: CapacityKind::GromovWidth,
        }
    }
}

/// **Heuristic, not the Gromov width.** Largest `πr²`, `r² ∈ {1/g, 2/g,
/// …, 1}` (`g = grid_res`), such that `2g` equally spaced points of the
/// circle of radius `r` in the `(x₀, x₁)` coordinate plane all satisfy
/// `contains_point`. Only one 2-plane is probed, so the result is an upper
/// bound on the largest centred round ball, capped at `π`. Returns 0.0 if
/// even `r² = 1/g` fails.
///
/// # Panics
/// If `form.dimension() < 2` (impossible for a validated form).
pub fn compute_gromov_width_grid<F>(
    form: &SymplecticForm,
    contains_point: &F,
    grid_res: usize,
) -> f64
where
    F: Fn(&DVector<f64>) -> bool,
{
    let _n = form.half_dimension();
    let dim = form.dimension();
    let mut max_r_sq = 0.0;

    // Try embedding balls of increasing radius
    for k in 1..=grid_res {
        let r_sq = (k as f64) / (grid_res as f64);
        let r = r_sq.sqrt();
        // Check if a ball of radius r centered at origin fits
        let mut fits = true;
        let samples = grid_res * 2;
        for i in 0..samples {
            let theta = 2.0 * std::f64::consts::PI * (i as f64) / (samples as f64);
            let mut point = DVector::zeros(dim);
            point[0] = r * theta.cos();
            point[1] = r * theta.sin();
            if !contains_point(&point) {
                fits = false;
                break;
            }
        }
        if fits {
            max_r_sq = std::f64::consts::PI * r_sq;
        }
    }
    max_r_sq
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ball_gromov_width_2d() {
        let c = SymplecticCapacity::ball_gromov_width(1, 1.0);
        assert!((c.value - std::f64::consts::PI).abs() < 1e-10);
    }

    #[test]
    fn test_ball_gromov_width_r2() {
        let c = SymplecticCapacity::ball_gromov_width(2, 2.0);
        assert!((c.value - 4.0 * std::f64::consts::PI).abs() < 1e-10);
    }

    #[test]
    fn test_cylinder_capacity() {
        let c = SymplecticCapacity::cylinder_gromov_width(2, 3.0);
        assert!((c.value - 9.0 * std::f64::consts::PI).abs() < 1e-10);
    }

    #[test]
    fn test_normalization_ball_eq_cylinder() {
        let cb = SymplecticCapacity::ball_gromov_width(3, 1.0);
        let cc = SymplecticCapacity::cylinder_gromov_width(3, 1.0);
        assert!((cb.value - cc.value).abs() < 1e-10);
    }

    #[test]
    fn test_monotonicity() {
        let c1 = SymplecticCapacity::ball_gromov_width(2, 1.0);
        let c2 = SymplecticCapacity::ball_gromov_width(2, 2.0);
        assert!(SymplecticCapacity::check_monotonicity(&c1, &c2));
        assert!(!SymplecticCapacity::check_monotonicity(&c2, &c1));
    }

    #[test]
    fn test_conformality() {
        let c = SymplecticCapacity::ball_gromov_width(1, 1.0);
        let scaled = SymplecticCapacity::check_conformality(&c, 2.0);
        assert!((scaled - 2.0 * std::f64::consts::PI).abs() < 1e-10);
    }

    #[test]
    fn test_ellipsoid_capacity() {
        let c = SymplecticCapacity::ellipsoid_ekeland_hofer(&[1.0, 2.0, 3.0], 1);
        assert!((c.value - std::f64::consts::PI).abs() < 1e-10);
    }

    #[test]
    fn test_ellipsoid_gromov_width() {
        // radii (2, 3): width π·2² = 4π (earlier releases expected 2π)
        let c = SymplecticCapacity::ellipsoid_gromov_width(&[2.0, 3.0]);
        assert!((c.value - 4.0 * std::f64::consts::PI).abs() < 1e-10);
    }

    #[test]
    fn test_polydisk_gromov_width() {
        let c = SymplecticCapacity::polydisk_gromov_width(&[1.0, 2.0, 3.0]);
        assert!((c.value - std::f64::consts::PI).abs() < 1e-10);
    }

    #[test]
    fn test_ekeland_hofer_kth() {
        let c1 = SymplecticCapacity::ellipsoid_ekeland_hofer(&[1.0, 3.0], 1);
        let c2 = SymplecticCapacity::ellipsoid_ekeland_hofer(&[1.0, 3.0], 2);
        assert!((c2.value - 2.0 * c1.value).abs() < 1e-10);
    }

    #[test]
    fn test_hofer_zehnder_ball() {
        let c = SymplecticCapacity::ball_hofer_zehnder(1.0);
        assert!((c.value - std::f64::consts::PI).abs() < 1e-10);
    }
}
