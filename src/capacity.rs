//! Closed-form symplectic capacities of balls, cylinders, ellipsoids and
//! polydisks.
//!
//! **Size convention (radii).** `B²ⁿ(r) = {|z| ≤ r}`, `Z²ⁿ(r) = {|z₁| ≤ r}`,
//! ellipsoid `E(r₁,…,rₙ) = {Σ |zᵢ|²/rᵢ² ≤ 1}`, polydisk
//! `P(r₁,…,rₙ) = Π {|zᵢ| ≤ rᵢ}`, all in `Cⁿ = R²ⁿ`. Capacities are areas:
//! `c(B(r)) = c(Z(r)) = πr²`.

use serde::{Deserialize, Serialize};

/// A symplectic capacity is a map c from symplectic manifolds to [0, ∞] satisfying:
/// 1. Monotonicity: if (M₁,ω₁) symplectically embeds into (M₂,ω₂), then c(M₁) ≤ c(M₂)
/// 2. Conformality: c(M, λω) = |λ| c(M, ω)
/// 3. Normalization: c(B²ⁿ(r)) = c(Z²ⁿ(r)) = π r²
/// where B²ⁿ(r) is the ball and Z²ⁿ(r) is the cylinder of radius r.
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

/// π r², or NaN for a negative or non-finite radius.
fn disc_area(r: f64) -> f64 {
    if r.is_finite() && r >= 0.0 {
        std::f64::consts::PI * r * r
    } else {
        f64::NAN
    }
}

fn smallest(radii: &[f64]) -> Option<f64> {
    if radii.is_empty() || radii.iter().any(|r| !r.is_finite() || *r <= 0.0) {
        return None;
    }
    radii.iter().copied().reduce(f64::min)
}

/// Largest Ekeland-Hofer index that is computed.
pub const MAX_EH_INDEX: usize = 100_000;

impl SymplecticCapacity {
    /// Gromov width of `B²ⁿ(r)`: `πr²` (independent of `n`).
    pub fn ball_gromov_width(n: usize, r: f64) -> Self {
        let _ = n;
        Self {
            value: disc_area(r),
            kind: CapacityKind::GromovWidth,
        }
    }

    /// Gromov width of `Z²ⁿ(r) = B²(r) × R²ⁿ⁻²`: `πr²` (Gromov
    /// non-squeezing).
    pub fn cylinder_gromov_width(n: usize, r: f64) -> Self {
        let _ = n;
        Self {
            value: disc_area(r),
            kind: CapacityKind::GromovWidth,
        }
    }

    /// First Ekeland–Hofer capacity of `B(r)`: `πr²`.
    pub fn ball_ekeland_hofer(r: f64) -> Self {
        Self {
            value: disc_area(r),
            kind: CapacityKind::EkelandHofer,
        }
    }

    /// First Ekeland–Hofer capacity of `Z(r)`: `πr²`.
    pub fn cylinder_ekeland_hofer(r: f64) -> Self {
        Self {
            value: disc_area(r),
            kind: CapacityKind::EkelandHofer,
        }
    }

    /// Hofer–Zehnder capacity of `B(r)`: `πr²`.
    pub fn ball_hofer_zehnder(r: f64) -> Self {
        Self {
            value: disc_area(r),
            kind: CapacityKind::HoferZehnder,
        }
    }

    /// The k-th Ekeland-Hofer capacity of the ellipsoid with these semi-axes: the
    /// k-th smallest of the numbers m·π·aᵢ² (m ≥ 1), counted with repetition.
    pub fn ellipsoid_ekeland_hofer(semi_axes: &[f64], k: usize) -> Option<Self> {
        smallest(semi_axes)?;
        if k == 0 || k > MAX_EH_INDEX || semi_axes.len() > crate::MAX_HALF_DIM {
            return None;
        }
        let areas: Vec<f64> = semi_axes.iter().map(|&a| disc_area(a)).collect();
        let mut next = areas.clone();
        let mut value = 0.0;
        for _ in 0..k {
            let mut best = 0;
            for i in 1..next.len() {
                if next[i] < next[best] {
                    best = i;
                }
            }
            value = next[best];
            next[best] += areas[best];
        }
        value.is_finite().then_some(Self {
            value,
            kind: CapacityKind::EkelandHofer,
        })
    }

    /// π·(smallest semi-axis)².
    pub fn ellipsoid_gromov_width(semi_axes: &[f64]) -> Option<Self> {
        Some(Self {
            value: disc_area(smallest(semi_axes)?),
            kind: CapacityKind::GromovWidth,
        })
    }

    /// Check monotonicity property: if c₁ embeds into c₂, capacity must not decrease.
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

    /// π·(smallest radius)².
    pub fn polydisk_gromov_width(radii: &[f64]) -> Option<Self> {
        Some(Self {
            value: disc_area(smallest(radii)?),
            kind: CapacityKind::GromovWidth,
        })
    }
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
        let c = SymplecticCapacity::ellipsoid_ekeland_hofer(&[1.0, 2.0, 3.0], 1).unwrap();
        assert!((c.value - std::f64::consts::PI).abs() < 1e-10);
    }

    #[test]
    fn test_ellipsoid_gromov_width() {
        let c = SymplecticCapacity::ellipsoid_gromov_width(&[2.0, 3.0]).unwrap();
        assert!((c.value - 4.0 * std::f64::consts::PI).abs() < 1e-10);
    }

    #[test]
    fn test_polydisk_gromov_width() {
        let c = SymplecticCapacity::polydisk_gromov_width(&[1.0, 2.0, 3.0]).unwrap();
        assert!((c.value - std::f64::consts::PI).abs() < 1e-10);
    }

    #[test]
    fn test_ekeland_hofer_kth() {
        let c1 = SymplecticCapacity::ellipsoid_ekeland_hofer(&[1.0, 3.0], 1).unwrap();
        let c2 = SymplecticCapacity::ellipsoid_ekeland_hofer(&[1.0, 3.0], 2).unwrap();
        assert!((c2.value - 2.0 * c1.value).abs() < 1e-10);
    }

    #[test]
    fn test_hofer_zehnder_ball() {
        let c = SymplecticCapacity::ball_hofer_zehnder(1.0);
        assert!((c.value - std::f64::consts::PI).abs() < 1e-10);
    }
}
