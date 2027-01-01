//! Symplectic embedding problems decided by inclusion (sufficient) and
//! capacity / volume obstructions (necessary).
//!
//! **Reading [`EmbeddingResult::can_embed`].** `true` means an embedding
//! is *certified* (here always by inclusion, or by Gromov non-squeezing for
//! ball → cylinder). `false` means "not certified"; [`EmbeddingResult::reason`]
//! then says whether an obstruction *proves* impossibility or the question
//! is undetermined by these tests. Sizes are radii (see
//! [`crate::capacity`]).

use crate::capacity::SymplecticCapacity;
use serde::{Deserialize, Serialize};

/// `true` iff every radius is finite and strictly positive.
fn radii_ok(radii: &[f64]) -> bool {
    !radii.is_empty() && radii.iter().all(|r| r.is_finite() && *r > 0.0)
}

fn result(can_embed: Option<bool>, source: f64, target: f64, reason: String) -> EmbeddingResult {
    EmbeddingResult {
        can_embed,
        source_capacity: source,
        target_capacity: target,
        reason,
    }
}

/// Result of a symplectic embedding check.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingResult {
    /// Whether the embedding exists
    /// `None`: not decided by these tests, or invalid input.
    pub can_embed: Option<bool>,
    /// The Gromov width of the source
    pub source_capacity: f64,
    /// Gromov width of the target.
    pub target_capacity: f64,
    /// Human-readable justification: `"inclusion"`,
    /// `"Gromov width obstruction"`, `"volume obstruction"`,
    /// `"not decided by inclusion, Gromov width or volume"` or
    /// `"invalid input"`.
    pub reason: String,
}

/// A ball B^{2n}(r1) embeds in B^{2n}(r2) exactly when r1 <= r2.
pub fn ball_into_ball(n: usize, r1: f64, r2: f64) -> EmbeddingResult {
    let c_source = SymplecticCapacity::ball_gromov_width(n, r1).value;
    let c_target = SymplecticCapacity::ball_gromov_width(n, r2).value;
    let can = (n > 0 && radii_ok(&[r1, r2])).then_some(r1 <= r2);
    let reason = match can {
        Some(true) => "inclusion".into(),
        Some(false) => format!("Gromov width {c_source} > target capacity {c_target}"),
        None => "invalid input".into(),
    };
    result(can, c_source, c_target, reason)
}

/// Gromov non-squeezing: B^{2n}(r) embeds in Z^{2n}(R) exactly when r <= R.
#[allow(non_snake_case)]
pub fn ball_into_cylinder(n: usize, r: f64, R: f64) -> EmbeddingResult {
    let c_ball = SymplecticCapacity::ball_gromov_width(n, r).value;
    let c_cyl = SymplecticCapacity::cylinder_gromov_width(n, R).value;
    let can = (n > 0 && radii_ok(&[r, R])).then_some(r <= R);
    let reason = match can {
        Some(true) => "inclusion".into(),
        Some(false) => format!("Gromov non-squeezing: r={r} > R={R}"),
        None => "invalid input".into(),
    };
    result(can, c_ball, c_cyl, reason)
}

/// Yes if the ellipsoid lies in the ball; no by Gromov width or volume;
/// otherwise not decided here (some long ellipsoids do embed).
#[allow(non_snake_case)]
pub fn ellipsoid_into_ball(semi_axes: &[f64], R: f64) -> EmbeddingResult {
    let c_ball = SymplecticCapacity::ball_gromov_width(semi_axes.len(), R).value;
    let c_ell = SymplecticCapacity::ellipsoid_gromov_width(semi_axes).map(|c| c.value);
    let (Some(c_ell), true) = (c_ell, radii_ok(&[R])) else {
        return result(None, f64::NAN, c_ball, "invalid input".into());
    };
    let (can, reason) = if semi_axes.iter().all(|&a| a <= R) {
        (Some(true), "inclusion")
    } else if semi_axes.iter().all(|&a| a > R) || c_ell > c_ball {
        (Some(false), "Gromov width obstruction")
    } else if semi_axes.iter().map(|&a| (a / R).ln()).sum::<f64>() > 1e-12 {
        (Some(false), "volume obstruction")
    } else {
        (None, "not decided by inclusion, Gromov width or volume")
    };
    result(can, c_ell, c_ball, reason.into())
}

/// Yes if the sorted radii fit one by one; no by Gromov width or volume;
/// otherwise not decided here.
pub fn polydisk_into_polydisk(a: &[f64], b: &[f64]) -> EmbeddingResult {
    let width = |r| SymplecticCapacity::polydisk_gromov_width(r).map(|c| c.value);
    let (Some(src), Some(tgt), true) = (width(a), width(b), a.len() == b.len()) else {
        return result(None, f64::NAN, f64::NAN, "invalid input".into());
    };
    let sorted = |r: &[f64]| {
        let mut v = r.to_vec();
        v.sort_by(f64::total_cmp);
        v
    };
    let (can, reason) = if sorted(a).iter().zip(sorted(b)).all(|(x, y)| *x <= y) {
        (Some(true), "inclusion")
    } else if src > tgt {
        (Some(false), "Gromov width obstruction")
    } else if a.iter().zip(b).map(|(x, y)| x.ln() - y.ln()).sum::<f64>() > 1e-12 {
        (Some(false), "volume obstruction")
    } else {
        (None, "not decided by inclusion, Gromov width or volume")
    };
    result(can, src, tgt, reason.into())
}

/// Whether a ball fits in a cylinder; false for invalid radii.
pub fn non_squeezing_theorem(n: usize, ball_radius: f64, cylinder_radius: f64) -> bool {
    ball_into_cylinder(n, ball_radius, cylinder_radius).can_embed == Some(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ball_into_larger_ball() {
        let r = ball_into_ball(2, 1.0, 2.0);
        assert_eq!(r.can_embed, Some(true));
    }

    #[test]
    fn test_ball_into_smaller_ball() {
        let r = ball_into_ball(2, 2.0, 1.0);
        assert_eq!(r.can_embed, Some(false));
    }

    #[test]
    fn test_ball_into_same_ball() {
        let r = ball_into_ball(1, 1.0, 1.0);
        assert_eq!(r.can_embed, Some(true));
    }

    #[test]
    fn test_non_squeezing_blocked() {
        let r = ball_into_cylinder(2, 2.0, 1.0);
        assert_eq!(r.can_embed, Some(false));
    }

    #[test]
    fn test_non_squeezing_allowed() {
        let r = ball_into_cylinder(2, 1.0, 2.0);
        assert_eq!(r.can_embed, Some(true));
    }

    #[test]
    fn test_gromov_non_squeezing() {
        assert!(!non_squeezing_theorem(2, 1.5, 1.0));
        assert!(non_squeezing_theorem(2, 0.5, 1.0));
    }

    #[test]
    fn test_ellipsoid_into_ball_yes() {
        let r = ellipsoid_into_ball(&[1.0, 2.0], 2.0);
        assert_eq!(r.can_embed, Some(true));
    }

    #[test]
    fn test_ellipsoid_into_ball_not_decided() {
        // E(1, 4) in areas embeds in B(2), so "no" would be false (McDuff-Schlenk).
        let r = ellipsoid_into_ball(&[1.0, 2.0], 1.5);
        assert_eq!(r.can_embed, None);
    }

    #[test]
    fn test_polydisk_embedding() {
        let r = polydisk_into_polydisk(&[1.0, 2.0], &[2.0, 3.0]);
        assert_eq!(r.can_embed, Some(true));
    }

    #[test]
    fn test_polydisk_no_embedding() {
        let r = polydisk_into_polydisk(&[1.0, 2.0], &[0.5, 3.0]);
        assert_eq!(r.can_embed, Some(false));
    }
}
