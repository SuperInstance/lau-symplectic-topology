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

/// Outcome of an embedding check.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingResult {
    /// `true` iff an embedding is certified (see module docs).
    pub can_embed: bool,
    /// Gromov width of the source.
    pub source_capacity: f64,
    /// Gromov width of the target.
    pub target_capacity: f64,
    /// Human-readable justification; begins with `"certified:"`,
    /// `"obstructed:"` or `"undetermined:"`.
    pub reason: String,
}

/// `B²ⁿ(r₁) ↪ B²ⁿ(r₂)` iff `r₁ ≤ r₂` (inclusion if yes; Gromov width or
/// volume obstructs if no). Exact.
pub fn ball_into_ball(n: usize, r1: f64, r2: f64) -> EmbeddingResult {
    let c_source = SymplecticCapacity::ball_gromov_width(n, r1);
    let c_target = SymplecticCapacity::ball_gromov_width(n, r2);
    let can = r1 <= r2;
    EmbeddingResult {
        can_embed: can,
        source_capacity: c_source.value,
        target_capacity: c_target.value,
        reason: if can {
            format!(
                "certified: B^{}({}) ⊂ B^{}({}) by inclusion",
                2 * n,
                r1,
                2 * n,
                r2
            )
        } else {
            format!(
                "obstructed: Gromov width {} > {}",
                c_source.value, c_target.value
            )
        },
    }
}

/// `B²ⁿ(r) ↪ Z²ⁿ(R)` iff `r ≤ R` (inclusion if yes; Gromov's
/// non-squeezing theorem if no). Exact.
pub fn ball_into_cylinder(n: usize, r: f64, r_target: f64) -> EmbeddingResult {
    let c_ball = SymplecticCapacity::ball_gromov_width(n, r);
    let c_cyl = SymplecticCapacity::cylinder_gromov_width(n, r_target);
    let can = r <= r_target;
    EmbeddingResult {
        can_embed: can,
        source_capacity: c_ball.value,
        target_capacity: c_cyl.value,
        reason: if can {
            "certified: ball ⊂ cylinder by inclusion".into()
        } else {
            format!("obstructed: Gromov non-squeezing, r={} > R={}", r, r_target)
        },
    }
}

/// `E(r₁,…,rₙ) ↪ B(R)` (radii).
///
/// Certified iff `max rᵢ ≤ R` (inclusion). Obstructed iff `min rᵢ > R`
/// (Gromov width) or `Π rᵢ > Rⁿ` (volume). Otherwise **undetermined**: e.g.
/// in dimension 4, `E(1, 2)` (areas `π, 4π`) embeds in `B(R)` for every
/// `R > √2` (McDuff–Schlenk: the ellipsoid function has `c(4) = 2`), although
/// `max rᵢ = 2 > R` for `R < 2`; earlier releases reported such cases as
/// impossible.
pub fn ellipsoid_into_ball(semi_axes: &[f64], r_target: f64) -> EmbeddingResult {
    let n = semi_axes.len();
    let c_ell = SymplecticCapacity::ellipsoid_gromov_width(semi_axes);
    let c_ball = SymplecticCapacity::ball_gromov_width(n, r_target);
    let max_axis = semi_axes.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let min_axis = semi_axes.iter().cloned().fold(f64::INFINITY, f64::min);
    let vol_src: f64 = semi_axes.iter().product();
    let vol_tgt = r_target.powi(n as i32);
    let can = max_axis <= r_target;
    let reason = if can {
        "certified: ellipsoid ⊂ ball by inclusion".to_string()
    } else if min_axis > r_target {
        format!(
            "obstructed: Gromov width {} > {}",
            c_ell.value, c_ball.value
        )
    } else if vol_src > vol_tgt {
        "obstructed: volume of ellipsoid exceeds volume of ball".to_string()
    } else {
        "undetermined: necessary conditions hold, inclusion fails".to_string()
    };
    EmbeddingResult {
        can_embed: can,
        source_capacity: c_ell.value,
        target_capacity: c_ball.value,
        reason,
    }
}

/// `P(a₁,…,aₙ) ↪ P(b₁,…,bₙ)` (radii).
///
/// Certified iff, after sorting both, `aᵢ ≤ bᵢ` for every `i` (inclusion
/// up to permuting factors). Obstructed iff `min a > min b` (Gromov width)
/// or `Π aᵢ > Π bᵢ` (volume). Otherwise undetermined. Earlier releases
/// returned `can_embed = true` whenever `min a ≤ min b` — e.g. `P(1, 10)`
/// "fit" in `P(2, 2)` despite 25× the volume.
///
/// Mismatched lengths: never certified; reason `"undetermined"`.
pub fn polydisk_into_polydisk(a: &[f64], b: &[f64]) -> EmbeddingResult {
    let c_src = SymplecticCapacity::polydisk_gromov_width(a);
    let c_tgt = SymplecticCapacity::polydisk_gromov_width(b);
    let mut sa = a.to_vec();
    let mut sb = b.to_vec();
    sa.sort_by(f64::total_cmp);
    sb.sort_by(f64::total_cmp);
    let same_len = a.len() == b.len();
    let can = same_len && sa.iter().zip(&sb).all(|(x, y)| x <= y);
    let vol_a: f64 = a.iter().product();
    let vol_b: f64 = b.iter().product();
    let reason = if can {
        "certified: inclusion after permuting factors".to_string()
    } else if !same_len {
        "undetermined: dimensions differ".to_string()
    } else if c_src.value > c_tgt.value {
        "obstructed: Gromov width".to_string()
    } else if vol_a > vol_b {
        "obstructed: volume".to_string()
    } else {
        "undetermined: necessary conditions hold, inclusion fails".to_string()
    };
    EmbeddingResult {
        can_embed: can,
        source_capacity: c_src.value,
        target_capacity: c_tgt.value,
        reason,
    }
}

/// Gromov non-squeezing as a predicate: `ball_radius ≤ cylinder_radius`,
/// which is exactly when `B²ⁿ(r) ↪ Z²ⁿ(R)`.
pub fn non_squeezing_theorem(_n: usize, ball_radius: f64, cylinder_radius: f64) -> bool {
    ball_radius <= cylinder_radius
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ball_into_larger_ball() {
        let r = ball_into_ball(2, 1.0, 2.0);
        assert!(r.can_embed);
    }

    #[test]
    fn test_ball_into_smaller_ball() {
        let r = ball_into_ball(2, 2.0, 1.0);
        assert!(!r.can_embed);
    }

    #[test]
    fn test_ball_into_same_ball() {
        let r = ball_into_ball(1, 1.0, 1.0);
        assert!(r.can_embed);
    }

    #[test]
    fn test_non_squeezing_blocked() {
        let r = ball_into_cylinder(2, 2.0, 1.0);
        assert!(!r.can_embed);
    }

    #[test]
    fn test_non_squeezing_allowed() {
        let r = ball_into_cylinder(2, 1.0, 2.0);
        assert!(r.can_embed);
    }

    #[test]
    fn test_gromov_non_squeezing() {
        assert!(!non_squeezing_theorem(2, 1.5, 1.0));
        assert!(non_squeezing_theorem(2, 0.5, 1.0));
    }

    #[test]
    fn test_ellipsoid_into_ball_yes() {
        let r = ellipsoid_into_ball(&[1.0, 2.0], 2.0);
        assert!(r.can_embed);
    }

    #[test]
    fn test_ellipsoid_into_ball_no() {
        let r = ellipsoid_into_ball(&[1.0, 2.0], 1.5);
        assert!(!r.can_embed);
    }

    #[test]
    fn test_polydisk_embedding() {
        let r = polydisk_into_polydisk(&[1.0, 2.0], &[2.0, 3.0]);
        assert!(r.can_embed);
    }

    #[test]
    fn test_polydisk_no_embedding() {
        let r = polydisk_into_polydisk(&[1.0, 2.0], &[0.5, 3.0]);
        assert!(!r.can_embed);
    }
}
