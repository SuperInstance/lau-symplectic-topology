//! Invariants stated in the README, plus regression pins for corrected errors.
//!
//! Ported to the 0.2.0 API: the constructors and checks that can fail now
//! answer `None` (or `Some(false)`) instead of a plain value, so the
//! calls unwrap. The asserted numbers are unchanged; the two assertions
//! that the 0.2.0 contract genuinely contradicts are marked in place.

use lau_symplectic_topology::*;
use nalgebra::{DMatrix, DVector};
use std::f64::consts::PI;

fn v(xs: &[f64]) -> DVector<f64> {
    DVector::from_vec(xs.to_vec())
}

fn e(d: usize, i: usize) -> DVector<f64> {
    let mut x = DVector::zeros(d);
    x[i] = 1.0;
    x
}

// ---------- symplectic_form ----------

/// Regression: `symplectic_complement` indexed past the thin SVD and
/// panicked whenever 0 < k < 2n.
#[test]
fn complement_dimension_and_property() {
    let w = SymplecticForm::standard(2).unwrap();
    for k in 1..=4 {
        let basis: Vec<DVector<f64>> = (0..k).map(|i| e(4, i)).collect();
        let c = w.symplectic_complement(&basis).unwrap();
        assert_eq!(c.len(), 4 - k, "k={k}");
        for u in &basis {
            for x in &c {
                assert!(w.apply(u, x).abs() < 1e-12);
            }
        }
    }
    // A Lagrangian is its own complement: span{e0, e1}^ω = span{e0, e1}.
    let c = w.symplectic_complement(&[e(4, 0), e(4, 1)]).unwrap();
    for x in &c {
        assert!(x[2].abs() < 1e-12 && x[3].abs() < 1e-12);
    }
}

#[test]
fn standard_form_block_convention() {
    let w = SymplecticForm::standard(2).unwrap();
    assert_eq!(w.apply(&e(4, 0), &e(4, 2)), 1.0); // ω(x₁, y₁) = 1
    assert_eq!(w.apply(&e(4, 0), &e(4, 1)), 0.0); // ω(x₁, x₂) = 0
    assert!(SymplecticForm::new(DMatrix::identity(2, 2)).is_none());
}

// ---------- capacity ----------

/// Regression: Gromov widths of ellipsoids and polydisks were π·min r
/// (unsquared) instead of π·min r².
#[test]
fn widths_are_areas() {
    assert!(
        (SymplecticCapacity::ellipsoid_gromov_width(&[2.0, 3.0])
            .unwrap()
            .value
            - 4.0 * PI)
            .abs()
            < 1e-12
    );
    assert!(
        (SymplecticCapacity::polydisk_gromov_width(&[3.0, 2.0])
            .unwrap()
            .value
            - 4.0 * PI)
            .abs()
            < 1e-12
    );
    // A round ellipsoid is a ball.
    assert_eq!(
        SymplecticCapacity::ellipsoid_gromov_width(&[1.5, 1.5])
            .unwrap()
            .value,
        SymplecticCapacity::ball_gromov_width(2, 1.5).value
    );
}

/// Regression: c_k(E) was k·π·min r. Radii (1, √2) have areas π, 2π; the
/// Ekeland–Hofer sequence is π, 2π, 2π, 3π, 4π, 4π.
#[test]
fn ekeland_hofer_sequence() {
    let axes = [1.0, 2f64.sqrt()];
    let expect = [1.0, 2.0, 2.0, 3.0, 4.0, 4.0];
    for (k, want) in expect.iter().enumerate() {
        let got = SymplecticCapacity::ellipsoid_ekeland_hofer(&axes, k + 1)
            .unwrap()
            .value;
        assert!(
            (got - want * PI).abs() < 1e-9,
            "k={} got {}",
            k + 1,
            got / PI
        );
    }
    // CHANGED IN 0.2: the k-th Ekeland–Hofer capacity is only defined for
    // k >= 1; k = 0 is refused (None) rather than answered with 0.
    assert_eq!(SymplecticCapacity::ellipsoid_ekeland_hofer(&axes, 0), None);
    // Monotone in k.
    for k in 1..20 {
        let a = SymplecticCapacity::ellipsoid_ekeland_hofer(&[1.0, 1.3, 2.2], k)
            .unwrap()
            .value;
        let b = SymplecticCapacity::ellipsoid_ekeland_hofer(&[1.0, 1.3, 2.2], k + 1)
            .unwrap()
            .value;
        assert!(a <= b);
    }
}

// ---------- embedding ----------

/// Regression: P(1, 10) was reported to embed in P(2, 2) although its
/// volume is 25 times larger.
#[test]
fn polydisk_volume_obstruction() {
    let r = polydisk_into_polydisk(&[1.0, 10.0], &[2.0, 2.0]);
    assert_eq!(r.can_embed, Some(false));
    assert!(r.reason.contains("volume obstruction"));
    let ok = polydisk_into_polydisk(&[3.0, 1.0], &[1.0, 3.0]);
    assert_eq!(ok.can_embed, Some(true)); // inclusion after swapping factors
}

/// Regression: an ellipsoid whose largest axis exceeds R was reported as
/// impossible; E(1, 2) does embed in B(R) for R > √2 (McDuff–Schlenk).
#[test]
fn ellipsoid_into_ball_three_outcomes() {
    assert_eq!(ellipsoid_into_ball(&[1.0, 2.0], 2.0).can_embed, Some(true));
    let und = ellipsoid_into_ball(&[1.0, 2.0], 1.5);
    assert_eq!(und.can_embed, None);
    assert!(und.reason.starts_with("not decided"));
    let obs = ellipsoid_into_ball(&[1.0, 2.0], 0.9);
    assert_eq!(obs.can_embed, Some(false));
    assert!(obs.reason.contains("obstruction"));
}

#[test]
fn non_squeezing() {
    assert_eq!(ball_into_cylinder(3, 2.0, 1.0).can_embed, Some(false));
    assert_eq!(ball_into_cylinder(3, 1.0, 1.0).can_embed, Some(true));
    assert!(non_squeezing_theorem(5, 1.0, 1.0));
}

// ---------- lagrangian ----------

/// Regression: `lagrangian_angle` took a real determinant of a 2n × n
/// matrix and panicked on every valid input.
#[test]
fn lagrangian_angles() {
    let w = SymplecticForm::standard(2).unwrap();
    // zero section
    assert_eq!(lagrangian_angle(&w, &[e(4, 0), e(4, 1)]).unwrap(), 0.0);
    // fibre iR²: det(iI) = −1 → π
    assert!((lagrangian_angle(&w, &[e(4, 2), e(4, 3)]).unwrap() - PI).abs() < 1e-12);
    // graph of A = diag(1, √3): atan 1 + atan √3 = π/4 + π/3
    let a = DMatrix::from_diagonal(&v(&[1.0, 3f64.sqrt()]));
    let g = graph_lagrangian(&a).unwrap();
    assert!(verify_lagrangian(&w, &g).is_lagrangian);
    assert!((lagrangian_angle(&w, &g).unwrap() - (PI / 4.0 + PI / 3.0)).abs() < 1e-12);
    // CHANGED IN 0.2: a basis that is not Lagrangian has no angle at all,
    // so the answer is None rather than 0.
    assert_eq!(lagrangian_angle(&w, &[e(4, 0)]), None);
}

// ---------- moment_map ----------

/// Regression: `s1_rotation` stored weight 0 so μ ≡ 0.
#[test]
fn s1_rotation_moment_map() {
    let mu = MomentMap::s1_rotation();
    assert_eq!(mu.evaluate(&v(&[3.0, 4.0])).unwrap()[0], 12.5); // |z|²/2 = 25/2
}

/// Regression: `evaluate` paired (p[2i], p[2i+1]) although the crate's ω₀
/// pairs (xᵢ, yᵢ) = (p[i], p[n+i]).
#[test]
fn moment_map_block_convention() {
    let mu = MomentMap::torus_action(2, 1, vec![vec![1.0, 0.0]]);
    // y₁ = p[2] is the partner of x₁ = p[0]; weight on z₁ only.
    assert_eq!(mu.evaluate(&v(&[0.0, 0.0, 2.0, 0.0])).unwrap()[0], 2.0);
    assert_eq!(mu.evaluate(&v(&[0.0, 2.0, 0.0, 0.0])).unwrap()[0], 0.0);
}

// ---------- floer ----------

/// Regression: `compute_homology` subtracted unchecked and overflowed when
/// ∂∘∂ ≠ 0.
#[test]
fn non_complex_is_detected() {
    let mut f = FloerComplex::new();
    let a = f.add_critical_point(vec![], 0.0, 2);
    let b = f.add_critical_point(vec![], 0.0, 1);
    let c = f.add_critical_point(vec![], 0.0, 0);
    f.add_trajectory(a, b, 1.0);
    f.add_trajectory(b, c, 1.0);
    // CHANGED IN 0.2: there is no separate "is a chain complex" flag and no
    // separate saturating rank; compute_homology answers None when
    // ∂∘∂ ≠ 0, and that is the whole verdict.
    assert_eq!(f.compute_homology(1), None);
}

/// Morse-style complex of the circle's height function: two generators
/// cancelled twice (Z/2) — H₀ = H₁ = Z/2.
#[test]
fn circle_homology() {
    let mut f = FloerComplex::new();
    let max = f.add_critical_point(vec![], 1.0, 1);
    let min = f.add_critical_point(vec![], 0.0, 0);
    f.add_trajectory(max, min, 1.0);
    f.add_trajectory(max, min, 1.0);
    assert_eq!(f.compute_homology(0), Some(1));
    assert_eq!(f.compute_homology(1), Some(1));
    assert_eq!(f.total_rank(), Some(2));
}

#[test]
fn harmonic_toy_total_rank() {
    assert_eq!(
        harmonic_oscillator_complex(2, 3).unwrap().total_rank(),
        Some(8)
    );
}

// ---------- arnold / reduction ----------

#[test]
fn arnold_bounds_equal_betti_sums() {
    for n in 1..=5 {
        for m in [
            ArnoldManifold::CPn(n),
            ArnoldManifold::Torus(n),
            ArnoldManifold::Sphere(n),
        ] {
            // CHANGED IN 0.2: only S² among the spheres carries a symplectic
            // form, so the others are not decided at all (None).
            let r = match arnold_conjecture(m) {
                Some(r) => r,
                None => {
                    assert!(matches!(m, ArnoldManifold::Sphere(k) if k != 1));
                    continue;
                }
            };
            assert_eq!(r.sum_betti_numbers, r.min_morse_criticals);
            assert_eq!(r.guaranteed_fixed_points, r.sum_betti_numbers);
        }
    }
    assert_eq!(
        arnold_conjecture(ArnoldManifold::Torus(2))
            .unwrap()
            .guaranteed_fixed_points,
        16
    );
    // Regression: S⁰ is two points.
    assert_eq!(betti_numbers_sphere(0).unwrap(), vec![2]);
}

/// Regression: these overflowed (`usize` subtraction) when 2·dim G > dim M.
#[test]
fn reduction_never_panics() {
    let r = marsden_weinstein_reduce(2, 3, "too big");
    assert!(!r.valid);
    assert_eq!(r.reduced_dim, 0);
    assert!(!verify_reduction_dimension(2, 5));
    assert!(!reduce_to_cp_n(0).valid);
    assert!(reduce_symplectic_form(&SymplecticForm::standard(1).unwrap(), 4).is_none());
    assert_eq!(marsden_weinstein_reduce(6, 1, "C^3 // S^1").reduced_dim, 4);
}
