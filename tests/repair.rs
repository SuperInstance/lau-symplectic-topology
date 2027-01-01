use lau_symplectic_topology::*;
use nalgebra::{DMatrix, DVector};
use std::f64::consts::PI;

fn v(x: &[f64]) -> DVector<f64> {
    DVector::from_row_slice(x)
}

#[test]
fn widths_scale_with_area() {
    let e = SymplecticCapacity::ellipsoid_gromov_width(&[2.0, 2.0]).unwrap();
    assert_eq!(e.value, SymplecticCapacity::ball_gromov_width(2, 2.0).value);
    let p = SymplecticCapacity::polydisk_gromov_width(&[3.0, 5.0]).unwrap();
    assert!((p.value - 9.0 * PI).abs() < 1e-9);
    assert!(SymplecticCapacity::ellipsoid_gromov_width(&[]).is_none());
}

#[test]
fn ekeland_hofer_matches_sorted_multiples() {
    let axes = [1.0, 1.3, 2.1];
    let mut all: Vec<f64> = axes
        .iter()
        .flat_map(|a: &f64| (1..60).map(move |m| m as f64 * PI * a * a))
        .collect();
    all.sort_by(f64::total_cmp);
    for k in 1..40 {
        let c = SymplecticCapacity::ellipsoid_ekeland_hofer(&axes, k).unwrap();
        assert!((c.value - all[k - 1]).abs() < 1e-9, "k = {k}");
    }
}

#[test]
fn complement_has_the_right_dimension_and_pairs_to_zero() {
    let w = SymplecticForm::standard(2).unwrap();
    let b = [v(&[1.0, 2.0, 0.0, -1.0])];
    let c = w.symplectic_complement(&b).unwrap();
    assert_eq!(c.len(), 3);
    assert!(c.iter().all(|x| w.apply(&b[0], x).abs() < 1e-9));
    assert!(w.symplectic_complement(&[v(&[1.0])]).is_none());
}

#[test]
fn dependent_vectors_are_not_lagrangian() {
    let w = SymplecticForm::standard(2).unwrap();
    let e = v(&[1.0, 0.0, 0.0, 0.0]);
    assert!(!w.is_lagrangian_subspace(&[e.clone(), e.clone()]));
    assert!(!w.is_isotropic(&[v(&[f64::NAN, 0.0, 0.0, 0.0])]));
}

#[test]
fn forms_are_checked_regardless_of_scale() {
    let w = SymplecticForm::standard(2).unwrap();
    assert!(SymplecticForm::new(w.matrix() * 1e-4).is_some());
    let nan = DMatrix::from_row_slice(2, 2, &[0.0, f64::NAN, f64::NAN, 0.0]);
    assert!(SymplecticForm::new(nan).is_none());
}

#[test]
fn lagrangian_angle_and_intersection() {
    let w = SymplecticForm::standard(1).unwrap();
    let angle = lagrangian_angle(&w, &[v(&[1.0, 1.0])]).unwrap();
    assert!((angle - PI / 4.0).abs() < 1e-12);
    let d = lagrangian_intersection_dimension(&w, &[v(&[1.0, 0.0])], &[v(&[0.0, 1.0])]);
    assert_eq!(d, Some(0));
}

#[test]
fn circle_moment_map() {
    let mu = MomentMap::s1_rotation();
    assert_eq!(mu.evaluate(&v(&[1.0, 0.0])).unwrap()[0], 0.5);
    assert!(mu.evaluate(&v(&[1.0])).is_none());
}

#[test]
fn impossible_sizes_do_not_panic() {
    assert!(!marsden_weinstein_reduce(2, 5, "x").valid);
    assert!(!verify_reduction_dimension(2, usize::MAX));
    assert!(!reduce_to_cp_n(0).valid);
    let w = SymplecticForm::standard(1).unwrap();
    assert!(reduce_symplectic_form(&w, 9).is_none());
    assert!(betti_numbers_torus(64).is_none());
    assert!(harmonic_oscillator_complex(usize::MAX, usize::MAX).is_none());
    assert!(arnold_conjecture(ArnoldManifold::Sphere(2)).is_none());
}

#[test]
fn homology_needs_a_chain_complex() {
    let mut c = FloerComplex::new();
    let a = c.add_critical_point(vec![], 0.0, 2);
    let b = c.add_critical_point(vec![], 0.0, 1);
    let d = c.add_critical_point(vec![], 0.0, 0);
    assert!(c.add_trajectory(a, b, 1.0));
    assert!(c.add_trajectory(b, d, 1.0));
    assert!(!c.add_trajectory(a, d, 1.0));
    assert_eq!(c.compute_homology(1), None);
    assert_eq!(c.total_rank(), None);
}

#[test]
fn only_real_fixed_points_are_reported() {
    fn oscillator(x: &DVector<f64>) -> f64 {
        0.5 * x.norm_squared()
    }
    fn slope(x: &DVector<f64>) -> f64 {
        0.05 * x[0]
    }
    let found = find_fixed_points(oscillator, &[v(&[0.05, 0.0])], 1e-8, 20);
    assert!(found[0].as_ref().unwrap().norm() < 1e-6);
    assert!(find_fixed_points(slope, &[v(&[0.0, 0.0])], 1e-8, 20)[0].is_none());
}

#[test]
fn undecided_embeddings_are_not_yes() {
    assert_eq!(
        polydisk_into_polydisk(&[1.0, 4.0], &[2.0, 3.0]).can_embed,
        None
    );
    assert_eq!(ball_into_ball(2, -1.0, 1.0).can_embed, None);
}

#[test]
fn the_length_of_a_basis_vector_does_not_change_the_subspace() {
    let form = SymplecticForm::standard(2).unwrap();
    let e = |i: usize, s: f64| nalgebra::DVector::from_fn(4, |k, _| if k == i { s } else { 0.0 });
    let uneven = [e(0, 1e-12), e(1, 1.0)];
    assert!(form.is_lagrangian_subspace(&uneven));
    assert_eq!(form.symplectic_complement(&uneven).unwrap().len(), 2);
    assert_eq!(
        lagrangian_intersection_dimension(&form, &uneven, &[e(0, 1.0), e(1, 1e-12)]),
        Some(2)
    );
    // q1 and p1 do not commute however short they are.
    assert!(!form.is_isotropic(&[e(0, 1e-200), e(2, 1e-200)]));
}
