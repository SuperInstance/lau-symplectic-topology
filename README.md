# lau-symplectic-topology

Finite-dimensional symplectic linear algebra and the computable shadows of symplectic topology — capacities, embedding obstructions, Lagrangian subspaces, moment maps, Marsden–Weinstein dimension counts, Arnold bounds, and a Z/2 Floer-style chain complex — as formulas over matrices and radii the caller supplies.

```toml
[dependencies]
lau-symplectic-topology = "0.2"
```

## Why it exists

Which symplectic embeddings are possible, and what numbers obstruct them? Volume does not decide: Gromov's non-squeezing theorem says a ball B^{2n}(r) embeds symplectically in a cylinder Z(R) = B²(R) × R^{2n−2} only if r ≤ R, however much room the other directions offer. This crate evaluates the classical quantities behind such statements — Gromov width, Ekeland–Hofer capacities, embedding verdicts for balls, ellipsoids and polydisks — and the linear algebra of Lagrangian subspaces and moment maps. It does not construct embeddings, integrate Hamiltonian flows, or compute Floer homology of an actual Hamiltonian: `FloerComplex` is a finite chain complex over Z/2 that the caller populates, and the "agent phase space" module is an analogy layer with invented constants, labelled as such in its docs. For general differential topology use [lau-differential-topology](https://github.com/SuperInstance/lau-differential-topology); for Morse theory use [lau-morse-theory](https://github.com/SuperInstance/lau-morse-theory).

Corrections in the 0.2 line: the Gromov widths of ellipsoids and polydisks use the radius squared (they were π·min r), and the Ekeland–Hofer capacity of an ellipsoid is the k-th smallest of the sorted multiples m·π·aᵢ² counted with repetition; `s1_rotation` has weight 1 (it stored 0, so μ ≡ 0); `symplectic_complement`, `lagrangian_angle` and the reductions no longer panic; dependent vectors are not Lagrangian, NaN matrices and non-chain complexes are refused; the subspace tests no longer depend on the length of the basis vectors; an embedding result is `Some(true)`, `Some(false)` or `None` ("not decided by these tests"), so a necessary condition no longer counts as "yes"; `find_fixed_points` searches for points with zero gradient; invalid or oversized input gives `None`, `false` or NaN and many constructors now return `Option`; and `compute_gromov_width_grid`, `MomentPolytope`, `check_convexity`, `verify_moment_map_condition` and `reduce_to_coadjoint_orbit` were removed because they did not compute what they were named for — `lagrangian_intersection_number` is now `lagrangian_intersection_dimension`, because it always returned a dimension.

## Theory

Conventions: coordinates are block-ordered (x₁…xₙ, y₁…yₙ); the standard form ω₀ has matrix [[0, I], [−I, 0]], so ω₀(xᵢ, yᵢ) = 1. Radii are Euclidean; capacities are areas.

- **Capacities.** Gromov width of a ball/cylinder of radius r is πr²; of an ellipsoid or polydisk with radii rᵢ it is π·min rᵢ². The Ekeland–Hofer sequence of an ellipsoid is the sorted list of m·π·rᵢ² (m ≥ 1) counted with repetition; for axes (1, √2) it begins π, 2π, 2π, 3π, 4π, 4π. The k-th capacity is defined for k ≥ 1 only (k = 0 is refused), as is an empty set of axes. Capacities are monotone under embedding and conformal: c(λM) = λ²c(M).
- **Embeddings.** `ball_into_cylinder` is non-squeezing exactly. `ellipsoid_into_ball` has three outcomes — embeddable, obstructed (width/volume), or *not decided* by these invariants (McDuff–Schlenk staircase region); the verdict string says which: "inclusion", "Gromov width obstruction", "volume obstruction", "not decided by inclusion, Gromov width or volume", "invalid input". `polydisk_into_polydisk` checks factorwise inclusion up to permutation and volume (it previously reported P(1,10) ⊆ P(2,2), 25× smaller in volume — corrected and pinned).
- **Lagrangians.** L ⊂ R^{2n} is Lagrangian iff dim L = n and ω|_L = 0; then L^ω = L. `symplectic_complement` returns a basis of W^ω of dimension 2n − dim W (previously panicked for 0 < dim W < 2n). The graph of a symmetric A is Lagrangian with angle Σ atan(λᵢ): diag(1, √3) gives π/4 + π/3; the fibre iR² gives π. A basis that is not Lagrangian has no angle at all: `lagrangian_angle` answers `None`, not 0.
- **Moment maps.** μⱼ(z) = ½Σᵢ wᵢⱼ|zᵢ|² in block order (earlier versions paired interleaved coordinates and `s1_rotation` had weight 0, μ ≡ 0 — corrected and pinned). Standard S¹: μ(3,4) = 25/2. `evaluate` answers `None` for a point of the wrong length or a weight table of the wrong shape.
- **Reduction and Arnold.** Reduction by a free G-action drops dimension by 2·dim G; invalid inputs return `valid = false`, never panic. Arnold bound = sum of Betti numbers: CPⁿ → n+1, T^{2n} → 4ⁿ (T²: 16), S² → 2, S⁰ → 2. Only S² carries a symplectic form among the spheres, so `arnold_conjecture` answers `None` for every other S^{2n}.
- **Floer toy.** Caller-built Z/2 complex graded by Conley–Zehnder index. `compute_homology` answers `None` when ∂∘∂ ≠ 0 (the data is not a chain complex) and the dimension of Hᵏ otherwise; `total_rank` is the sum over the degrees that have a generator.

## Worked example

```rust
use lau_symplectic_topology::*;
use std::f64::consts::PI;

let w = SymplecticCapacity::ellipsoid_gromov_width(&[2.0, 3.0]).unwrap();
assert!((w.value - 4.0 * PI).abs() < 1e-12);
assert_eq!(ball_into_cylinder(3, 2.0, 1.0).can_embed, Some(false));
assert_eq!(ball_into_cylinder(3, 1.0, 1.0).can_embed, Some(true));
assert_eq!(
    arnold_conjecture(ArnoldManifold::Torus(2))
        .unwrap()
        .guaranteed_fixed_points,
    16
);
```

Pinned in `tests/textbook_invariants.rs`.

## API guide

Modules: `symplectic_form` (`standard(n) -> Option<_>`, `new(matrix) -> Option<_>` rejecting non-skew/non-invertible and NaN matrices, `apply`, `symplectic_complement -> Option<_>`), `capacity` (`ball_gromov_width`, `cylinder_gromov_width`, `ellipsoid_gromov_width -> Option<_>`, `polydisk_gromov_width -> Option<_>`, `ellipsoid_ekeland_hofer -> Option<_>`, `check_monotonicity`, `check_conformality`), `embedding` (verdicts with `can_embed: Option<bool>` + `reason`), `lagrangian` (`verify_lagrangian`, `graph_lagrangian -> Option<_>`, `lagrangian_angle -> Option<f64>`, `lagrangian_intersection_dimension -> Option<usize>`), `moment_map`, `reduction` (`valid` flags), `arnold`, `floer`, `agent_phase` (analogy). Failure modes are `Option`/`valid`/verdict strings, not panics, on those inputs; raw matrix dimension mismatches follow nalgebra panics.

## Honest limitations

Embedding verdicts use width, volume, factorwise inclusion only; the staircase region is reported undetermined, not decided. Floer here is a caller-built Z/2 complex — no PDE or Novikov ring. The moment-polytope helpers of earlier releases were removed: they returned the origin and did not compute a polytope. `agent_phase` constants are illustrative. f64 throughout.

## Interconnections

lau-differential-topology (forms), lau-morse-theory (Arnold bound), lau-algebraic-topology (Betti numbers), lau-lie-algebra (actions). Shared types: nalgebra `DVector`/`DMatrix`.

## Not this? Look next

- Homology of a space, not a caller-built complex? [lau-algebraic-topology](https://github.com/SuperInstance/lau-algebraic-topology).
- Hamiltonian dynamics in time? No ODE solver here; invariants of domains, not trajectories.

## Goes with

Recipe: radii `&[f64]` → `ellipsoid_ekeland_hofer` sequence → termwise comparison obstructs embeddings → `ellipsoid_into_ball` three-way verdict.

## Help improve / expand

- McDuff–Schlenk staircase for E(1,a) ↪ B(R) in `src/embedding.rs`, pinned in `tests/textbook_invariants.rs`; done = `cargo test --all-targets` green.
- A real moment-polytope construction for a linear torus action, with the ray pinned by a test.

## References

McDuff & Salamon, *Introduction to Symplectic Topology*, 3rd ed. 2017. Hofer & Zehnder, *Symplectic Invariants and Hamiltonian Dynamics*, 1994. Gromov 1985. McDuff & Schlenk 2012.

## License

MIT.
