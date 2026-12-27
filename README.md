# lau-symplectic-topology

Finite-dimensional symplectic linear algebra and the computable shadows of symplectic topology — capacities, embedding obstructions, Lagrangian subspaces, moment maps, Marsden–Weinstein dimension counts, Arnold bounds, and a Z/2 Floer-style chain complex — as formulas over matrices and radii the caller supplies.

```toml
[dependencies]
lau-symplectic-topology = "0.1.1"
```

## Why it exists

Which symplectic embeddings are possible, and what numbers obstruct them? Volume does not decide: Gromov's non-squeezing theorem says a ball B^{2n}(r) embeds symplectically in a cylinder Z(R) = B²(R) × R^{2n−2} only if r ≤ R, however much room the other directions offer. This crate evaluates the classical quantities behind such statements — Gromov width, Ekeland–Hofer capacities, embedding verdicts for balls, ellipsoids and polydisks — and the linear algebra of Lagrangian subspaces and moment maps. It does not construct embeddings, integrate Hamiltonian flows, or compute Floer homology of an actual Hamiltonian: `FloerComplex` is a finite chain complex over Z/2 that the caller populates, and the "agent phase space" module is an analogy layer with invented constants, labelled as such in its docs. For general differential topology use [lau-differential-topology](https://github.com/SuperInstance/lau-differential-topology); for Morse theory use [lau-morse-theory](https://github.com/SuperInstance/lau-morse-theory).

## Theory

Conventions: coordinates are block-ordered (x₁…xₙ, y₁…yₙ); the standard form ω₀ has matrix [[0, I], [−I, 0]], so ω₀(xᵢ, yᵢ) = 1. Radii are Euclidean; capacities are areas.

- **Capacities.** Gromov width of a ball/cylinder of radius r is πr²; of an ellipsoid or polydisk with radii rᵢ it is π·min rᵢ² (an earlier version omitted the square — corrected and pinned). The Ekeland–Hofer sequence of an ellipsoid is the sorted list {k·π·rᵢ²}; for axes (1, √2) it begins π, 2π, 2π, 3π, 4π, 4π. Capacities are monotone under embedding and conformal: c(λM) = λ²c(M).
- **Embeddings.** `ball_into_cylinder` is non-squeezing exactly. `ellipsoid_into_ball` has three outcomes — embeddable, obstructed (width/volume), or *undetermined* by these invariants (McDuff–Schlenk staircase region); the verdict string says which. `polydisk_into_polydisk` checks factorwise inclusion up to permutation and volume (it previously reported P(1,10) ⊆ P(2,2), 25× smaller in volume — corrected and pinned).
- **Lagrangians.** L ⊂ R^{2n} is Lagrangian iff dim L = n and ω|_L = 0; then L^ω = L. `symplectic_complement` returns a basis of W^ω of dimension 2n − dim W (previously panicked for 0 < dim W < 2n). The graph of a symmetric A is Lagrangian with angle Σ atan(λᵢ): diag(1, √3) gives π/4 + π/3; the fibre iR² gives π.
- **Moment maps.** μⱼ(z) = ½Σᵢ wᵢⱼ|zᵢ|² in block order (earlier versions paired interleaved coordinates and `s1_rotation` had weight 0, μ ≡ 0 — corrected and pinned). Standard S¹: μ(3,4) = 25/2.
- **Reduction and Arnold.** Reduction by a free G-action drops dimension by 2·dim G; invalid inputs return `valid = false`, never panic. Arnold bound = sum of Betti numbers: CPⁿ → n+1, T^{2n} → 4ⁿ (T²: 16), S^{2n} → 2, S⁰ → 2.
- **Floer toy.** Caller-built Z/2 complex graded by Conley–Zehnder index. `try_compute_homology` returns `None` when ∂∘∂ ≠ 0; `compute_homology` saturates at 0. Circle height function: H₀ = H₁ = Z/2.

## Worked example

```rust
use lau_symplectic_topology::*;
use std::f64::consts::PI;

let w = SymplecticCapacity::ellipsoid_gromov_width(&[2.0, 3.0]);
assert!((w.value - 4.0 * PI).abs() < 1e-12);
assert!(!ball_into_cylinder(3, 2.0, 1.0).can_embed);
assert!(ball_into_cylinder(3, 1.0, 1.0).can_embed);
assert_eq!(arnold_conjecture(ArnoldManifold::Torus(2)).guaranteed_fixed_points, 16);
```

Pinned in `tests/textbook_invariants.rs`.

## API guide

Modules: `symplectic_form` (`standard(n)`, `new(matrix) -> Option<_>` rejecting non-skew/non-invertible, `apply`, `symplectic_complement`), `capacity`, `embedding` (verdicts with `can_embed` + `reason`), `lagrangian` (`verify_lagrangian`, `graph_lagrangian -> Option<_>`, `lagrangian_angle` = 0 on wrong basis count), `moment_map`, `reduction` (`valid` flags), `arnold`, `floer`, `agent_phase` (analogy). Failure modes are `Option`/`valid`/verdict strings, not panics, on those inputs; raw matrix dimension mismatches follow nalgebra panics.

## Honest limitations

Embedding verdicts use width, volume, factorwise inclusion only; the staircase region is reported undetermined, not decided. Floer here is a caller-built Z/2 complex — no PDE or Novikov ring. Moment-polytope helpers check supplied points/weights, not proofs. `agent_phase` constants are illustrative. f64 throughout.

## Interconnections

lau-differential-topology (forms), lau-morse-theory (Arnold bound), lau-algebraic-topology (Betti numbers), lau-lie-algebra (actions). Shared types: nalgebra `DVector`/`DMatrix`.

## Not this? Look next

- Homology of a space, not a caller-built complex? [lau-algebraic-topology](https://github.com/SuperInstance/lau-algebraic-topology).
- Hamiltonian dynamics in time? No ODE solver here; invariants of domains, not trajectories.

## Goes with

Recipe: radii `&[f64]` → `ellipsoid_ekeland_hofer` sequence → termwise comparison obstructs embeddings → `ellipsoid_into_ball` three-way verdict.

## Help improve / expand

- McDuff–Schlenk staircase for E(1,a) ↪ B(R) in `src/embedding.rs`, pinned in `tests/textbook_invariants.rs`; done = `cargo test --all-targets` green.
- Real `MomentPolytope::from_weights` vertices; pin S¹-on-C² ray.

## References

McDuff & Salamon, *Introduction to Symplectic Topology*, 3rd ed. 2017. Hofer & Zehnder, *Symplectic Invariants and Hamiltonian Dynamics*, 1994. Gromov 1985. McDuff & Schlenk 2012.

## License

MIT.
