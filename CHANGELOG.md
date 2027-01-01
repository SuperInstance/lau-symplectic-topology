# Changelog

## 0.2.0

- Gromov widths of ellipsoids and polydisks use radius squared; Ekeland-Hofer capacities of ellipsoids are computed from the sorted multiples.
- `s1_rotation` has weight 1. `symplectic_complement`, `lagrangian_angle` and reductions no longer panic.
- Dependent vectors are not Lagrangian; NaN matrices and non-chain complexes are refused.
- Subspace tests no longer depend on the length of the basis vectors.
- Embedding results are `Some(true)`, `Some(false)` or `None` (not decided); necessary conditions no longer count as "yes".
- `find_fixed_points` searches for points with zero gradient.
- Invalid or oversized input gives `None`, `false` or NaN; many constructors now return `Option`.
- Removed `compute_gromov_width_grid`, `MomentPolytope`, `check_convexity`, `verify_moment_map_condition` and `reduce_to_coadjoint_orbit`, which did not compute what they were named for. `lagrangian_intersection_number` is now `lagrangian_intersection_dimension`.
- README and description say what is computed.
