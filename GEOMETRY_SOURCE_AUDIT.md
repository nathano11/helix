# Geometry source audit and executable bridge

Audited 2026-12-04, read-only, under `C:/code/Reimann/AGENTS.md`. No Reimann source was changed, no old experiment was run, and no Lean build or proof checkpoint was rerun. The named Lean declarations below were inspected as source; this audit is not a fresh compiler attestation. Local executable checks belong to the new Qwen learning bridge.

## What the source actually maps

| Source | Exact mapping or declaration | Operational boundary |
|---|---|---|
| `factorization/DNA_MAPPING.md`, `factorization/dna_structure.py:121` | A=(0,0), C=(0,1), G=(1,0), T=(1,1). Three letters encode `x,y mod8`. The source interleaves bits as `j = sum((bit_x + 2*bit_y)*4^level)`. | Source x,y are **corner logarithmic angles**, not the prime factors themselves. Alphabet digits in this interleaving are A=0, G=1, C=2, T=3. |
| `factorization/CUBE_LADDER.md`, `factorization/cube_ladder.py:134` | `cube_point(s,k)=(k//s²,(k//s)%s,k%s)`. At s=4 there are exactly 64 addresses. Native wheel k is `(t-1)/4` for t congruent to 1 modulo4. | Composing the codon address j with this cube-address map is an explicit bijection. It does **not** identify j with the unknown factor angle, or automatically intertwine every source group action. |
| `factorization/CUBE_LADDER.md:18` | Body-diagonal projection `(u,v,w)->(u-w,v-w)`, with `3s²-3s+1` distinct images. At s=4: 64 addresses become 37 images. Ring r has multiplicity s-r. | Projection is many-to-one. The center merges four addresses. Overlap cannot reveal the missing depth coordinate. |
| `factorization/CUBE_LADDER.md:26` | The 4×4×4 set partitions into sixteen regular tetrahedra, indexed by the three coordinate parities and a high-bit twist parity. | This is an exact finite partition. Coloring the twist pair red/blue is a display choice. It does not give sixteen independent arithmetic constraints. |
| `factorization/CUBE_LADDER.md:54` | Native inverse-5 wheel step on these addresses is `k -> (51+13k) mod64`, a single 64-cycle. | This affine residue permutation is not one of the 24 Euclidean cube rotations. The number 24 in the rotation group has no identity with modulus24. |

The native tower has 2^n addresses at level n. A side-2^k three-dimensional cube carries level 3k, not every tower level. The level4 count16 is not a cube rung. The source explicitly distinguishes its residue-plane embedding from the full 64-point cube.

## Lean declarations and their hypotheses

`formal/Reimann/DyadicCube.lean` defines

```
gamma(a,b,c) = (a-b+c1*c, b-c0*c, 2*b+(1-2*c1)*c)
model(a,b,c) = (2*a+c, 2*b, c)
```

`model_equivariant` (line88) proves the coordinate conjugacy with `modelGam`; `model_glue` (line93) retains the lattice parity conditions. This is an arithmetic lattice operator, not a generic rigid rotation. `transvection_mod_two` (line158) requires c0 even and c1 odd, giving `(gamma-I)(a,b,c)=(b+c,0,0)` modulo2. `fixed_even_corner` (line264) identifies 011 under its even-parity, fixed-coordinate, nonzero hypotheses. These statements do not say arbitrary rotations preserve `x*y=n`.

`formal/Reimann/DyadicWheel.lean:1000`, `law_mod_two_row`, is a finite regularized row identity. Its hypotheses include the character values and zero set, periodicity, coprimality witnesses, and factor angles satisfying `5^aq=-q`, `5^ad=-d` moduloD. `carry_levels_sum` (line608) proves the precise two-level carry relation. `rowB_engine` (line2129) connects the row to character prefix sums for prime q congruent3 modulo8 and prime d congruent7 modulo16. `dyadic_shape/shape_engine.py` constructs Legendre tables using the already supplied q and d, then a product-length character table. That code is not a product-only factor oracle.

`dyadic_shape/PROOF_AND_SHORTCUTS.md` distinguishes the finite identity from the analytic inverse-limit/arithmetic-realization obligations. It also explicitly states that the law does not currently provide a competitive product-only factoring algorithm. A theorem about a supplied row does not make that row free to compute.

`formal/Reimann/DyadicNestedWheel.lean:4` adds modulus3 to the dyadic wheel. At `D'=3*2^(n+2)` it requires **two coset sheets** and a coset-swap bit for each factor. `coset_collapse_to_two_adic` (line66) proves that XOR-collapsing the sheets erases those swap bits. `coset_dual_derivative` (line78) exhibits the retained swap term in the two-sheet representation. `nested_wheel_mod_two_wheel`, `nested_wheel_mod_two_row`, `exists_coset_tau_three` and `exists_coset_angle_three` retain their stated angle, character and congruence hypotheses. None determines the individual hidden factor cosets from a picture.

`formal/Reimann/DyadicLogANF.lean:2894`, `exp5_log5_dual_anf_degree`, proves the finite inverse bijections

```
a -> (5^a mod 2^(k+2) - 1)/4
x -> log5(1+4*x) mod 2^k
```

For bit j<k, both maps have exact Boolean ANF degree `max(1,j-1)`. See also `log5TopBit_anf_degree_exact_all` (line2384), `log5Bit_anf_degree_exact_all` (line2401) and `exp5Bit_anf_degree_exact_all`. Consequently a fixed-degree Boolean polynomial cannot represent these bits at every depth. This is **not** a general factoring hardness theorem, a lower bound on every circuit model, or a statement that finite low-bit tables are useless.

`formal/Reimann/DyadicShapeBridge.lean:31`, `samples_iff_inert_shape`, identifies `WeightOneSamples c0 c1` with the actual coefficient residues `c0=4 mod8`, `c1=2 mod4`. `inert_lattice_invariant_factors` and `inert_strict_dual_invariant_factors` transfer the lattice conclusions under those hypotheses (the latter also requires its presentation). The theorem does not infer the coefficient residues from an arbitrary candidate integer or an image.

## New executable application

`qwen_learning/geometry.py` exposes:

```
geometry_snapshot(n, moduli=(8,16,24), rotation=0, projection="diagonal")
```

It uses a fixed finite population of 64 source-codec addresses. Its **factor residue product** view is an explicitly new application of the codec: x,y are raw residues and the predicate is `x*y=n mod8`. Each cell can show four dyadic children modulo16 and nine CRT extensions modulo24. Every predicate is evaluated exactly; no rotation or projection removes a candidate. The mask layouts are explicit:

| Mask | Width | Bit index |
|---|---:|---|
| modulo8 | 64 | source interleaved codon address j |
| modulo16 | 256 | x+16*y |
| modulo24 | 576 | x+24*y |

These are different residue universes and must not be directly ANDed as if their bit indices denoted the same candidates. Modulo24 is the CRT combination of modulo8 and modulo3. Modulo8 is redundant once modulo16 is known; combining modulo16 and modulo24 has least common modulus48, not384. The separate Fermat experiment uses a shared candidate-a domain and can therefore intersect its aligned masks directly.

The **tower angle sum** view is separate. When n is1 modulo4, it computes the unique L in0..7 with `5^L=n mod32`, and shows all eight pairs with `x+y=L mod8`. To interpret these as individual factor angles requires `5^x=-q`, `5^y=-d` with each factor3 modulo4. Knowing their sum does not recover the split. The implementation does not use this angle slice to reject raw factor residues.

The 24 orientation-preserving cube rotations are exact signed permutation matrices. Every rotation carries the original cell identity, residues, and predicate results with it. For each rotation and requested n, the code additionally exhausts all64 cells to ask whether **blindly reinterpreting** rotated addresses leaves that modulo8 predicate unchanged. It separately checks whether the rotation preserves every modulo8 product value. These finite classifications are not proofs of exact positive-integer factor symmetry. No task symmetry is inferred from visual similarity.

The returned report includes projection equivalence classes, mixed pass/fail groups, native-wheel coordinates, scope fields, mask widths and indices, and measured construction time. The maximum number of arithmetic product predicates is896: 64+256+576. Rotation classification has a separate comparison cost. No solver, learning policy, native expert router, or model weights are changed by the geometry snapshot.

## Validation completed here

`python -m unittest tests.test_geometry -v`: **10 tests passed** on2026-12-04. The suite checks all64 codec round trips; the exact24-element rotation group, inverses and closure; the16 regular tetrahedra; the64-to37 projection with known multiplicities; every modulo8 class and all256/576 lifted residue pairs; CRT equivalence; transported-versus-blind masks; the separate angle sum rule; the native64-cycle; bounded counts, JSON serialization and invalid input rejection.

These are fresh checks of the new executable bridge, not a rerun of the historical Reimann benchmarks or proofs.

## Audited source fingerprints

SHA-256 at the read-only audit boundary:

| Source | SHA-256 |
|---|---|
| `formal/Reimann/DyadicCube.lean` | `cda1e0cb866fc08c7a86e5399372a45e0d7dbfdf5b59618504d8298c339371f6` |
| `formal/Reimann/DyadicWheel.lean` | `e1086efbd91a29455f3d29fe0375bb6d84c0c240c48032b2ade2e24a1967dbc4` |
| `formal/Reimann/DyadicNestedWheel.lean` | `61aceeca47398911e0d5ade79ca294b02c3f7186e77eaed76ddebbb39012f24b` |
| `formal/Reimann/DyadicLogANF.lean` | `c77e26902346a47b0d785fcda05890dc69875134791df2e3bdc84a1798798162` |
| `formal/Reimann/DyadicShapeBridge.lean` | `d463756e24cdf23aa875f2fde55144cd04741feed52841e6f51d0ce6b0c9bd49` |
| `factorization/DNA_MAPPING.md` | `8cbcf8426b8fea757338e0b11f99ab5cf6cade8a15c99bf2d50dd8b9f2af755e` |
| `factorization/dna_structure.py` | `6ae2780972c5657ea36cecf78d9283f098a62969dc26aadab4c1a389fd3cd564` |
| `factorization/CUBE_LADDER.md` | `c33acc8ebe972622c44064acca90fec3459f31279de05a93d8e757f7e7082b38` |
| `factorization/cube_ladder.py` | `972f62cef7bf51f623342cb960a2c1b2c40cb0f5d1fe0c1ce9a2f0a7c7183925` |
| `dyadic_shape/PROOF_AND_SHORTCUTS.md` | `78d73097335f501ae4fe3b816fff235160da5cb94f93a902791732eaab815277` |
| `dyadic_shape/shape_engine.py` | `1200eb47548a7685195c94d242372cf981cd29b4abd50513b63741c0cdd3297a` |
