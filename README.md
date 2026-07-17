# Linear Lee Codes GPU Scanner

Exhaustive GPU search for **linear quasi-perfect Lee codes QPL(3,e)** via lattice
enumeration (OpenCL). This tool settles the existence question left open by
Horak and Grošek (2014) for the range 7 <= e <= 54.

## Main result

**Theorem (classification).** A linear QPL(3,e) code exists if and only if **e <= 7**.

- `e <= 6` — constructions by Horak and Grošek (reproduced by this tool as a positive control);
- `e = 7` — exactly one lattice exists: `N = 635`, group `Z_635`, basis `(5,5,5) (2,-5,8) (5,-8,-2)`;
- `8 <= e <= 54` — no lattices exist (exhaustive enumeration over **all** abelian groups, this tool);
- `e >= 55` — impossible by Horak–Grošek, Theorem 15 (octahedron packing density 18/19, Minkowski).

**Counterexamples to Conjecture 10 of Horak–Grošek.** Exactly three values of N
admit linear QPL(3,e) codes only over non-cyclic groups, so the optimal embedding
of these orders is not attained by the cyclic group:

| N | e | group | example basis |
|-----|---|------------|--------------------------|
| 144 | 4 | Z36 x Z4 | (5,3,1) (3,-3,3) (1,-5,-3) |
| 189 | 4 | Z63 x Z3 | (3,3,3) (7,1,-2) (1,-2,7) |
| 280 | 5 | Z140 x Z2 | (6,4,1) (2,2,7) (2,-6,-3) |

In total, linear QPL(3,e) codes exist for 133 values of N (7..635); 130 of them
admit cyclic realizations and correspond one-to-one to degree-6 circulant graphs
attaining the Moore bound on average shortest path length.

## Method

Existence of a linear QPL(3,e) code is equivalent to the existence of a sublattice
`L` of `Z^3` with:

- **(A)** `lambda_1(L) >= 2e+1` in the l1 (Lee) metric — packing;
- **(B)** `det L = N` in `[max(|S_e|, ceil(19(2e+1)^3/108)), |S_{e+1}|-1]` — the lower
  bound is a Minkowski-type cutoff from the critical lattice packing density 18/19
  of the regular octahedron;
- **(C)** discrete l1 covering radius of `Z^3/L` at most `e+1` — covering.

Every such lattice has a basis with sorted l1 norms inside the window
`[2e+1, 2e+5]` (successive minima are attained by a basis in dimension <= 3),
which makes the search finite: one scan per shell `e` covers all abelian groups
at once. The pipeline is a funnel of provably necessary filters:

1. **GPU stage A** (`pair_sieve`): norm ordering, pairwise Sidon condition
   `||v1 +- v2|| >= 2e+1`, slab reachability via l1/l-infinity duality; surviving
   pairs are bucketed by `||v2||`.
2. **GPU stage B** (`slab_scan`): per pair, scan v3 with uniform start per bucket:
   determinant window -> triple Sidon (8 checks) -> exact `lambda_1` by coefficient
   enumeration with a Cramer bound (`CMAX <= 8`).
3. **CPU verification** (independent of the GPU kernels): HNF-based deduplication,
   determinant and `lambda_1` recheck with margin, exact covering radius by BFS on
   `Z^3/L`, Smith invariants for the group structure.

All arithmetic is exact integer arithmetic; bit widths are bounded explicitly
(24-bit multiplications are legal on the GPU side).

## Build

Requires an OpenCL runtime (AMD, NVIDIA, Intel, or POCL for CPU).

Linux:
```
gcc -O3 -fopenmp -o qpl_gpu_scan qpl_gpu_scan.c -lOpenCL
```

Windows (MSYS2 UCRT64):
```
gcc -O3 -fopenmp -o qpl_gpu_scan.exe qpl_gpu_scan.c -lOpenCL
```

## Usage

```
./qpl_gpu_scan <emin> <emax> [--device N] [--block N]
```

Positive control (must find exactly N = 421, 422, 426, 438, 455 at e=6
and the unique N = 635 at e=7):
```
./qpl_gpu_scan 6 7
```

Full run (the complete classification range takes ~30 minutes on a modern GPU):
```
./qpl_gpu_scan 1 54
```

Per-shell output: funnel telemetry `pairs / slab / sidon / l1 / uniq / CODES`
plus one line per code found with basis, determinant, `lambda_1`, covering
radius, and group structure.

## Validation

- **Positive controls**: e=1 rediscovers the perfect Golomb–Welch code (N=7,
  covering radius 1); e=6 reproduces exactly the set K of Horak–Grošek,
  Theorem 14; e=7 finds N=635 and proves its uniqueness.
- **Cross-platform bit-identity**: shells e=8..13 produce bit-identical funnel
  counters on two independent OpenCL stacks (POCL on x86-64 CPU and AMD RDNA2).
- **Independent recheck**: every reported code is re-verified by CPU code
  disjoint from the GPU kernels; the three counterexamples above were
  additionally confirmed by a third, pure-Python implementation.
- **Consistency**: a separate census of degree-6 circulant graphs up to
  N = 228031 (130 tight values, max 635) matches the cyclic part of the result
  exactly.

## Data

- `results/full_run_e1_54.txt` — complete log of the classification run
  (e = 1..54, 31 minutes of GPU time): funnel telemetry for every shell and
  one line per code found (basis, determinant, lambda_1, covering radius,
  group structure).
- `results/all-circulants-linear-lee-codes-k3.csv` — census of all tight
  degree-6 circulant graphs `C(N; s1, s2, s3)`, i.e. the cyclic realizations
  of the codes: generators, diameter, average shortest path length (equal to
  the Moore bound), edge count. 130 values of N, from `C(7; 1,2,3)` (the
  complete graph K7, the perfect Golomb–Welch code) up to N = 635. These
  graphs are ready to use as network-on-chip topologies; by the theorem
  above, the list is complete and no larger tight degree-6 circulant exists.
  The three counterexample values N = 144, 189, 280 are absent by design:
  they admit no cyclic realization.

## Reference

P. Horak, O. Grošek, *A new approach towards the Golomb–Welch conjecture*,
European Journal of Combinatorics 38 (2014) 12–22.
https://doi.org/10.1016/j.ejc.2013.10.010

A paper describing the classification, the enumeration method, and the
counterexamples is in preparation. If you use this tool, please cite the
repository until the paper reference is available.

## License

MIT
