# Warm planar Zensim B map blend, 2026-11-30

The fixed-size blend replaces the variable-width upsampler used after scoring
each strip. At 4000×3000, the old coarse upsampler accounted for 12.88% of the
baseline cycle samples. The three fixed-size coarse blend functions account
for 4.01% of candidate samples.

Baseline `b75c30b6e582bb580cf44a5cd9622eeb8fb82a26`. Both builds used Rust
1.100.0 release with thin LTO and default features plus `custom-profiles`.
Measurements used a Ryzen 9 9950X3D and the native V4x dispatch. The benchmark
called `compute_with_ref_and_diffmap_linear_planar` with Trained weighting and
edge and HF signals enabled, using a resident reference cache. Inputs were
deterministic linear RGB noise with patches. The 257×193 case used stride 272
with NaN row padding and no padding after the last row.

| Geometry | Threads | Baseline median | Candidate median | Median paired time reduction |
| --- | ---: | ---: | ---: | ---: |
| 257×193 | 1 | 0.554 ms | 0.511 ms | 7.89% |
| 1024×1024 | 1 | 8.866 ms | 8.043 ms | 9.32% |
| 4000×3000 | 1 | 96.270 ms | 87.216 ms | 9.44% |
| 1024×1024 | 3 | 3.419 ms | 3.105 ms | 9.05% |
| 4000×3000 | 3 | 42.155 ms | 39.053 ms | 7.43% |

Each row used nine process pairs in alternating baseline/candidate order.
Each process took three warmup calls and then measured 31, 15, or 5 compares
in ascending size order. The candidate was faster in all 45 pairs. Median
fresh-process peak RSS at 4000×3000 with one thread was 650,460 → 650,516 KiB
across three processes per build, including input planes and the reference cache.

The score and every map pixel matched bit for bit in 40 of 40 checks across
serial and threaded execution. Coverage included default and edge+HF Trained
maps, Balanced and Custom weighting, sqrt and masking, and both signed controls.
