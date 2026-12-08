# Benchmark notes

## Reference-assisted calibration

The conventional pool contains identity, a linear lightness adjustment, linear RGB 3×3 CCM, second-order root-polynomial color correction (RPCC), and affine and quadratic Lab mappings. The expanded pool adds a black- and white-anchored monotone tone curve with optional robust chroma fitting. Both pools choose the family and strength using the same spatial validation split and are scored on the same held-out blocks.

| Input and target | Scored pairs | Source ΔE00 | Conventional pool | Expanded pool |
|---|---:|---:|---:|---:|
| Belfast five source devices → Canon 60D | 82 / 100 | 10.04 | 5.63 | 5.33 |
| Phone 1× → Sony A6400 | 205 / 233 | 8.35 | 4.10 | 3.92 |
| Phone 3.5× → Sony A6400 | 244 / 280 | 11.22 | 5.57 | 5.08 |
| Phone 3.5× → Sony A6400, captured from 18:00 | 79 / 100 | 16.02 | 6.77 | 5.99 |

For the Belfast subset, the benchmark pairs A captures with matching scene IDs, using unsuffixed filenames for Olympus. Ten pairs had too few reliable patches, and eight could not establish alignment. Relative to the conventional pool, 39 scored pairs improved, nine regressed, and 34 differed by at most 0.001 ΔE00. The scored pairs cover 19 scene IDs. Grouping by scene ID, the scene-weighted difference was −0.30 (95% percentile bootstrap interval −0.40 to −0.20, 10,000 replicates). The interval describes the scored subset. [Dataset](https://doi.org/10.17034/d6e61e57-ccd0-4ab6-bc5e-ff3b81294e45)

The Belfast benchmark uses the pairing logic and alignment implemented in this source bundle. The phone/A6400 evaluation uses the same fitting and holdout implementation with an existing, project-specific correspondence extractor. Both report averages of per-pair held-out CIEDE2000 patch scores. 

## CPU render benchmark

One 4080×3072 image, one single-image mapping, Intel Core Ultra 7 155H, median of three runs. LUT render time includes compiling the LUT and applying it. Image decoding, fitting and writing are outside the timing interval. Error compares 25,000 sampled pixels against the 8-bit direct output.

| Render path | Time (s) | Mean ΔE00 | 95th percentile ΔE00 |
|---|---:|---:|---:|
| Direct Python/NumPy mapping | 18.369 | — | — |
| 17³ LUT | 0.285 | 0.2105 | 0.9519 |
| 33³ LUT | 0.374 | 0.0779 | 0.6433 |
| 65³ LUT | 0.689 | 0.0399 | 0.3544 |

The 49.1× figure compares two implementations of our own mapping. It measures the benefit of LUT compilation and interpolation on this machine and input. A matched latency and accuracy comparison against other published methods remains pending. [Color Matching in the Wild](https://jvazquezcorral.github.io/assets/pdf/GVB24.pdf) · [cmKAN and cmKAN-Light](https://arxiv.org/html/2503.11781v1)
