# tifxyz-remesh

Surface-preserving equidistant (near-isometric) re-gridding of Vesuvius Challenge **tifxyz** surfaces.

Input and output are standard tifxyz directories (`x.tif`, `y.tif`, `z.tif`, `meta.json`, optional `mask.tif`), so results load in VC3D and `vesuvius` without conversion.

**New in v0.2.0:** faster ARAP remeshing (3.6×–6.9× on the eight-mesh v0.1 comparison, including 4.7× on Paris4 w081-084 measured on SCDO-ASUS), with 16.4%–28.5% lower peak RSS on those meshes; a `tifxyz-remesh batch` CLI; downstream CT surface texture validation; and a 20-mesh benchmark across 13 scrolls.

## Problem

A tifxyz stores a papyrus surface as a quad grid. Downstream ink detection and flattening assume that neighbouring vertices are about `1/scale` voxels apart and that the grid is roughly orthogonal.

That assumption fails on some published intermediates. On the Paris4 concat segment `20260701183134-w081-084`, `mesh/intermediate/tifxyz_original/` has only **20.8%** of edges within ±10% of the declared 20-voxel step, edge-length CV **0.445**, and a median corner-angle deviation of **17.2°**. The same segment's official `tifxyz_normalized` is much more regular (96.7% within ±10%), so the distortion is in the original intermediate, not a scale convention.

Other scrolls show a different failure: the official normalized mesh is regular in the bulk but still contains outlier edges. PHerc0814 normalized has CV **0.908**, and PHerc0500P2 normalized has only **88.6%** of edges within ±10% and CV **0.565**.

Some PHerc0814 flattened/normalized meshes have a median edge near 78 voxels while `scale` says 20. That is a coordinate-frame / metadata convention (78/20 ≈ 3.9), not stretch. `--step-mode auto` detects it and keeps the measured spacing.

## Method

1. Read the grid. A vertex is invalid when a coordinate is non-finite or `z <= 0`. A `mask.tif` value `< 255` (channel 0) also invalidates it, including masks stored at an integer multiple of the grid resolution.
2. Triangulate valid quads along the shorter diagonal. Edges longer than `--tear-factor` times the median (default 3) are treated as tears and are not bridged.
3. Compute an as-rigid-as-possible (ARAP) parameterization in voxel units and align it to the input grid orientation with one rotation/reflection from the largest connected piece. There is no global rescaling, so orientation is preserved.
4. Sample a regular lattice at the target spacing by barycentric interpolation on the input triangles. Output vertices therefore lie on the piecewise-linear input surface.
5. Write float32 coordinates, invalid vertices as `(-1, -1, -1)`, an optional uint8 mask, and a copy of `meta.json` with `scale = [1/step, 1/step]` plus a `remesh` provenance block.

Disconnected pieces are sampled on one common lattice so their relative placement is kept. If ARAP unfolds a smaller piece onto a piece already placed, the smaller piece is moved to the right behind an invalid gap.

`--skip-if-uniform` leaves an input unchanged when at least 98% of its edges are already within ±10% of the target step and the median angle deviation is below 1°. On PHerc1447 this skips in 0.04 s instead of slightly degrading an already uniform grid (±5% of edges 0.992 → 0.961 if remeshed anyway).

## Install

```bash
pip install -e .
```

Python 3.10+. Dependencies: numpy, scipy, tifffile, matplotlib.

## CLI

```bash
tifxyz-remesh remesh INPUT.tifxyz OUTPUT.tifxyz --report
tifxyz-remesh remesh INPUT.tifxyz OUTPUT.tifxyz --step 20 --skip-if-uniform
tifxyz-remesh metrics SURFACE.tifxyz
tifxyz-remesh compare BEFORE.tifxyz AFTER.tifxyz
```

| option | meaning |
| --- | --- |
| `--step` | target spacing in voxels |
| `--step-mode auto\|declared\|measured` | `declared` uses `1/scale`; `measured` uses the median input edge; `auto` (default) uses the declared step unless the measured spacing differs by more than 1.5x |
| `--iterations` | ARAP iterations (default 10) |
| `--tear-factor` | tear threshold as a multiple of the median edge (default 3) |
| `--largest-only` | keep only the largest connected piece |
| `--skip-if-uniform` | copy the input through when it is already equidistant and orthogonal |
| `--uniform-within-10pct` | skip threshold, default 0.98 |
| `--uniform-angle-deg` | skip threshold, default 1.0 |
| `--no-mask` | do not write `mask.tif` |
| `--overwrite` | replace a non-empty output directory |
| `--report` / `--report-json` | include before/after metrics |

### Batch processing

```bash
tifxyz-remesh batch INPUT_DIR OUTPUT_DIR
tifxyz-remesh batch INPUT_DIR OUTPUT_DIR --recursive --skip-if-uniform --summary-json benchmarks/outputs/batch_summary.json
tifxyz-remesh batch INPUT_DIR OUTPUT_DIR --step 20 --fail-fast
```

Processes tifxyz segments sequentially and preserves each segment's directory path relative to `INPUT_DIR`. By default it looks only at immediate subdirectories. It also accepts a single tifxyz directory as input. The JSON summary is printed to stdout and includes counts of successful, skipped, and failed segments plus per-segment results. Any failed segment makes the command exit with status 1.

| batch option | meaning |
| --- | --- |
| `--recursive` | search all nested subdirectories for tifxyz segments |
| `--skip-if-uniform` | write already uniform inputs unchanged and mark them `skipped` |
| `--summary-json FILE` | also save the batch summary as JSON, creating parent directories if needed |
| `--fail-fast` | stop after the first failed segment; by default, record the error and continue with the remaining segments |

The single-mesh remeshing options above also apply to `batch`, except `--report-json` (use `--summary-json`). `--report` adds before/after metrics and fidelity to each summary item. `--overwrite` is needed to replace non-empty existing outputs. Use an output directory outside the input directory, especially with `--recursive`, so previously generated outputs are not discovered as inputs.

## Python API

```python
from tifxyz_remesh import read_tifxyz, remesh_surface, remesh_directory

surface = read_tifxyz("segment.tifxyz")
result = remesh_surface(surface, step=20.0, skip_if_uniform=True)
remesh_directory("segment.tifxyz", "segment_remesh.tifxyz", step=20.0)
```

## Performance: v0.1 vs v0.2

v0.2 replaces SVD in the ARAP local step with a closed-form 2×2 polar decomposition, uses vectorized raster sampling instead of matplotlib triangulation, and computes fidelity in chunks to limit memory.

In the initial v0.2 performance comparison, Paris4 w081-084 (about 1.22 million valid input vertices) went from 154 s to **39.9 s (3.9×)**, and PHerc0814 went from 7.1 s to **0.49 s (14.5×)**. The expanded benchmark subsequently measured PHerc0814 at **1.05 s (6.7×)**, so the small-mesh speedup varies between runs on a shared CPU machine.

The table below compares the published v0.1 measurements with the expanded v0.2 benchmark. Paris4 w081-084 (†) was missing from the shared-machine expanded run and was measured later on SCDO-ASUS (Windows 11, Intel Core i5-14400, 64 GB RAM) with the same remesh and k=64 fidelity procedure. The other rows were measured on the shared Linux machine (8 CPUs, 15 GiB RAM). The Paris4 speedup and RSS reduction are therefore cross-machine comparisons, not a same-host repeat of the 39.9 s run.

| mesh | v0.1 time (s) | v0.2 time (s) | speedup | v0.1 peak RSS (MB) | v0.2 peak RSS (MB) | RSS reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paris4 w081-084 † | 154.26 | 32.89 | 4.7× | 4131.9 | 3092.6 | 25.2% |
| PHerc0814 | 7.07 | 1.05 | 6.7× | 207.7 | 148.5 | 28.5% |
| Paris4 20231016151002 | 47.16 | 10.33 | 4.6× | 1246.5 | 998.6 | 19.9% |
| PHerc0139 w025 | 10.35 | 2.73 | 3.8× | 400.3 | 327.9 | 18.1% |
| PHerc0500P2 z_dbg_00505 | 11.26 | 1.99 | 5.7× | 404.1 | 321.3 | 20.5% |
| PHerc0841 auto_grown | 3.94 | 0.57 | 6.9× | 191.9 | 160.3 | 16.4% |
| PHerc1447 20250502 | 2.42 | 0.67 | 3.6× | 149.1 | 119.9 | 19.6% |
| PHerc0009B 20250919131352 | 10.27 | 1.77 | 5.8× | 347.4 | 283.5 | 18.4% |

Across these eight meshes, the values in this table give 3.6×–6.9× speedups and 16.4%–28.5% lower peak RSS. Timings are the remeshing step only; both sets are single runs, not repeated-run averages. Seven of the v0.2 rows are from the shared Linux machine; Paris4 w081-084 is from SCDO-ASUS. Peak RSS is whole-process memory. v0.1 recorded memory after computing geometry metrics and fidelity; the expanded v0.2 benchmark records it immediately after remeshing, before the uniformity check, geometry metrics, and fidelity, so the memory comparison is not perfectly like-for-like.

## Benchmark

The expanded v0.2 suite covers **20 public meshes across 13 scrolls**. Nineteen meshes were measured on the shared Linux machine. The largest mesh, Paris4 `20260701183134-w081-084` (1,223,549 valid input vertices), was measured separately on SCDO-ASUS (Windows 11, Intel Core i5-14400, 64 GB RAM) with the same worker logic: remesh timing only, peak process memory after remeshing, and k=64 surface fidelity. Windows peak RSS is `PeakWorkingSetSize` from `GetProcessMemoryInfo`; the Linux rows use `resource.getrusage`. Runtime and memory for that row are therefore not same-host measurements.

Inputs are the original meshes, or the published flattened meshes for PHerc0172 and PHerc1667. PHerc0332, PHerc0343P, PHerc0800 and PHercMANBp are public meshes without an official normalized comparison, shown as `—`. "Official" is the published `tifxyz_normalized` of the same segment, evaluated at the same target step. The target step is 20 voxels, except PHerc0343P at 19.99 voxels. ±10% is the fraction of edges within ±10% of the target step. CV is the standard deviation of edge length divided by its mean. Angle deviation is the median absolute deviation of corner angles from 90°. Drift is the distance from each output vertex to the input triangulated surface, using the nearest 64 candidate triangles (k=64).

| scroll / segment | input → output vertices | ±10% edges original → official → remesh | edge CV original → official → remesh | median angle deviation (°) original → official → remesh | k=64 drift RMS / max (vx) | time (s) | peak RSS (MB) | skip-if-uniform eligible |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | --- |
| PHerc0814 `20250929040153-auto_grown` | 41,349 → 40,154 | 60.06% → 99.69% → 97.96% | 0.1341 → 0.9076 → 0.0329 | 7.37 → 0.59 → 1.01 | 0.000069 / 0.000270 | 1.05 | 148.5 | no |
| PHerc0139 `20250108000000-w025` | 101,137 → 97,520 | 78.47% → 99.70% → 99.77% | 0.1066 → 0.0311 → 0.0189 | 6.54 → 0.57 → 0.58 | 0.000093 / 0.000342 | 2.73 | 327.9 | no |
| PHerc0139 `20260115000000-w044` | 110,074 → 104,451 | 93.23% → 99.56% → 99.60% | 0.0690 → 0.0220 → 0.0218 | 2.68 → 0.45 → 0.49 | 0.000097 / 0.000336 | 3.25 | 361.2 | no |
| PHerc0500P2 `20250716055232-z_dbg_00505` | 106,576 → 108,328 | 90.19% → 88.55% → 98.98% | 0.7880 → 0.5653 → 0.0292 | 1.89 → 1.45 → 0.42 | 0.000152 / 0.000528 | 1.99 | 321.3 | no |
| PHerc0500P2 `20250919184433-wrap06` | 8,746 → 8,266 | 99.04% → 99.85% → 99.50% | 0.0305 → 0.0152 → 0.0196 | 0.63 → 0.62 → 0.75 | 0.000173 / 0.000569 | 0.30 | 102.7 | yes |
| PHerc0500P2 `20250611153347-z_dbg_00105` | 55,738 → 56,321 | 88.82% → 85.21% → 99.61% | 1.8358 → 1.3157 → 0.0164 | 2.00 → 1.66 → 0.46 | 0.000154 / 0.000505 | 0.93 | 200.8 | no |
| PHerc0841 `20260221022814-auto_grown` | 34,728 → 34,384 | 82.03% → 95.89% → 96.10% | 0.0986 → 0.0567 → 0.0503 | 3.30 → 0.94 → 0.97 | 0.000146 / 0.000513 | 0.57 | 160.3 | no |
| PHerc0841 `20260220213127-w00` | 37,543 → 36,421 | 81.04% → 96.46% → 96.64% | 0.1614 → 0.0522 → 0.0492 | 3.65 → 1.19 → 1.25 | 0.000145 / 0.000521 | 1.04 | 170.1 | no |
| PHerc1447 `20250502182456-auto_grown` | 19,984 → 18,663 | 99.83% → 100.00% → 98.78% | 0.0114 → 0.0044 → 0.0231 | 0.22 → 0.15 → 0.41 | 0.000192 / 0.000768 | 0.67 | 119.9 | yes |
| PHerc1447 `20250703025628-auto_grown` | 24,997 → 23,617 | 99.86% → 99.99% → 98.81% | 0.0085 → 0.0036 → 0.0231 | 0.22 → 0.12 → 0.35 | 0.000109 / 0.000390 | 0.54 | 129.7 | yes |
| PHerc0009B `20250919131352-auto_grown` | 85,177 → 84,083 | 81.74% → 99.18% → 99.32% | 0.1207 → 0.0240 → 0.0281 | 4.02 → 0.57 → 0.59 | 0.000133 / 0.000394 | 1.77 | 283.5 | no |
| PHerc0009B `20250919124917-auto_grown` | 51,973 → 51,734 | 96.70% → 99.73% → 99.73% | 0.0574 → 0.0139 → 0.0264 | 1.39 → 0.28 → 0.34 | 0.000082 / 0.000302 | 1.06 | 195.3 | no |
| PHerc0172 `20251110135803-w067_flatboi` | 452,827 → 449,192 | 99.55% → 99.55% → 99.69% | 0.0214 → 0.0223 → 0.0184 | 0.39 → 0.38 → 0.41 | 0.000121 / 0.000533 | 16.29 | 1327.5 | yes |
| PHerc1667 `20260108140509-w011_flatboi` | 110,590 → 105,445 | 93.46% → 93.21% → 96.45% | 0.0667 → 0.0636 → 0.0486 | 1.42 → 1.38 → 1.21 | 0.000088 / 0.000479 | 2.65 | 329.0 | no |
| PHerc0332 `20240711124827-20240618` | 132,462 → 129,388 | 99.03% → — → 99.77% | 0.0271 → — → 0.0160 | 0.22 → — → 0.49 | 0.000065 / 0.000278 | 3.49 | 343.9 | yes |
| PHerc0343P `20250902170447--3_b2` | 16,485 → 15,985 | 94.46% → — → 98.64% | 0.0588 → — → 0.0272 | 0.39 → — → 0.78 | 0.000061 / 0.000187 | 0.44 | 118.1 | no |
| PHerc0800 `20251028222030-auto_grown` | 8,352 → 8,108 | 98.54% → — → 99.96% | 0.0286 → — → 0.0086 | 0.94 → — → 0.32 | 0.000133 / 0.000507 | 0.56 | 105.2 | yes |
| PHercMANBp `20251220012955-w7` | 76,286 → 76,898 | 85.79% → — → 97.76% | 0.1731 → — → 0.0593 | 2.73 → — → 0.63 | 0.000189 / 0.000814 | 2.06 | 256.7 | no |
| PHercParis4 `20231016151002` | 336,745 → 330,593 | 94.60% → 98.89% → 98.85% | 0.0548 → 0.0271 → 0.0286 | 0.29 → 0.78 → 0.89 | 0.000114 / 0.000535 | 10.33 | 998.6 | no |
| PHercParis4 `20260701183134-w081-084` † | 1,223,549 → 1,910,089 | 20.82% → 96.67% → 96.38% | 0.4446 → 0.1641 → 0.0894 | 17.15 → 1.13 → 1.34 | 0.000158 / 0.001000 | 32.89 | 3092.6 | no |

Times are the remesh only. Nineteen rows are from the shared Linux machine; † marks Paris4 `20260701183134-w081-084`, measured on SCDO-ASUS Windows / 64 GB RAM. Peak RSS is the whole process recorded immediately after remeshing, before the uniformity check, geometry metrics, and fidelity evaluation.

### Summary and limitations

- Across the 20 meshes, the median change in the ±10% fraction is **+5.31 percentage points** (range −1.05 to +75.56). The median relative reduction in edge-length CV is **59.9%** (range −171.8% to +99.1%). Both metrics improved on 18 of 20 meshes; the two exceptions are the already uniform PHerc1447 meshes.
- On the 14 meshes that would not trigger `--skip-if-uniform`, the median ±10% gain is **+11.38 percentage points** (range +2.99 to +75.56), and the median relative CV reduction is **69.0%** (range +27.1% to +99.1%).
- On Paris4 `20260701183134-w081-084`, edges within ±10% rose from 20.82% to 96.38% (official normalized: 96.67%), and edge CV fell from 0.4446 to 0.0894 (official: 0.1641). Median angle deviation fell from 17.15° to 1.34° (official: 1.13°).
- Remeshed meshes have 96.10%–99.96% of edges within ±10%, edge CV 0.0086–0.0894, and median angle deviation 0.32°–1.34°. The upper ends of the CV and angle ranges are Paris4 w081-084. k=64 drift RMS is 0.000061–0.000192 voxel and maximum drift is 0.000187–0.001000 voxel (Paris4 w081-084). Runtime ranges from 0.30 to 32.89 s (84.61 s total across the recorded runs), and peak RSS from 102.7 to 3092.6 MB. The runtime total mixes the shared Linux machine and SCDO-ASUS.
- Remeshing does not win every comparison with the official normalization. Among the 16 meshes with an official comparison, tifxyz-remesh has a lower edge CV on 10 and a lower median angle deviation on 3. The official mesh often has slightly lower angle deviation. Median angle deviation also increased relative to the input on 7 of 20 meshes.
- **`--skip-if-uniform`:** every mesh in this benchmark was remeshed with skipping disabled; the last column only records whether the input meets the default skip criteria. Six meshes qualify. The two PHerc1447 inputs went from 99.83% and 99.86% to 98.78% and 98.81% within ±10%, and their CV rose from 0.0114 to 0.0231 and from 0.0085 to 0.0231. Enabling the option avoids this degradation and saves the remeshing work; those six forced runs took 21.85 s combined (the time saved by actually skipping them was not measured here). The option is off by default.
- The skip rule checks only the ±10% edge fraction and median angle deviation; it does not check edge-length CV or extreme outliers. Three other qualifying meshes (PHerc0172, PHerc0332, PHerc0800) gained further uniformity from remeshing, so skipping is a trade-off. The thresholds can be adjusted with `--uniform-within-10pct` and `--uniform-angle-deg`.
- Output vertices lie on the piecewise-linear input surface up to float32 rounding, but resampling can drop small connected pieces. In v0.1, Paris4 w081-084 kept 34 of 71 connected pieces; pieces smaller than four target cells squared are dropped, with 99.6% source coverage. Drift measures only retained output vertices and does not measure loss of coverage. The large Paris4 w081-084 mesh required 3092.6 MB peak RSS on SCDO-ASUS.

## Downstream CT surface readability

![Downstream CT fiber uniformity](docs/images/downstream_ct_uniformity.png)

We rendered 512×512-pixel CT patches from the public OME-Zarr volumes of three scrolls around the same 3D anchor per scroll, comparing `tifxyz_original`, official `tifxyz_normalized`, and tifxyz-remesh v0.2. Each anchor was chosen from candidate windows as a region with high validity and strong original distortion. Metrics use overlapping 128×128-pixel tiles with a stride of 64; tiles with less than 98% valid pixels or nearly constant intensity are excluded. Fiber frequency CV is the variation across tiles of the mean spectral frequency in the band with periods of 4–32 pixels. fu/fv is the ratio of horizontal to vertical spectral spread. All triples below are **original → official → remesh**.

| scroll | valid tiles | fiber frequency CV | spectral ratio fu/fv | spectral ratio CV | frequency CV reduction vs original / official |
| --- | --- | --- | --- | --- | --- |
| PHercParis4 w081-084 | 49 → 49 → 24 | 0.1570 → 0.0885 → 0.0825 | 2.440 → 1.142 → 1.123 | 0.3791 → 0.2708 → 0.2358 | 47.4% / 6.7% |
| PHerc0814 | 49 → 46 → 46 | 0.1238 → 0.1098 → 0.1074 | 0.603 → 0.703 → 0.710 | 0.2347 → 0.2068 → 0.1850 | 13.2% / 2.1% |
| PHerc0500P2 | 43 → 49 → 35 | 0.1791 → 0.2459 → 0.1031 | 1.459 → 2.062 → 1.581 | 0.3293 → 0.9896 → 0.2889 | 42.5% / 58.1% |

- **PHercParis4 w081-084:** the spectral ratio moves from 2.440 to 1.123, restoring a more even texture scale. Frequency CV falls by 47.4% relative to the original and by 6.7% relative to the official normalized mesh.
- **PHerc0500P2:** the official normalized render contains a large distorted, folded-looking region on the right, which is absent from the remeshed render. Frequency CV falls from 0.2459 (official) to 0.1031 (58.1%), and spectral ratio CV from 0.9896 to 0.2889 (70.8%).
- **PHerc0814:** frequency CV is 13.2% lower than the original, but only 2.1% lower than the official normalized mesh (0.1098 → 0.1074).

<details>
<summary>Additional CT texture metrics</summary>

| scroll | median fiber wavelength (px) | mean spectral log anisotropy | gradient ratio | gradient ratio CV | mean gradient log anisotropy |
| --- | --- | --- | --- | --- | --- |
| PHercParis4 w081-084 | 14.18 → 18.08 → 18.61 | 0.8266 → 0.2014 → 0.1870 | 2.146 → 1.107 → 1.098 | 0.2183 → 0.1942 → 0.1952 | 0.7396 → 0.1548 → 0.1655 |
| PHerc0814 | 11.61 → 11.78 → 11.78 | 0.5338 → 0.3773 → 0.3620 | 0.634 → 0.730 → 0.727 | 0.1460 → 0.1169 → 0.1137 | 0.4670 → 0.3214 → 0.3249 |
| PHerc0500P2 | 17.44 → 15.82 → 17.40 | 0.3847 → 0.6676 → 0.4213 | 1.329 → 1.548 → 1.471 | 0.2793 → 0.4572 → 0.2671 | 0.2811 → 0.4597 → 0.3609 |

The spectral and gradient log anisotropy is the mean absolute logarithm of the corresponding horizontal/vertical ratio; papyrus fibers are naturally anisotropic, so a value of zero is not necessarily ideal.

</details>

Limitations: these are image-based texture-uniformity measures, not a test of ink detection or text transcription; no ink detection model was run. Only one deliberately distorted patch per scroll was analyzed. The valid tile sets differ between variants. The remeshed Paris4 render has a large invalid region on the left and retains only 24 valid tiles, compared with 49 for both other variants; PHerc0500P2 retains 35, compared with 43 and 49. This changes which parts of the surface contribute to the averages. Remeshing gives the lowest frequency CV and spectral ratio CV on all three patches, but not every secondary metric improves: on PHerc0500P2, mean spectral log anisotropy is higher after remeshing than in the original (0.4213 vs 0.3847).

## Figures

Geometry maps for three scrolls. Colour is edge length divided by the 20-voxel target, and corner-angle deviation from 90°.

![Geometry overview](docs/images/geometry_overview_3scrolls.png)

CT surface renders sampled from the public OME-Zarr volumes. Each panel is a maximum projection over ±2 voxels along the surface normal, cropped around the same 3D anchor.

![Paris4 CT](docs/images/ct_surface_paris4_w081.png)

![PHerc0814 CT](docs/images/ct_surface_pherc0814.png)

![PHerc0500P2 CT](docs/images/ct_surface_pherc0500p2.png)

Paris4 intermediate coordinates are in a frame that maps to the 2.400 µm volume `20260411134726` by multiplication by 4. PHerc0814 intermediates are already in the 9.362 µm volume `20250804134230`. PHerc0500P2 intermediates match the 4.317 µm volume `20250528085330`.

## Demo and reproduction

The meshes used here are cached locally under `sample_data/` (not included in git). With those directories present:

```bash
python examples/run_demo.py
python benchmarks/bench_v02_suite.py
python examples/downstream_ct_analysis.py
python examples/make_downstream_figure.py
```

`examples/run_demo.py` writes the four geometry and CT figures above. The CT scripts download only the OME-Zarr chunks touched by each rendered patch and keep them in memory.

The multi-scroll benchmark reads 16 meshes from `sample_data/variants/` and four additional meshes from a sibling directory `../vesuvius-scope/tifxyz/`; set `TIFXYZ_EXTRA_DIR` to use another location for those four. Directory names are listed in `benchmarks/bench_v02_suite.py`. Generated benchmark JSON files are not tracked in git. The CT figure script reads the metrics and cached patches under `/tmp/` written by `examples/downstream_ct_analysis.py`; the CT analysis also reuses existing remeshed surfaces in `/tmp/` when present (including `/tmp/paris4_w081_v02`), so remove those caches to regenerate every surface.

## Tests

```bash
pytest -q
```

v0.2.0: 25 tests passed.

## License

MIT. Copyright 2026 Ying Zhang.
