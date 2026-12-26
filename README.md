# tifxyz-remesh

Surface-preserving equidistant (near-isometric) re-gridding of Vesuvius Challenge **tifxyz** surfaces.

Input and output are standard tifxyz directories (`x.tif`, `y.tif`, `z.tif`, `meta.json`, optional `mask.tif`), so results load in VC3D and `vesuvius` without conversion.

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

## Python API

```python
from tifxyz_remesh import read_tifxyz, remesh_surface, remesh_directory

surface = read_tifxyz("segment.tifxyz")
result = remesh_surface(surface, step=20.0, skip_if_uniform=True)
remesh_directory("segment.tifxyz", "segment_remesh.tifxyz", step=20.0)
```

## Benchmark

Eight public meshes from seven scrolls. Inputs are `tifxyz_original`. The target step is the declared 20 voxels. "Official" is the published `tifxyz_normalized` of the same segment, measured at the same 20-voxel step. Drift is the distance from remeshed vertices to the input triangulated surface, using 64 candidate triangles.

| mesh | ±10% edges original → official → remesh | edge CV original → official → remesh | median angle deviation (°) original → official → remesh | drift RMS / max (vx) | time (s) | peak RSS (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| Paris4 w081-084 | 0.208 → 0.967 → 0.964 | 0.445 → 0.164 → 0.089 | 17.15 → 1.13 → 1.34 | 0.0002 / 0.001 | 154 | 4132 |
| Paris4 20231016151002 | 0.946 → 0.989 → 0.989 | 0.055 → 0.027 → 0.029 | 0.29 → 0.78 → 0.89 | 0.0001 / 0.0005 | 47 | 1247 |
| PHerc0814 | 0.601 → 0.997 → 0.980 | 0.134 → 0.908 → 0.033 | 7.37 → 0.59 → 1.01 | 0.0001 / 0.0003 | 7.1 | 208 |
| PHerc0139 | 0.785 → 0.997 → 0.998 | 0.107 → 0.031 → 0.019 | 6.54 → 0.57 → 0.58 | 0.0001 / 0.0003 | 10.4 | 400 |
| PHerc0500P2 | 0.902 → 0.886 → 0.990 | 0.788 → 0.565 → 0.029 | 1.89 → 1.45 → 0.42 | 0.0002 / 0.0005 | 11.3 | 404 |
| PHerc0841 | 0.820 → 0.959 → 0.961 | 0.099 → 0.057 → 0.050 | 3.30 → 0.94 → 0.97 | 0.0001 / 0.0005 | 3.9 | 192 |
| PHerc1447 (already uniform) | 0.998 → 1.000 → 0.988 | 0.011 → 0.004 → 0.023 | 0.22 → 0.15 → 0.41 | 0.0002 / 0.0008 | 2.4 | 149 |
| PHerc0009B | 0.817 → 0.992 → 0.993 | 0.121 → 0.024 → 0.028 | 4.02 → 0.57 → 0.59 | 0.0001 / 0.0004 | 10.3 | 347 |

Times are the remesh only, on a shared CPU machine. Peak RSS is the whole process, including metric computation.

On the distorted originals, remeshing raises the fraction of edges within ±10% and lowers shear. On PHerc0814 and PHerc0500P2 it also removes the outlier edges that remain in the official normalized meshes (CV 0.908 → 0.033 and 0.565 → 0.029). Surface drift stays below 0.001 voxel. PHerc1447 is the control: it is already uniform, and remeshing it without `--skip-if-uniform` makes ±5% slightly worse.

## Figures

Geometry maps for three scrolls. Colour is edge length divided by the 20-voxel target, and corner-angle deviation from 90°.

![Geometry overview](docs/images/geometry_overview_3scrolls.png)

CT surface renders sampled from the public OME-Zarr volumes. Each panel is a maximum projection over ±2 voxels along the surface normal, cropped around the same 3D anchor.

![Paris4 CT](docs/images/ct_surface_paris4_w081.png)

![PHerc0814 CT](docs/images/ct_surface_pherc0814.png)

![PHerc0500P2 CT](docs/images/ct_surface_pherc0500p2.png)

Paris4 intermediate coordinates are in a frame that maps to the 2.400 µm volume `20260411134726` by multiplication by 4. PHerc0814 intermediates are already in the 9.362 µm volume `20250804134230`. PHerc0500P2 intermediates match the 4.317 µm volume `20250528085330`.

## Demo

The meshes used here are cached locally under `sample_data/` (not included in git). With those directories present:

```bash
python examples/run_demo.py
```

The script writes the figures above. It downloads only the OME-Zarr chunks touched by each rendered patch and keeps them in memory.

## Tests

```bash
pytest -q
```

## License

MIT. Copyright 2026 Ying Zhang.
