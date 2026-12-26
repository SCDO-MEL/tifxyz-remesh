#!/usr/bin/env python3
"""Reproduce the Phase 2 figures.

Reads cached public tifxyz meshes under sample_data/ and streams only the OME-Zarr
chunks touched by the rendered surface patches.

    python examples/run_demo.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "src"))

from geometry_figure import overview  # noqa: E402
from render_surface import render_patch  # noqa: E402
from zarr_reader import OmeZarrLevel  # noqa: E402
from tifxyz_remesh.io import TifxyzSurface, read_tifxyz  # noqa: E402

V = ROOT / "sample_data" / "variants"
O = ROOT / "benchmarks" / "outputs"
IMG = ROOT / "docs" / "images"

SCROLLS = [
    {
        "label": "PHercParis4 w081-084",
        "slug": "paris4_w081",
        "orig": "01_PHercParis4_tifxyz",
        "norm": "02_PHercParis4_tifxyz-normalized",
        "remesh": "Paris4_w081",
        "volume": "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr",
        "level": 2,
        "coord_scale": 4.0,
        "volume_note": "2.400 um volume, pyramid level 2 (~9.6 um); mesh coordinates x4",
    },
    {
        "label": "PHerc0814",
        "slug": "pherc0814",
        "orig": "07_PHerc0814_tifxyz",
        "norm": "08_PHerc0814_tifxyz-normalized",
        "remesh": "PHerc0814",
        "volume": "PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr",
        "level": 0,
        "coord_scale": 1.0,
        "volume_note": "9.362 um volume, level 0",
    },
    {
        "label": "PHerc0500P2",
        "slug": "pherc0500p2",
        "orig": "21_PHerc0500P2_tifxyz",
        "norm": "22_PHerc0500P2_tifxyz-normalized",
        "remesh": "PHerc0500P2",
        "volume": "PHerc0500P2/volumes/20250528085330-4.317um-1.2m-111keV-masked.zarr",
        "level": 1,
        "coord_scale": 1.0,
        "volume_note": "4.317 um volume, pyramid level 1 (~8.6 um)",
    },
]


def scaled(s: TifxyzSurface, f: float) -> TifxyzSurface:
    if f == 1.0:
        return s
    return TifxyzSurface(xyz=np.where(s.valid[..., None], s.xyz * f, -1.0), valid=s.valid,
                         scale=(s.scale[0] / f, s.scale[1] / f), meta=s.meta)


def interior_anchor(s: TifxyzSurface, half: int = 14):
    best = None
    rr, cc = np.nonzero(s.valid)
    for k in np.linspace(0, len(rr) - 1, 80).astype(int):
        r0, c0 = int(rr[k]), int(cc[k])
        win = s.valid[max(r0 - half, 0):r0 + half, max(c0 - half, 0):c0 + half]
        frac = float(win.mean()) if win.size else 0.0
        if best is None or frac > best[0]:
            best = (frac, r0, c0)
        if frac > 0.98:
            break
    return s.xyz[best[1], best[2]], best[0]


def geometry():
    cases = []
    for sc in SCROLLS:
        cases.append((sc["label"], [
            ("original tifxyz", read_tifxyz(V / sc["orig"])),
            ("official tifxyz_normalized", read_tifxyz(V / sc["norm"])),
            ("tifxyz-remesh", read_tifxyz(O / f"{sc['remesh']}.tifxyz")),
        ]))
    out = IMG / "geometry_overview_3scrolls.png"
    overview(cases, out)
    print("wrote", out)


def ct_figures(size_vox: int = 512):
    for sc in SCROLLS:
        surfs = [
            ("original tifxyz", scaled(read_tifxyz(V / sc["orig"]), sc["coord_scale"])),
            ("official tifxyz_normalized", scaled(read_tifxyz(V / sc["norm"]), sc["coord_scale"])),
            ("tifxyz-remesh", scaled(read_tifxyz(O / f"{sc['remesh']}.tifxyz"), sc["coord_scale"])),
        ]
        anchor, frac = interior_anchor(surfs[1][1])
        vol = OmeZarrLevel(sc["volume"], sc["level"])
        fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.6))
        for ax, (title, s) in zip(axes, surfs):
            img, rc, d = render_patch(s, anchor, vol, size_vox=size_vox, level=sc["level"])
            v = img[np.isfinite(img)]
            lo, hi = np.percentile(v, [1, 99])
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_title(f"{sc['label']}\n{title}", fontsize=11)
            ax.axis("off")
            print(sc["slug"], title, img.shape, "finite", round(float(np.isfinite(img).mean()), 3), "anchor", round(d, 2))
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.text(
            0.01, 0.985,
            f"{sc['label']}  |  CT surface, max over +/-2 voxels along the normal  |  {sc['volume_note']}",
            ha="left", va="top", fontsize=10,
        )
        out = IMG / f"ct_surface_{sc['slug']}.png"
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print("wrote", out, "chunks", len(vol._cache), "MB", round(vol.bytes_downloaded / 1e6, 1), "anchor_valid", round(frac, 3))


def main():
    IMG.mkdir(parents=True, exist_ok=True)
    geometry()
    ct_figures()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
