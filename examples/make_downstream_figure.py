#!/usr/bin/env python3
"""Render publication-grade downstream CT fiber-uniformity figure from cached patches & metrics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path("/tmp/v02_ct_meshes")
METRICS_PATH = ROOT / "benchmarks" / "downstream_ct_metrics.json"
OUT_IMG = ROOT / "docs" / "images" / "downstream_ct_uniformity.png"

data = json.loads(METRICS_PATH.read_text())
# Order: Paris4 w081-084 (most dramatic visual stretch), PHerc0814, PHerc0500P2
order = ["paris4_w081", "pherc0814", "pherc0500p2"]
by_slug = {d["slug"]: d for d in data}
rows_data = [by_slug[s] for s in order]

VARIANTS = [
    ("original", "Original tifxyz", "#d95f02"),
    ("official_normalized", "Official normalized", "#7570b3"),
    ("tifxyz_remesh", "tifxyz-remesh (v0.2)", "#1b9e77"),
]

fig = plt.figure(figsize=(17.5, 11.8), dpi=180, facecolor="white")
gs = GridSpec(
    3, 4,
    figure=fig,
    width_ratios=[1.0, 1.0, 1.0, 1.25],
    wspace=0.18,
    hspace=0.34,
    left=0.045,
    right=0.98,
    top=0.855,
    bottom=0.06,
)

fig.suptitle(
    "Downstream CT Surface Readability: Papyrus Fiber Spatial-Frequency & Spectral Isotropy (128x128 px Tiles)",
    fontsize=15,
    fontweight="bold",
    y=0.968,
)
fig.text(
    0.5,
    0.932,
    "Matched 512x512 px CT patches streamed from public OME-Zarr volumes (black = invalid/tear mask). Lower CV = more consistent fiber scale across the sheet.",
    ha="center",
    fontsize=10.5,
    color="#444444",
)

for r_idx, row in enumerate(rows_data):
    slug = row["slug"]
    label = row["label"]

    # Compute shared intensity percentile across the 3 variants for fair visual comparison
    imgs = {}
    vals_all = []
    for key, _, _ in VARIANTS:
        im = np.load(CACHE / f"{slug}_{key}.npy")
        imgs[key] = im
        fin = im[np.isfinite(im)]
        if len(fin):
            vals_all.append(fin)
    cat = np.concatenate(vals_all)
    vmin, vmax = np.percentile(cat, [1.5, 98.5])

    for c_idx, (key, vtitle, color) in enumerate(VARIANTS):
        ax = fig.add_subplot(gs[r_idx, c_idx])
        im = imgs[key]
        disp = np.where(np.isfinite(im), im, vmin)
        ax.imshow(disp, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
        m = row["variants"][key]
        ax.set_title(
            f"{vtitle}\nfreq CV={m['freq_cv']:.3f}  |  fu/fv={m['spec_ratio_mean']:.2f}",
            fontsize=9.8,
            fontweight="bold" if key == "tifxyz_remesh" else "normal",
            color="#111111",
            pad=5,
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.0 if key == "tifxyz_remesh" else 1.2)
        ax.set_xticks([])
        ax.set_yticks([])
        if c_idx == 0:
            ax.set_ylabel(label, fontsize=11, fontweight="bold", labelpad=8)

    # Column 4: grouped bar chart of freq_cv and spec_ratio_cv
    ax_bar = fig.add_subplot(gs[r_idx, 3])
    metrics_x = np.arange(2)
    width = 0.25
    ymax = 0.0
    for j, (key, vtitle, color) in enumerate(VARIANTS):
        m = row["variants"][key]
        vals = [m["freq_cv"], m["spec_ratio_cv"]]
        ymax = max(ymax, max(vals))
        bars = ax_bar.bar(
            metrics_x + (j - 1) * width,
            vals,
            width=width * 0.92,
            color=color,
            label=vtitle if r_idx == 0 else None,
            edgecolor="#222222",
            linewidth=0.6,
        )
        for bar, val in zip(bars, vals):
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + ymax * 0.025,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold" if key == "tifxyz_remesh" else "normal",
                color="#111111",
            )
    ax_bar.set_xticks(metrics_x)
    ax_bar.set_xticklabels(["Fiber Freq CV\n(lower = better)", "Spectral fu/fv CV\n(lower = better)"], fontsize=9.0)
    ax_bar.set_ylim(0, ymax * 1.30)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bar.set_axisbelow(True)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.tick_params(axis="y", labelsize=8.5)
    if r_idx == 0:
        ax_bar.set_title("2D FFT Uniformity Metrics (lower is better)", fontsize=9.8, fontweight="bold", pad=8)
        ax_bar.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.9)

OUT_IMG.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_IMG, dpi=180)
plt.close(fig)
print("Saved", OUT_IMG)
