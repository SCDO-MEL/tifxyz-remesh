"""Geometry overview: edge-length ratio and angle-deviation maps."""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


def edge_ratio_map(xyz, valid, step):
    eh = np.linalg.norm(xyz[:, 1:] - xyz[:, :-1], axis=-1) / step
    ev = np.linalg.norm(xyz[1:] - xyz[:-1], axis=-1) / step
    mh = valid[:, 1:] & valid[:, :-1]
    mv = valid[1:] & valid[:-1]
    acc = np.zeros(valid.shape)
    cnt = np.zeros(valid.shape)
    acc[:, :-1] += np.where(mh, eh, 0); cnt[:, :-1] += mh
    acc[:, 1:] += np.where(mh, eh, 0); cnt[:, 1:] += mh
    acc[:-1] += np.where(mv, ev, 0); cnt[:-1] += mv
    acc[1:] += np.where(mv, ev, 0); cnt[1:] += mv
    out = np.where((cnt > 0) & valid, acc / np.maximum(cnt, 1), np.nan)
    return out


def angle_map(xyz, valid):
    rows, cols = valid.shape
    u = np.full((rows, cols, 3), np.nan)
    w = np.full((rows, cols, 3), np.nan)
    u[:, :-1] = xyz[:, 1:] - xyz[:, :-1]
    w[:-1] = xyz[1:] - xyz[:-1]
    ok = valid.copy()
    ok[:, :-1] &= valid[:, 1:]
    ok[:-1] &= valid[1:]
    ok[:, -1] = False
    ok[-1] = False
    nu = np.linalg.norm(u, axis=-1)
    nw = np.linalg.norm(w, axis=-1)
    cos = np.einsum("ijk,ijk->ij", np.nan_to_num(u), np.nan_to_num(w)) / np.maximum(nu * nw, 1e-12)
    ang = np.abs(np.degrees(np.arccos(np.clip(cos, -1, 1))) - 90)
    return np.where(ok, ang, np.nan)


def overview(cases, path, step=20.0):
    """cases: list of (scroll label, [(column title, surface), ...])."""
    ncol = max(len(c[1]) for c in cases)
    fig, axes = plt.subplots(2 * len(cases), ncol, figsize=(4.3 * ncol, 3.6 * 2 * len(cases)), squeeze=False)
    norm = TwoSlopeNorm(vmin=0.6, vcenter=1.0, vmax=1.4)
    for i, (label, cols) in enumerate(cases):
        for j, (title, s) in enumerate(cols):
            er = edge_ratio_map(s.xyz, s.valid, step)
            an = angle_map(s.xyz, s.valid)
            a0 = axes[2 * i][j]
            a1 = axes[2 * i + 1][j]
            im0 = a0.imshow(er, cmap="coolwarm", norm=norm, interpolation="nearest")
            im1 = a1.imshow(an, cmap="magma", vmin=0, vmax=30, interpolation="nearest")
            a0.set_title(f"{label}\n{title}", fontsize=10)
            for a in (a0, a1):
                a.set_xticks([]); a.set_yticks([])
            if j == 0:
                a0.set_ylabel("edge length / target", fontsize=9)
                a1.set_ylabel("angle deviation (deg)", fontsize=9)
        for j in range(len(cols), ncol):
            axes[2 * i][j].axis("off"); axes[2 * i + 1][j].axis("off")
    fig.subplots_adjust(right=0.89)
    cax0 = fig.add_axes([0.91, 0.56, 0.018, 0.30])
    cax1 = fig.add_axes([0.91, 0.14, 0.018, 0.30])
    fig.colorbar(im0, cax=cax0, label="edge / target step")
    fig.colorbar(im1, cax=cax1, label="|angle - 90| (deg)")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
