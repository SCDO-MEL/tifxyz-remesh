#!/usr/bin/env python3
"""Quantitative downstream CT surface readability & fiber-uniformity analysis.

Streams matched CT surface regions from public Vesuvius Challenge OME-Zarr volumes
for tifxyz_original, official tifxyz_normalized, and tifxyz-remesh (v0.2), then
measures purely image-based spatial-frequency and gradient-anisotropy uniformity
across 128x128 tiles.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "src"))

from render_surface import render_patch
from zarr_reader import OmeZarrLevel
from tifxyz_remesh.io import TifxyzSurface, read_tifxyz, write_tifxyz
from tifxyz_remesh.remesh import remesh_surface

V = ROOT / "sample_data" / "variants"
OUT_CACHE = Path("/tmp/v02_ct_meshes")
OUT_CACHE.mkdir(parents=True, exist_ok=True)


def scaled(s: TifxyzSurface, f: float) -> TifxyzSurface:
    if f == 1.0:
        return s
    return TifxyzSurface(
        xyz=np.where(s.valid[..., None], s.xyz * f, -1.0).astype(np.float32),
        valid=s.valid,
        scale=(s.scale[0] / f, s.scale[1] / f),
        meta=s.meta,
    )


def find_distorted_anchor(orig: TifxyzSurface, half: int = 16):
    """Find an interior anchor with high validity and real local stretch/shear in orig."""
    xyz, valid = orig.xyz, orig.valid
    step = float(np.sqrt(orig.step[0] * orig.step[1]))
    eh = np.linalg.norm(xyz[:, 1:] - xyz[:, :-1], axis=-1)
    ev = np.linalg.norm(xyz[1:, :] - xyz[:-1, :], axis=-1)
    rr, cc = np.nonzero(valid)
    n_cand = min(200, len(rr))
    idx = np.linspace(0, len(rr) - 1, n_cand).astype(int)
    best = None
    for k in idx:
        r0, c0 = int(rr[k]), int(cc[k])
        if r0 < half or c0 < half or r0 + half >= valid.shape[0] or c0 + half >= valid.shape[1]:
            continue
        win = valid[r0 - half : r0 + half, c0 - half : c0 + half]
        frac = float(win.mean())
        if frac < 0.96:
            continue
        wh = eh[r0 - half : r0 + half, c0 - half : c0 + half - 1]
        wv = ev[r0 - half : r0 + half - 1, c0 - half : c0 + half]
        vh = win[:, :-1] & win[:, 1:]
        vv = win[:-1, :] & win[1:, :]
        ratios = np.concatenate([wh[vh] / step, wv[vv] / step])
        if len(ratios) < 50:
            continue
        dist = float(np.mean(np.abs(ratios - 1.0)))
        if best is None or dist > best[0]:
            best = (dist, r0, c0, frac)
    if best is None:
        for k in idx:
            r0, c0 = int(rr[k]), int(cc[k])
            win = valid[max(r0 - half, 0) : r0 + half, max(c0 - half, 0) : c0 + half]
            frac = float(win.mean()) if win.size else 0.0
            if best is None or frac > best[0]:
                best = (frac, r0, c0, frac)
    return orig.xyz[best[1], best[2]].copy(), best


def tile_ct_metrics(img: np.ndarray, tile: int = 128, stride: int = 64):
    """Compute purely image-based spatial frequency & gradient isotropy metrics over tiles."""
    H, W = img.shape
    hann1d = np.hanning(tile)
    win2d = np.outer(hann1d, hann1d)
    freqs = np.fft.fftfreq(tile)
    FY, FX = np.meshgrid(freqs, freqs, indexing="ij")
    FR = np.hypot(FX, FY)
    band = (FR >= 1.0 / 32.0) & (FR <= 1.0 / 4.0)

    f_dom_list = []
    spec_aniso_list = []
    grad_aniso_list = []
    log_spec_dev = []
    log_grad_dev = []

    for r in range(0, H - tile + 1, stride):
        for c in range(0, W - tile + 1, stride):
            patch = img[r : r + tile, c : c + tile]
            if np.mean(np.isfinite(patch)) < 0.98:
                continue
            med = float(np.nanmedian(patch))
            p = np.where(np.isfinite(patch), patch, med)
            p = p - p.mean()
            std = float(p.std())
            if std < 1e-3:
                continue
            p = p / std

            F2 = np.abs(np.fft.fft2(p * win2d)) ** 2
            Pb = F2[band]
            psum = float(Pb.sum())
            if psum <= 0:
                continue
            f_dom = float((FR[band] * Pb).sum() / psum)
            fx2 = float(((FX[band] ** 2) * Pb).sum() / psum)
            fy2 = float(((FY[band] ** 2) * Pb).sum() / psum)
            spec_ratio = float(np.sqrt(max(fx2, 1e-12) / max(fy2, 1e-12)))

            gx = 0.5 * (p[1:-1, 2:] - p[1:-1, :-2])
            gy = 0.5 * (p[2:, 1:-1] - p[:-2, 1:-1])
            rx = float(np.sqrt(np.mean(gx ** 2)))
            ry = float(np.sqrt(np.mean(gy ** 2)))
            grad_ratio = rx / max(ry, 1e-12)

            f_dom_list.append(f_dom)
            spec_aniso_list.append(spec_ratio)
            grad_aniso_list.append(grad_ratio)
            log_spec_dev.append(abs(np.log(spec_ratio)))
            log_grad_dev.append(abs(np.log(grad_ratio)))

    f_arr = np.array(f_dom_list)
    sa_arr = np.array(spec_aniso_list)
    ga_arr = np.array(grad_aniso_list)
    return {
        "n_tiles": int(len(f_arr)),
        "freq_mean": float(f_arr.mean()) if len(f_arr) else float("nan"),
        "freq_cv": float(f_arr.std() / f_arr.mean()) if len(f_arr) else float("nan"),
        "wavelength_px_median": float(1.0 / np.median(f_arr)) if len(f_arr) else float("nan"),
        "spec_ratio_mean": float(sa_arr.mean()) if len(sa_arr) else float("nan"),
        "spec_ratio_cv": float(sa_arr.std() / sa_arr.mean()) if len(sa_arr) else float("nan"),
        "spec_log_aniso_mean": float(np.mean(log_spec_dev)) if len(log_spec_dev) else float("nan"),
        "grad_ratio_mean": float(ga_arr.mean()) if len(ga_arr) else float("nan"),
        "grad_ratio_cv": float(ga_arr.std() / ga_arr.mean()) if len(ga_arr) else float("nan"),
        "grad_log_aniso_mean": float(np.mean(log_grad_dev)) if len(log_grad_dev) else float("nan"),
        "spec_ratios": [round(float(x), 4) for x in sa_arr],
        "grad_ratios": [round(float(x), 4) for x in ga_arr],
        "freqs": [round(float(x), 5) for x in f_arr],
    }


SCROLLS = [
    {
        "label": "PHerc0814",
        "slug": "pherc0814",
        "orig": "07_PHerc0814_tifxyz",
        "norm": "08_PHerc0814_tifxyz-normalized",
        "remesh_cache": str(OUT_CACHE / "pherc0814"),
        "volume": "PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr",
        "level": 0,
        "coord_scale": 1.0,
    },
    {
        "label": "PHerc0500P2",
        "slug": "pherc0500p2",
        "orig": "21_PHerc0500P2_tifxyz",
        "norm": "22_PHerc0500P2_tifxyz-normalized",
        "remesh_cache": str(OUT_CACHE / "pherc0500p2"),
        "volume": "PHerc0500P2/volumes/20250528085330-4.317um-1.2m-111keV-masked.zarr",
        "level": 1,
        "coord_scale": 1.0,
    },
    {
        "label": "PHercParis4 w081-084",
        "slug": "paris4_w081",
        "orig": "01_PHercParis4_tifxyz",
        "norm": "02_PHercParis4_tifxyz-normalized",
        "remesh_cache": "/tmp/paris4_w081_v02",
        "volume": "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr",
        "level": 2,
        "coord_scale": 4.0,
    },
]

results = []
for sc in SCROLLS:
    t0 = time.perf_counter()
    print(f"=== {sc['label']} ===", flush=True)
    orig_raw = read_tifxyz(V / sc["orig"])
    rc_path = Path(sc["remesh_cache"])
    if not (rc_path / "x.tif").is_file():
        r = remesh_surface(orig_raw)
        write_tifxyz(rc_path, r.xyz, r.valid, r.scale, r.meta, overwrite=True)
        del r
    orig_s = scaled(orig_raw, sc["coord_scale"])
    del orig_raw
    anchor, ainfo = find_distorted_anchor(orig_s, half=16)
    print(f"  anchor dist={ainfo[0]:.3f} rc=({ainfo[1]},{ainfo[2]})", flush=True)

    vol = OmeZarrLevel(sc["volume"], sc["level"])
    size_vox = 512
    entry = {
        "label": sc["label"],
        "slug": sc["slug"],
        "size_vox": size_vox,
        "anchor_dist": round(float(ainfo[0]), 3),
        "variants": {},
    }

    paths = [
        ("original", None),
        ("official_normalized", V / sc["norm"]),
        ("tifxyz_remesh", rc_path),
    ]
    for key, p in paths:
        surf = orig_s if p is None else scaled(read_tifxyz(p), sc["coord_scale"])
        img, rc, d = render_patch(surf, anchor, vol, size_vox=size_vox, level=sc["level"])
        if p is not None:
            del surf
        m = tile_ct_metrics(img, tile=128, stride=64)
        np.save(OUT_CACHE / f"{sc['slug']}_{key}.npy", img.astype(np.float32))
        entry["variants"][key] = m
        print(
            f"  {key:20s} | tiles={m['n_tiles']:2d} | freq_cv={m['freq_cv']:.4f} | "
            f"spec_ratio={m['spec_ratio_mean']:.3f} (cv={m['spec_ratio_cv']:.4f}, log_dev={m['spec_log_aniso_mean']:.3f}) | "
            f"grad_ratio={m['grad_ratio_mean']:.3f} (log_dev={m['grad_log_aniso_mean']:.3f})",
            flush=True,
        )
    del orig_s, vol
    gc.collect()
    entry["wall_s"] = round(time.perf_counter() - t0, 1)
    results.append(entry)

out_json = ROOT / "benchmarks" / "downstream_ct_metrics.json"
out_json.write_text(json.dumps(results, indent=2) + "\n")
print("Saved", out_json, flush=True)
