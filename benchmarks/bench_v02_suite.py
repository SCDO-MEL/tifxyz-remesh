#!/usr/bin/env python3
"""Run 20-mesh multi-scroll benchmark across 13 distinct public Vesuvius scrolls."""
import json, os, shutil, subprocess, sys
from pathlib import Path

PY = sys.executable
WORKER = str(Path(__file__).resolve().parent / "_bench_v02_worker.py")
ROOT = Path(__file__).resolve().parents[1]
V = ROOT / "sample_data" / "variants"
S = Path(os.environ.get("TIFXYZ_EXTRA_DIR", str(ROOT.parent / "vesuvius-scope" / "tifxyz")))
TMP = Path("/tmp/bench_v02_out")
TMP.mkdir(parents=True, exist_ok=True)
OUT_JSON = ROOT / "benchmarks" / "v02_20mesh_benchmark.json"

CASES = [
    ("PHerc0814", "20250929040153-auto_grown", V / "07_PHerc0814_tifxyz", V / "08_PHerc0814_tifxyz-normalized"),
    ("PHerc0139", "20250108000000-w025", V / "13_PHerc0139_tifxyz", V / "14_PHerc0139_tifxyz-normalized"),
    ("PHerc0139", "20260115000000-w044", V / "15_PHerc0139_tifxyz", V / "16_PHerc0139_tifxyz-normalized"),
    ("PHerc0500P2", "20250716055232-z_dbg_00505", V / "21_PHerc0500P2_tifxyz", V / "22_PHerc0500P2_tifxyz-normalized"),
    ("PHerc0500P2", "20250919184433-wrap06", V / "19_PHerc0500P2_tifxyz", V / "20_PHerc0500P2_tifxyz-normalized"),
    ("PHerc0500P2", "20250611153347-z_dbg_00105", V / "23_PHerc0500P2_tifxyz", V / "24_PHerc0500P2_tifxyz-normalized"),
    ("PHerc0841", "20260221022814-auto_grown", V / "25_PHerc0841_tifxyz", V / "26_PHerc0841_tifxyz-normalized"),
    ("PHerc0841", "20260220213127-w00", V / "27_PHerc0841_tifxyz", V / "28_PHerc0841_tifxyz-normalized"),
    ("PHerc1447", "20250502182456-auto_grown", V / "31_PHerc1447_tifxyz", V / "32_PHerc1447_tifxyz-normalized"),
    ("PHerc1447", "20250703025628-auto_grown", V / "33_PHerc1447_tifxyz", V / "34_PHerc1447_tifxyz-normalized"),
    ("PHerc0009B", "20250919131352-auto_grown", V / "37_PHerc0009B_tifxyz", V / "38_PHerc0009B_tifxyz-normalized"),
    ("PHerc0009B", "20250919124917-auto_grown", V / "39_PHerc0009B_tifxyz", V / "40_PHerc0009B_tifxyz-normalized"),
    ("PHerc0172", "20251110135803-w067_flatboi", V / "43_PHerc0172_tifxyz-flattened", V / "44_PHerc0172_tifxyz-normalized"),
    ("PHerc1667", "20260108140509-w011_flatboi", V / "49_PHerc1667_tifxyz-flattened", V / "50_PHerc1667_tifxyz-normalized"),
    ("PHerc0332", "20240711124827-20240618", S / "PHerc0332__20240711124827-20240618142020", None),
    ("PHerc0343P", "20250902170447--3_b2", S / "PHerc0343P__20250902170447--3_b2", None),
    ("PHerc0800", "20251028222030-auto_grown", S / "PHerc0800__20251028222030-auto_grown_20251028222030940", None),
    ("PHercMANBp", "20251220012955-w7", S / "PHercMANBp__20251220012955-w7_20251220012955200", None),
    ("PHercParis4", "20231016151002", V / "05_PHercParis4_tifxyz", V / "06_PHercParis4_tifxyz-normalized"),
    ("PHercParis4", "20260701183134-w081-084", V / "01_PHercParis4_tifxyz", V / "02_PHercParis4_tifxyz-normalized"),
]

rows = []
for idx, (scroll, seg, src, norm) in enumerate(CASES, 1):
    out_dir = TMP / f"{idx:02d}_{scroll}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    r1 = subprocess.run(
        [PY, WORKER, "remesh", scroll, seg, str(src), str(norm) if norm else "-", str(out_dir)],
        capture_output=True, text=True,
    )
    if r1.returncode != 0:
        print(f"[{idx:02d}/20] FAILED remesh {scroll} {seg}: rc={r1.returncode} {r1.stderr.strip()}", flush=True)
        continue
    row = json.loads(r1.stdout.strip())
    r2 = subprocess.run(
        [PY, WORKER, "fidelity", str(src), str(out_dir)],
        capture_output=True, text=True,
    )
    if r2.returncode == 0:
        row.update(json.loads(r2.stdout.strip()))
    else:
        print(f"  fidelity failed rc={r2.returncode}: {r2.stderr.strip()}", flush=True)
    shutil.rmtree(out_dir, ignore_errors=True)
    rows.append(row)
    OUT_JSON.write_text(json.dumps(rows, indent=2) + "\n")
    norm_s = f"{row['norm_w10']:.3f}" if row["norm_w10"] is not None else "  -  "
    print(
        f"[{idx:02d}/20] {scroll:12s} {seg:28s} | n={row['valid_in']:7d} | "
        f"w10: {row['orig_w10']:.3f} -> {norm_s} -> {row['rem_w10']:.3f} | "
        f"cv: {row['orig_cv']:.3f} -> {row['rem_cv']:.3f} | "
        f"drift_max={row.get('drift_max', -1):.5f} | {row['time_s']:5.2f}s {row['rss_mb']:6.1f}MB | skip={row['skip_if_uniform']}",
        flush=True,
    )
print(f"DONE: {len(rows)}/20 meshes saved to {OUT_JSON}", flush=True)
