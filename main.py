"""
main.py -- CROOKS MARKET FREE ENERGY LANDSCAPE
================================================
Master orchestrator for the full pipeline.

Chains the four modules in sequence:
    MODULE 1: fetch_all()           -- synthetic GARCH data with stress regimes
    MODULE 2: compute_crooks_surface()  -- Crooks fluctuation theorem engine
    MODULE 3: render_static()       -- 1920x1080 Bloomberg-Dark static PNG
    MODULE 4: render_animation()    -- 120-frame cinematic GIF

Each module is timed and produces diagnostic output.

References:
    Crooks, G.E. (1999) Phys. Rev. E 60, 2721
    Jarzynski, C. (1997) Phys. Rev. Lett. 78, 2690
"""

import time
import os
import numpy as np
from config import CONFIG


def _banner(msg):
    """Print a styled banner for each module."""
    w = 70
    print()
    print("=" * w)
    print(f"  {msg}")
    print("=" * w)


def main():
    t_total = time.time()

    _banner("CROOKS FREE ENERGY LANDSCAPE  |  FULL PIPELINE")
    print(f"  Output directory : {os.path.abspath(CONFIG['OUT_DIR'])}")
    print(f"  T = {CONFIG['T_DAYS']} days | Window = {CONFIG['WINDOW_SIZE']} | "
          f"Grid = {CONFIG['GRID_N']} | Subsample = {CONFIG['SUBSAMPLE']}")

    # ─────────────────────────────────────────────────────────────────
    # MODULE 1 : DATA
    # ─────────────────────────────────────────────────────────────────
    _banner("MODULE 1 : DATA GENERATION")
    t0 = time.time()

    from data import fetch_all
    data_bundle = fetch_all()

    ret = data_bundle["returns"]
    vol = data_bundle["vol_proxy"]
    print(f"    returns : {ret.shape}")
    print(f"    vol range: [{np.nanmin(vol):.4f}, {np.nanmax(vol):.4f}]")
    for s, e, m in data_bundle["stress"]:
        print(f"    Stress regime [{s}:{e}] mult={m}")
    print(f"    Elapsed: {time.time() - t0:.2f}s")

    # ─────────────────────────────────────────────────────────────────
    # MODULE 2 : ENGINE
    # ─────────────────────────────────────────────────────────────────
    _banner("MODULE 2 : CROOKS ENGINE")
    t0 = time.time()

    from engine import compute_crooks_surface
    crooks = compute_crooks_surface(data_bundle)

    dF = crooks["delta_F"]
    dF_raw = crooks["delta_F_raw"]
    dF_J = crooks["delta_F_J"]
    n_valid = int((~np.isnan(dF_raw)).sum())
    N_t = crooks["N_t"]

    print(f"    Surfaces : fwd={crooks['surf_forward'].shape} "
          f"bwd={crooks['surf_backward'].shape}")
    print(f"    W range  : [{crooks['W_grid'][0]:.3f}, "
          f"{crooks['W_grid'][-1]:.3f}]")
    print(f"    DF range : [{np.nanmin(dF):.4f}, {np.nanmax(dF):.4f}]")
    print(f"    DF_J range: [{np.nanmin(dF_J):.4f}, {np.nanmax(dF_J):.4f}]")
    print(f"    Valid crossings: {n_valid}/{N_t} ({100*n_valid/N_t:.1f}%)")
    print(f"    Forward windows : {len(crooks['forward_windows'])}")
    print(f"    Backward windows: {len(crooks['backward_windows'])}")

    # Crossing-Jarzynski agreement
    both = (~np.isnan(dF_raw)) & (~np.isnan(dF_J))
    if both.sum() > 0:
        mean_diff = np.mean(np.abs(dF[both] - dF_J[both]))
        print(f"    |DF - DF_J| mean : {mean_diff:.4f}")

    print(f"    Elapsed: {time.time() - t0:.2f}s")

    # ─────────────────────────────────────────────────────────────────
    # MODULE 3 : STATIC IMAGE
    # ─────────────────────────────────────────────────────────────────
    _banner("MODULE 3 : STATIC IMAGE (1920x1080)")
    t0 = time.time()

    from visual import render_static
    png_path = render_static(crooks, data_bundle)

    size_kb = os.path.getsize(png_path) / 1024
    print(f"    PNG size : {size_kb:.0f} KB")
    print(f"    Elapsed  : {time.time() - t0:.2f}s")

    # ─────────────────────────────────────────────────────────────────
    # MODULE 4 : ANIMATION
    # ─────────────────────────────────────────────────────────────────
    _banner("MODULE 4 : ANIMATION (120 frames)")
    t0 = time.time()

    from animate import render_animation
    gif_path = render_animation(crooks, data_bundle)

    size_mb = os.path.getsize(gif_path) / (1024 * 1024)
    print(f"    GIF size : {size_mb:.1f} MB")
    print(f"    Elapsed  : {time.time() - t0:.2f}s")

    # ─────────────────────────────────────────────────────────────────
    # SUMMARY
    # ─────────────────────────────────────────────────────────────────
    _banner("PIPELINE COMPLETE")
    print(f"    Total time  : {time.time() - t_total:.1f}s")
    print(f"    Static PNG  : {os.path.abspath(png_path)}")
    print(f"    Animation   : {os.path.abspath(gif_path)}")
    print(f"    DF went negative: {'YES' if np.nanmin(dF) < 0 else 'NO'}")
    print(f"    DF min      : {np.nanmin(dF):.4f}")
    print(f"    DF max      : {np.nanmax(dF):.4f}")
    print()


if __name__ == "__main__":
    main()
