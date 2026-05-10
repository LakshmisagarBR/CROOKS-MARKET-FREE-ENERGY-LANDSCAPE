"""
animate.py -- MODULE 4: ANIMATION
===================================
Renders a 120-frame GIF (12s @ 10fps) of the Crooks Free Energy Landscape.

Three-phase structure:
  PHASE 1 - REVEAL  (frames 0-44):  Two surfaces sweep in from opposite sides
  PHASE 2 - HOLD    (frames 45-64): Full view with breathing camera
  PHASE 3 - ORBIT   (frames 65-119): 360-degree rotation

Each frame shows:
  Left  : 3D dual-surface with ridge and current camera angle
  Top-right: DF(t) trace with current time marker
  Bottom-right: live W-slice (dual histogram at current time)
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import Normalize
import imageio.v2 as imageio
from config import THEME, CONFIG, CMAP_FORWARD, CMAP_BACKWARD


# ═══════════════════════════════════════════════════════════════════════════════
# EASING FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def _ease_quintic(t):
    """Quintic ease-in-out: smooth acceleration/deceleration."""
    t = np.clip(t, 0, 1)
    if t < 0.5:
        return 16 * t ** 5
    return 1 - (-2 * t + 2) ** 5 / 2


def _ease_sine(t):
    """Sine ease-out: decelerating approach."""
    return np.sin(t * np.pi / 2)


# ═══════════════════════════════════════════════════════════════════════════════
# SCHEDULE BUILDER
# ═══════════════════════════════════════════════════════════════════════════════

def _build_schedule(N_t, N_reveal=45, N_hold=20, N_orbit=55):
    """
    Build the 120-frame animation schedule with three phases.

    Physics analogy: The reveal phase is like slowly bringing two optical-tweezer
    work distributions together. The hold phase is thermal equilibration. The orbit
    phase reveals the full 3D topology from every angle.

    Returns:
        list of dicts, each with keys: phase, sweep_frac, azim, elev,
        global_prog, t_slice_idx
    """
    total = N_reveal + N_hold + N_orbit
    schedule = []

    # Phase 1: REVEAL -- surfaces sweep in from opposite sides
    for i in range(N_reveal):
        raw   = i / max(N_reveal - 1, 1)
        eased = _ease_quintic(raw)
        schedule.append(dict(
            phase="REVEAL",
            sweep_frac=eased,
            azim=-55.0 + 5.0 * raw,
            elev=6.0 + 22.0 * _ease_sine(raw),
            global_prog=i / (total - 1),
            t_slice_idx=int(raw * (N_t - 1)),
        ))

    # Phase 2: HOLD -- full surfaces, gentle breathing
    for i in range(N_hold):
        frac = i / max(N_hold - 1, 1)
        schedule.append(dict(
            phase="HOLD",
            sweep_frac=1.0,
            azim=-50.0 + 4.0 * np.sin(2 * np.pi * frac),
            elev=28.0 + 3.0 * np.sin(np.pi * frac),
            global_prog=(N_reveal + i) / (total - 1),
            t_slice_idx=int(frac * (N_t - 1)),
        ))

    # Phase 3: ORBIT -- full 360-degree rotation
    for i in range(N_orbit):
        frac = i / max(N_orbit - 1, 1)
        azim = -50.0 + 360.0 * frac
        elev = 28.0 + 22.0 * np.sin(np.pi * frac * 1.6)
        schedule.append(dict(
            phase=f"ORBIT {(azim % 360):.0f}",
            sweep_frac=1.0,
            azim=azim,
            elev=np.clip(elev, 8.0, 60.0),
            global_prog=(N_reveal + N_hold + i) / (total - 1),
            t_slice_idx=int(frac * (N_t - 1)),
        ))

    return schedule


# ═══════════════════════════════════════════════════════════════════════════════
# SINGLE FRAME RENDERER
# ═══════════════════════════════════════════════════════════════════════════════

def _render_frame(frame_idx, sched, crooks_result, data_bundle):
    """
    Render a single animation frame.

    Returns:
        np.ndarray -- RGBA image array for this frame
    """
    s = sched[frame_idx]

    # --- Unpack ---
    surf_fwd  = crooks_result["surf_forward"]
    surf_bwd  = crooks_result["surf_backward"]
    W_grid    = crooks_result["W_grid"]
    N_W, N_t  = crooks_result["N_W"], crooks_result["N_t"]
    delta_F   = crooks_result["delta_F"]
    cross_d   = crooks_result["crossing_density"]
    beta_arr  = crooks_result["beta_t"]
    w_diss_f  = crooks_result["w_diss_fwd"]

    t_coords = np.arange(N_t)
    W_mesh, T_mesh = np.meshgrid(W_grid, t_coords, indexing="ij")
    max_density = max(np.nanmax(surf_fwd), np.nanmax(surf_bwd), 0.01)

    # --- Apply sweep masking for REVEAL phase ---
    # Forward surface peaks at HIGH W (right), backward at LOW W (left)
    # So forward sweeps in from the right, backward from the left
    sweep = s["sweep_frac"]
    if sweep < 1.0:
        W_range = W_grid.max() - W_grid.min()
        # Forward: reveal from RIGHT (high W) moving left
        W_cutoff_F = W_grid.max() - sweep * W_range * 1.1
        # Backward: reveal from LEFT (low W) moving right
        W_cutoff_R = W_grid.min() + sweep * W_range * 1.1

        mask_F = W_mesh >= W_cutoff_F
        mask_R = W_mesh <= W_cutoff_R
        sf = np.where(mask_F, surf_fwd, 0.0)
        sb = np.where(mask_R, surf_bwd, 0.0)
    else:
        sf = surf_fwd.copy()
        sb = surf_bwd.copy()

    # --- Figure ---
    fig = plt.figure(figsize=(16, 9), dpi=CONFIG["GIF_DPI"],
                     facecolor=THEME["BG"])

    gs = GridSpec(2, 2, width_ratios=[2.5, 1],
                  left=0.04, right=0.97, top=0.89, bottom=0.08,
                  hspace=0.35, wspace=0.10)

    ax3d   = fig.add_subplot(gs[:, 0], projection="3d")
    ax_df  = fig.add_subplot(gs[0, 1])
    ax_sl  = fig.add_subplot(gs[1, 1])

    # --- 3D styling ---
    ax3d.set_facecolor(THEME["BG"])  # Critical: prevent white background bleed
    pane = (0.02, 0.02, 0.02, 1.0)
    ax3d.xaxis.set_pane_color(pane)
    ax3d.yaxis.set_pane_color(pane)
    ax3d.zaxis.set_pane_color(pane)
    for axis in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
        axis._axinfo["grid"]["color"]     = (0.12, 0.12, 0.12, 0.55)
        axis._axinfo["grid"]["linewidth"] = 0.4
    ax3d.tick_params(axis="both", colors=THEME["TEXT_DIM"], labelsize=7)

    z_floor = -0.08 * max_density

    # Floor shadows -- low alpha for subtle projection
    try:
        ax3d.contourf(W_mesh, T_mesh, sf,
                      zdir="z", offset=z_floor,
                      cmap=CMAP_FORWARD, alpha=0.10, levels=10)
        ax3d.contourf(W_mesh, T_mesh, sb,
                      zdir="z", offset=z_floor * 1.05,
                      cmap=CMAP_BACKWARD, alpha=0.10, levels=10)
    except Exception:
        pass

    # --- Dynamic render order based on camera azimuth ---
    # Matplotlib 3D draws surfaces in call order. The LAST plotted surface
    # renders ON TOP. We determine which surface is "closer" to the camera
    # based on azimuth angle and plot it last so it's always visible.
    # Forward surface lives at high W, backward at low W.
    azim = s["azim"] % 360
    # When looking from high-W side (azim ~270-360 or 0-90 from default),
    # forward is closer -> plot forward LAST
    # When looking from low-W side, backward is closer -> plot backward LAST
    fwd_closer = (azim % 360) < 180

    # Surface rendering kwargs -- subtle wireframe in each surface's own color
    surf_kw_bwd = dict(
        cmap=CMAP_BACKWARD,
        norm=Normalize(vmin=0, vmax=max_density),
        alpha=0.65, rstride=2, cstride=2,
        edgecolor=(0.0, 0.75, 1.0, 0.08),
        linewidth=0.25, antialiased=True)
    surf_kw_fwd = dict(
        cmap=CMAP_FORWARD,
        norm=Normalize(vmin=0, vmax=max_density),
        alpha=0.70, rstride=2, cstride=2,
        edgecolor=(1.0, 0.15, 0.6, 0.08),
        linewidth=0.25, antialiased=True)

    if fwd_closer:
        # Backward first (behind), forward second (in front)
        ax3d.plot_surface(W_mesh, T_mesh, sb, **surf_kw_bwd)
        ax3d.plot_surface(W_mesh, T_mesh, sf, **surf_kw_fwd)
    else:
        # Forward first (behind), backward second (in front)
        ax3d.plot_surface(W_mesh, T_mesh, sf, **surf_kw_fwd)
        ax3d.plot_surface(W_mesh, T_mesh, sb, **surf_kw_bwd)

    # Ridge (if visible)
    if sweep > 0.3:
        ridge_alpha = min(sweep, 1.0) * 0.85
        if "HOLD" in s["phase"]:
            # Pulse effect during hold
            phase_f = (frame_idx - 45) / max(19, 1)
            ridge_alpha = 0.85 + 0.12 * np.sin(2 * np.pi * phase_f * 2)

        valid_r = ~np.isnan(cross_d)
        if valid_r.sum() > 1:
            rW = delta_F[valid_r]
            rT = t_coords[valid_r]
            rZ = cross_d[valid_r]
            ax3d.plot(rW, rT, rZ, color=THEME["YELLOW"],
                      lw=6.0, alpha=0.08 * ridge_alpha, zorder=15)
            ax3d.plot(rW, rT, rZ, color=THEME["YELLOW"],
                      lw=2.8, alpha=0.40 * ridge_alpha, zorder=16)
            ax3d.plot(rW, rT, rZ, color=THEME["YELLOW"],
                      lw=1.2, alpha=ridge_alpha, zorder=17)
            ax3d.scatter([rW[-1]], [rT[-1]], [rZ[-1]],
                         s=35, color="white", edgecolors=THEME["YELLOW"],
                         lw=0.8, zorder=20)

    # Camera
    ax3d.view_init(elev=s["elev"], azim=s["azim"])
    ax3d.set_box_aspect([1.8, 2.0, 0.90])
    ax3d.set_xlabel("W [nats]", fontsize=8, color=THEME["TEXT_DIM"],
                    labelpad=8, fontfamily=THEME["FONT"])
    ax3d.set_ylabel("Time", fontsize=8, color=THEME["TEXT_DIM"],
                    labelpad=8, fontfamily=THEME["FONT"])
    ax3d.set_zlabel("P(W,t)", fontsize=8, color=THEME["TEXT_DIM"],
                    labelpad=6, fontfamily=THEME["FONT"])

    # --- Panel: DF(t) trace ---
    ax_df.set_facecolor(THEME["PANEL_BG"])
    for sp in ax_df.spines.values():
        sp.set_color(THEME["SPINE"]); sp.set_linewidth(0.5)
    ax_df.tick_params(colors=THEME["TEXT_DIM"], labelsize=7)
    ax_df.yaxis.grid(True, color=THEME["GRID"], lw=0.3, alpha=0.4)

    ax_df.fill_between(t_coords, 0, delta_F,
                       where=delta_F >= 0, color=THEME["ORANGE"], alpha=0.15)
    ax_df.fill_between(t_coords, 0, delta_F,
                       where=delta_F < 0, color=THEME["RED"], alpha=0.20)
    ax_df.plot(t_coords, delta_F, color=THEME["YELLOW"], lw=1.2)
    ax_df.axhline(0, color=THEME["CYAN"], lw=0.6, ls="--", alpha=0.5)

    # Current time marker
    t_sl = min(s["t_slice_idx"], N_t - 1)
    ax_df.scatter([t_sl], [delta_F[t_sl]], s=50,
                  color=THEME["YELLOW"], edgecolors="white",
                  lw=0.8, zorder=10)
    ax_df.set_title("DF(t)", fontsize=9, fontweight="bold",
                    color=THEME["ORANGE"], fontfamily=THEME["FONT"], pad=3)
    ax_df.set_ylabel("DF [nats]", color=THEME["TEXT_DIM"], fontsize=7)

    # --- Panel: W-slice at current time ---
    ax_sl.set_facecolor(THEME["PANEL_BG"])
    for sp in ax_sl.spines.values():
        sp.set_color(THEME["SPINE"]); sp.set_linewidth(0.5)
    ax_sl.tick_params(colors=THEME["TEXT_DIM"], labelsize=7)
    ax_sl.yaxis.grid(True, color=THEME["GRID"], lw=0.3, alpha=0.4)

    # Get the slice at current time
    fwd_slice = surf_fwd[:, t_sl]
    bwd_slice = surf_bwd[:, t_sl]
    ax_sl.fill_between(W_grid, 0, fwd_slice, color=THEME["ORANGE"],
                       alpha=0.35, label="P_F(W)")
    ax_sl.plot(W_grid, fwd_slice, color=THEME["ORANGE"], lw=1.0)
    ax_sl.fill_between(W_grid, 0, bwd_slice, color=THEME["CYAN"],
                       alpha=0.30, label="P_R(-W)")
    ax_sl.plot(W_grid, bwd_slice, color=THEME["CYAN"], lw=1.0)

    # Crossing point marker
    df_val = delta_F[t_sl]
    if not np.isnan(df_val):
        cd_val = cross_d[t_sl]
        ax_sl.axvline(df_val, color=THEME["YELLOW"], lw=1.0,
                      ls="--", alpha=0.7)
        ax_sl.scatter([df_val], [cd_val], s=30, color=THEME["YELLOW"],
                      edgecolors="white", lw=0.5, zorder=10)

    ax_sl.set_title("W-SLICE", fontsize=9, fontweight="bold",
                    color=THEME["CYAN"], fontfamily=THEME["FONT"], pad=3)
    ax_sl.set_xlabel("W [nats]", color=THEME["TEXT_DIM"], fontsize=7)
    leg = ax_sl.legend(loc="upper right", fontsize=6,
                       facecolor=THEME["BG"], edgecolor=THEME["GRID"])
    for txt in leg.get_texts():
        txt.set_color(THEME["TEXT_DIM"])

    # --- Title block ---
    fig.text(0.50, 0.965,
             "CROOKS FREE ENERGY LANDSCAPE  |  THERMODYNAMICS OF MARKET REGIMES",
             ha="center", fontsize=16, fontweight="bold",
             color=THEME["ORANGE"], fontfamily=THEME["FONT"])

    fig.text(0.50, 0.940,
             r"$P_F(W)/P_R(-W) = e^{\,\beta(W-\Delta F)}$",
             ha="center", fontsize=9,
             color=THEME["TEXT_DIM"], fontfamily=THEME["FONT"])

    # HUD overlays
    phase_color = THEME["CYAN"] if "REVEAL" in s["phase"] else (
        THEME["GREEN"] if "HOLD" in s["phase"] else THEME["MAGENTA"])
    fig.text(0.04, 0.91, s["phase"],
             fontsize=10, fontweight="bold", color=phase_color,
             fontfamily=THEME["FONT"])

    df_now = delta_F[t_sl]
    state = "STABLE" if df_now > 0.05 else ("CRITICAL" if df_now > -0.02 else "CRISIS")
    state_color = THEME["GREEN"] if state == "STABLE" else (
        THEME["YELLOW"] if state == "CRITICAL" else THEME["RED"])
    fig.text(0.04, 0.88, f"DF = {df_now:.4f} nats   State: {state}",
             fontsize=9, fontweight="bold", color=state_color,
             fontfamily=THEME["FONT"])

    # Progress bar
    prog = s["global_prog"]
    bar_y = 0.025
    bar_h = 0.008
    fig.patches.append(plt.Rectangle((0.04, bar_y), 0.92, bar_h,
                       transform=fig.transFigure, facecolor=THEME["PANEL_BG"],
                       edgecolor=THEME["SPINE"], lw=0.5))
    fig.patches.append(plt.Rectangle((0.04, bar_y), 0.92 * prog, bar_h,
                       transform=fig.transFigure, facecolor=THEME["ORANGE"],
                       alpha=0.7))

    # Watermark
    fig.text(0.985, 0.010, THEME["WATERMARK"],
             ha="right", va="bottom", fontsize=10, alpha=0.6,
             color=THEME["TEXT_DIM"], fontfamily=THEME["FONT"])

    # --- Rasterize to array ---
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    img = buf.reshape((h, w, 4))[:, :, :3].copy()  # drop alpha -> RGB
    plt.close(fig)
    return img


# ═══════════════════════════════════════════════════════════════════════════════
# MASTER ANIMATION FUNCTION
# ═══════════════════════════════════════════════════════════════════════════════

def render_animation(crooks_result, data_bundle):
    """
    Render the 120-frame GIF animation.

    Three phases create a cinematic reveal of the Crooks free energy landscape:
    1. REVEAL: Surfaces approach from opposite sides of the W axis and collide
    2. HOLD: Camera breathes while showing the full intersection
    3. ORBIT: Full 360-degree rotation reveals the 3D topology

    Parameters:
        crooks_result : dict from compute_crooks_surface()
        data_bundle   : dict from fetch_all()

    Returns:
        str : path to saved GIF
    """
    os.makedirs(CONFIG["OUT_DIR"], exist_ok=True)
    N_t = crooks_result["N_t"]

    schedule = _build_schedule(N_t, N_reveal=45, N_hold=20, N_orbit=55)
    total_frames = len(schedule)

    out_path = CONFIG["ANIM_GIF"]
    frames = []

    for i in range(total_frames):
        sys.stdout.write(f"\r    [ANIM] Rendering frame {i+1}/{total_frames} "
                         f"({s['phase'] if (s := schedule[i]) else ''})")
        sys.stdout.flush()
        img = _render_frame(i, schedule, crooks_result, data_bundle)
        frames.append(img)

    print()
    print(f"    [ANIM] Writing GIF ({total_frames} frames, "
          f"{CONFIG['GIF_FPS']} fps) ...")

    imageio.mimsave(out_path, frames, fps=CONFIG["GIF_FPS"], loop=0)

    print(f"    [ANIM] GIF saved -> {out_path}")
    return out_path


# ═══════════════════════════════════════════════════════════════════════════════
# STANDALONE TEST
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from data import fetch_all
    from engine import compute_crooks_surface

    print("=" * 70)
    print("  MODULE 4 -- ANIMATION TEST")
    print("=" * 70)
    bundle = fetch_all()
    result = compute_crooks_surface(bundle)
    path = render_animation(result, bundle)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"    Output size: {size_mb:.1f} MB")
    assert os.path.exists(path), "GIF not created"
    print("\n  [OK] animate.py ALL CHECKS PASSED")
