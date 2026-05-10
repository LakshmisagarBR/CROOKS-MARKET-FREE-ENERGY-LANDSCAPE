"""
visual.py -- MODULE 3: STATIC IMAGE
=====================================
Renders the Crooks Free Energy Landscape as a 1920x1080 Bloomberg-Dark
publication-quality PNG.

Layout: Bloomberg Multi-Panel Dashboard (SKILL.md Layout Type B)
  Left  65% : 3D dual-surface with intersection ridge
  Right 35% : 4 stacked diagnostic panels

Every colour, typography, and layout choice matches SKILL.md exactly.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import Normalize
from config import THEME, CONFIG, CMAP_FORWARD, CMAP_BACKWARD


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER : 2D PANEL STYLING
# ═══════════════════════════════════════════════════════════════════════════════

def _style_ax(ax):
    """Apply Bloomberg Dark styling to a 2D panel (exact SKILL.md Section 8)."""
    ax.set_facecolor(THEME["PANEL_BG"])
    for sp in ax.spines.values():
        sp.set_color(THEME["SPINE"])
        sp.set_linewidth(0.5)
    ax.tick_params(colors=THEME["TEXT_DIM"], labelsize=8,
                   direction="in", length=4)
    ax.yaxis.grid(True, color=THEME["GRID"], linewidth=0.3, alpha=0.45)
    ax.xaxis.grid(True, color=THEME["GRID"], linewidth=0.3, alpha=0.20)


def _style_3d(ax3d):
    """Apply Bloomberg Dark styling to a 3D axes (exact SKILL.md Section 5)."""
    # Critical: set the 3D axes background to black (prevents white bleed)
    ax3d.set_facecolor(THEME["BG"])
    pane = (0.02, 0.02, 0.02, 1.0)
    ax3d.xaxis.set_pane_color(pane)
    ax3d.yaxis.set_pane_color(pane)
    ax3d.zaxis.set_pane_color(pane)
    for axis in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
        axis._axinfo["grid"]["color"]     = (0.12, 0.12, 0.12, 0.55)
        axis._axinfo["grid"]["linewidth"] = 0.4
    ax3d.tick_params(axis="both", colors=THEME["TEXT_DIM"], labelsize=8)
    ax3d.tick_params(axis="z", colors=THEME["TEXT_DIM"], labelsize=7)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN RENDER FUNCTION
# ═══════════════════════════════════════════════════════════════════════════════

def render_static(crooks_result, data_bundle):
    """
    Render the publication-quality static PNG of the Crooks Free Energy Landscape.

    Physics: Two probability-density surfaces P_F(W,t) and P_R(-W,t) are rendered
    in 3D. Their intersection ridge traces the free energy difference DF(t) through
    time -- the central quantity of the Crooks Fluctuation Theorem.

    Parameters:
        crooks_result : dict from compute_crooks_surface()
        data_bundle   : dict from fetch_all()

    Returns:
        str : path to saved PNG file
    """
    os.makedirs(CONFIG["OUT_DIR"], exist_ok=True)

    # --- Unpack ---
    surf_fwd  = crooks_result["surf_forward"]
    surf_bwd  = crooks_result["surf_backward"]
    W_grid    = crooks_result["W_grid"]
    time_idx  = crooks_result["time_idx"]
    N_W, N_t  = crooks_result["N_W"], crooks_result["N_t"]
    delta_F   = crooks_result["delta_F"]
    delta_F_J = crooks_result["delta_F_J"]
    cross_d   = crooks_result["crossing_density"]
    w_diss_f  = crooks_result["w_diss_fwd"]
    w_diss_b  = crooks_result["w_diss_bwd"]
    beta_arr  = crooks_result["beta_t"]
    n_fwd     = crooks_result["n_fwd_windows"]
    n_bwd     = crooks_result["n_bwd_windows"]

    # Time coordinates for 3D (normalized to [0, N_t-1])
    t_coords = np.arange(N_t)
    W_mesh, T_mesh = np.meshgrid(W_grid, t_coords, indexing="ij")

    # Max density for scaling
    max_density = max(np.nanmax(surf_fwd), np.nanmax(surf_bwd), 0.01)

    # ─────────────────────────────────────────────────────────────────────
    # FIGURE + GRIDSPEC
    # ─────────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=CONFIG["FIG_SIZE"], dpi=CONFIG["DPI"],
                     facecolor=THEME["BG"])

    gs = GridSpec(4, 2, width_ratios=[2.2, 1],
                  left=0.05, right=0.97, top=0.89, bottom=0.06,
                  hspace=0.42, wspace=0.10)

    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_r1 = fig.add_subplot(gs[0, 1])
    ax_r2 = fig.add_subplot(gs[1, 1])
    ax_r3 = fig.add_subplot(gs[2, 1])
    ax_r4 = fig.add_subplot(gs[3, 1])

    # ─────────────────────────────────────────────────────────────────────
    # 3D AXES : DUAL SURFACES + RIDGE
    # ─────────────────────────────────────────────────────────────────────
    _style_3d(ax3d)

    z_floor = -0.08 * max_density

    # Floor shadows (contourf projections) -- low alpha to stay subtle
    try:
        ax3d.contourf(W_mesh, T_mesh, surf_fwd,
                      zdir="z", offset=z_floor,
                      cmap=CMAP_FORWARD, alpha=0.10, levels=12)
        ax3d.contourf(W_mesh, T_mesh, surf_bwd,
                      zdir="z", offset=z_floor * 1.05,
                      cmap=CMAP_BACKWARD, alpha=0.10, levels=12)
    except Exception:
        pass  # contourf can fail with very sparse data; non-critical

    # Backward surface (cyan/blue) -- rendered first (behind)
    ax3d.plot_surface(
        W_mesh, T_mesh, surf_bwd,
        cmap=CMAP_BACKWARD,
        norm=Normalize(vmin=0, vmax=max_density),
        alpha=0.72,
        rstride=1, cstride=1,
        edgecolor=(0.0, 0.85, 1.0, 0.05),
        linewidth=0.18,
        antialiased=True,
        zorder=2,
    )

    # Forward surface (orange/magenta) -- rendered second (in front)
    ax3d.plot_surface(
        W_mesh, T_mesh, surf_fwd,
        cmap=CMAP_FORWARD,
        norm=Normalize(vmin=0, vmax=max_density),
        alpha=0.78,
        rstride=1, cstride=1,
        edgecolor=(1.0, 0.08, 0.58, 0.06),
        linewidth=0.18,
        antialiased=True,
        zorder=3,
    )

    # Intersection ridge -- triple-glow technique
    valid_ridge = ~np.isnan(cross_d)
    if valid_ridge.sum() > 1:
        rW = delta_F[valid_ridge]
        rT = t_coords[valid_ridge]
        rZ = cross_d[valid_ridge]

        # Outer glow
        ax3d.plot(rW, rT, rZ,
                  color=THEME["YELLOW"], lw=8.0, alpha=0.10,
                  solid_capstyle="round", zorder=15)
        # Mid glow
        ax3d.plot(rW, rT, rZ,
                  color=THEME["YELLOW"], lw=3.5, alpha=0.45,
                  solid_capstyle="round", zorder=16)
        # Core line
        ax3d.plot(rW, rT, rZ,
                  color=THEME["YELLOW"], lw=1.4, alpha=0.95,
                  solid_capstyle="round", zorder=17)
        # End-point dot
        ax3d.scatter([rW[-1]], [rT[-1]], [rZ[-1]],
                     s=45, color="white", edgecolors=THEME["YELLOW"],
                     lw=1.0, zorder=20)

    # Vertical curtains at crash regimes
    for s_start, s_end, s_mult in data_bundle["stress"]:
        t_crash_center = (s_start + s_end) / 2
        # Map to subsampled time coordinate
        t_mapped = np.interp(t_crash_center, time_idx, t_coords)
        ax3d.plot([W_grid[0], W_grid[-1]], [t_mapped, t_mapped],
                  [z_floor, max_density * 1.1],
                  color=THEME["RED"], alpha=0.12, lw=0.7)

    # Axis labels
    ax3d.set_xlabel("Work  W  [nats]", fontsize=10, fontweight="bold",
                    color=THEME["TEXT_DIM"], labelpad=12,
                    fontfamily=THEME["FONT"])
    ax3d.set_ylabel("TIME  (rolling windows)", fontsize=10, fontweight="bold",
                    color=THEME["TEXT_DIM"], labelpad=12,
                    fontfamily=THEME["FONT"])
    ax3d.set_zlabel("P(W, t)", fontsize=10, fontweight="bold",
                    color=THEME["TEXT_DIM"], labelpad=10,
                    fontfamily=THEME["FONT"])

    ax3d.set_box_aspect([1.8, 2.0, 0.90])
    ax3d.view_init(elev=28, azim=-55)

    # Text overlays near surfaces
    ax3d.text2D(0.02, 0.88, "FORWARD: CALM -> CRISIS",
                transform=ax3d.transAxes, fontsize=9, fontweight="bold",
                color=THEME["ORANGE"], fontfamily=THEME["FONT"],
                alpha=0.85)
    ax3d.text2D(0.02, 0.83, "BACKWARD: CRISIS -> CALM",
                transform=ax3d.transAxes, fontsize=9, fontweight="bold",
                color=THEME["CYAN"], fontfamily=THEME["FONT"],
                alpha=0.85)
    ax3d.text2D(0.02, 0.78, "DF(t) = FREE ENERGY RIDGE",
                transform=ax3d.transAxes, fontsize=9, fontweight="bold",
                color=THEME["YELLOW"], fontfamily=THEME["FONT"],
                alpha=0.85)

    # ─────────────────────────────────────────────────────────────────────
    # PANEL 1 : DF(t) TIME SERIES
    # ─────────────────────────────────────────────────────────────────────
    _style_ax(ax_r1)
    ax_r1.set_title("MARKET FREE ENERGY  DF(t)", fontsize=9,
                     fontweight="bold", color=THEME["ORANGE"],
                     fontfamily=THEME["FONT"], pad=4)

    # Fill positive (calm-favored) and negative (crisis-favored)
    ax_r1.fill_between(t_coords, 0, delta_F,
                       where=delta_F >= 0,
                       color=THEME["ORANGE"], alpha=0.15)
    ax_r1.fill_between(t_coords, 0, delta_F,
                       where=delta_F < 0,
                       color=THEME["RED"], alpha=0.20)

    # DF from crossing
    ax_r1.plot(t_coords, delta_F,
               color=THEME["YELLOW"], lw=1.5, label="DF (crossing)")
    # DF from Jarzynski
    valid_J = ~np.isnan(delta_F_J)
    if valid_J.sum() > 0:
        ax_r1.plot(t_coords[valid_J], delta_F_J[valid_J],
                   color=THEME["PINK"], lw=1.0, ls="--",
                   alpha=0.7, label="DF (Jarzynski)")

    # Zero line
    ax_r1.axhline(0, color=THEME["CYAN"], lw=0.8, ls="--", alpha=0.6)

    # Crash markers
    for s_start, s_end, _ in data_bundle["stress"]:
        t_c = np.interp((s_start + s_end) / 2, time_idx, t_coords)
        ax_r1.axvline(t_c, color=THEME["RED"], lw=0.6, alpha=0.5)

    leg = ax_r1.legend(loc="upper right", fontsize=7,
                       facecolor=THEME["BG"], edgecolor=THEME["GRID"])
    for txt in leg.get_texts():
        txt.set_color(THEME["TEXT_DIM"])
    ax_r1.set_ylabel("DF [nats]", color=THEME["TEXT_DIM"], fontsize=8)

    # ─────────────────────────────────────────────────────────────────────
    # PANEL 2 : DISSIPATED WORK
    # ─────────────────────────────────────────────────────────────────────
    _style_ax(ax_r2)
    ax_r2.set_title("THERMODYNAMIC DISSIPATION  W_diss(t)", fontsize=9,
                     fontweight="bold", color=THEME["ORANGE"],
                     fontfamily=THEME["FONT"], pad=4)

    valid_d = ~np.isnan(w_diss_f) & ~np.isnan(w_diss_b)
    if valid_d.sum() > 0:
        ax_r2.plot(t_coords[valid_d], w_diss_f[valid_d],
                   color=THEME["ORANGE"], lw=1.3, label="W_diss fwd")
        ax_r2.plot(t_coords[valid_d], w_diss_b[valid_d],
                   color=THEME["CYAN"], lw=1.3, label="W_diss bwd")
        ax_r2.fill_between(t_coords[valid_d],
                           w_diss_f[valid_d], w_diss_b[valid_d],
                           color=THEME["MAGENTA"], alpha=0.12)

    leg2 = ax_r2.legend(loc="upper right", fontsize=7,
                        facecolor=THEME["BG"], edgecolor=THEME["GRID"])
    for txt in leg2.get_texts():
        txt.set_color(THEME["TEXT_DIM"])
    ax_r2.set_ylabel("W_diss [nats]", color=THEME["TEXT_DIM"], fontsize=8)

    # ─────────────────────────────────────────────────────────────────────
    # PANEL 3 : TRANSITION COUNTS
    # ─────────────────────────────────────────────────────────────────────
    _style_ax(ax_r3)
    ax_r3.set_title("TRANSITION COUNTS  (forward/backward)", fontsize=9,
                     fontweight="bold", color=THEME["ORANGE"],
                     fontfamily=THEME["FONT"], pad=4)

    bar_w = 0.35
    ax_r3.bar(t_coords - bar_w / 2, n_fwd, width=bar_w,
              color=THEME["ORANGE"], alpha=0.7, label="N_fwd")
    ax_r3.bar(t_coords + bar_w / 2, n_bwd, width=bar_w,
              color=THEME["CYAN"], alpha=0.7, label="N_bwd")

    # Ratio overlay (safe division to avoid RuntimeWarning)
    total = n_fwd + n_bwd
    ratio = np.full_like(total, 0.5, dtype=float)
    np.divide(n_fwd, total, out=ratio, where=total > 0)
    ax_r3_twin = ax_r3.twinx()
    ax_r3_twin.plot(t_coords, ratio, color=THEME["YELLOW"],
                    lw=1.2, alpha=0.8)
    ax_r3_twin.set_ylim(0, 1)
    ax_r3_twin.tick_params(colors=THEME["TEXT_DIM"], labelsize=7)
    ax_r3_twin.set_ylabel("fwd ratio", color=THEME["YELLOW"], fontsize=7)

    leg3 = ax_r3.legend(loc="upper left", fontsize=7,
                        facecolor=THEME["BG"], edgecolor=THEME["GRID"])
    for txt in leg3.get_texts():
        txt.set_color(THEME["TEXT_DIM"])
    ax_r3.set_ylabel("Count", color=THEME["TEXT_DIM"], fontsize=8)

    # ─────────────────────────────────────────────────────────────────────
    # PANEL 4 : MARKET TEMPERATURE
    # ─────────────────────────────────────────────────────────────────────
    _style_ax(ax_r4)
    ax_r4.set_title("MARKET TEMPERATURE  1/b(t) = sigma_realized",
                     fontsize=9, fontweight="bold", color=THEME["ORANGE"],
                     fontfamily=THEME["FONT"], pad=4)

    inv_beta = np.where(beta_arr > 0, 1.0 / beta_arr, np.nan)
    valid_b = ~np.isnan(inv_beta)
    if valid_b.sum() > 0:
        ax_r4.plot(t_coords[valid_b], inv_beta[valid_b],
                   color=THEME["MAGENTA"], lw=1.3)
        ax_r4.fill_between(t_coords[valid_b], 0, inv_beta[valid_b],
                           color=THEME["MAGENTA"], alpha=0.08)
        # Quartile lines
        q25 = np.nanpercentile(inv_beta[valid_b], 25)
        q75 = np.nanpercentile(inv_beta[valid_b], 75)
        ax_r4.axhline(q25, color=THEME["TEXT_DIM"], lw=0.5, ls=":", alpha=0.5)
        ax_r4.axhline(q75, color=THEME["TEXT_DIM"], lw=0.5, ls=":", alpha=0.5)

    ax_r4.set_ylabel("sigma_real", color=THEME["TEXT_DIM"], fontsize=8)
    ax_r4.set_xlabel("Time index", color=THEME["TEXT_DIM"], fontsize=8)

    # ─────────────────────────────────────────────────────────────────────
    # TITLE BLOCK (SKILL.md Section 6 — exact format)
    # ─────────────────────────────────────────────────────────────────────
    fig.text(0.50, 0.965,
             "CROOKS FREE ENERGY LANDSCAPE  |  THERMODYNAMICS OF MARKET REGIMES",
             ha="center", va="center", fontsize=22, fontweight="bold",
             color=THEME["ORANGE"], fontfamily=THEME["FONT"])

    fig.text(0.50, 0.937,
             r"$P_F(W)/P_R(-W) = e^{\,\beta(W-\Delta F)}$"
             r"     $\langle e^{-\beta W}\rangle_F = e^{-\beta\Delta F}$"
             r"     $\Delta F = $ crossing point of forward/backward work distributions",
             ha="center", va="center", fontsize=11,
             color=THEME["TEXT_DIM"], fontfamily=THEME["FONT"])

    # HUD stats
    N_assets = len(data_bundle["tickers"])
    dF_min = np.nanmin(delta_F)
    dF_max = np.nanmax(delta_F)
    n_crossings = int((~np.isnan(crooks_result["delta_F_raw"])).sum())

    fig.text(0.97, 0.907,
             f"Assets = {N_assets}    Windows = {N_t}    "
             f"DF range = [{dF_min:.4f}, {dF_max:.4f}]    "
             f"Crooks crossings found = {n_crossings}",
             ha="right", va="center", fontsize=10, fontweight="bold",
             color=THEME["YELLOW"], fontfamily=THEME["FONT"])

    # Watermark
    fig.text(0.985, 0.010, THEME["WATERMARK"],
             ha="right", va="bottom", fontsize=10, alpha=0.6,
             color=THEME["TEXT_DIM"], fontfamily=THEME["FONT"])

    # ─────────────────────────────────────────────────────────────────────
    # SAVE
    # ─────────────────────────────────────────────────────────────────────
    out_path = CONFIG["STATIC_PNG"]
    fig.savefig(out_path, dpi=CONFIG["DPI"], facecolor=THEME["BG"])
    plt.close(fig)
    print(f"    [VISUAL] Static PNG saved -> {out_path}")
    return out_path


# ═══════════════════════════════════════════════════════════════════════════════
# STANDALONE TEST
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from data import fetch_all
    from engine import compute_crooks_surface

    print("=" * 70)
    print("  MODULE 3 -- VISUAL TEST")
    print("=" * 70)
    bundle = fetch_all()
    result = compute_crooks_surface(bundle)
    path = render_static(result, bundle)
    size_kb = os.path.getsize(path) / 1024
    print(f"    Output size: {size_kb:.0f} KB")
    assert os.path.exists(path), "PNG not created"
    assert size_kb > 50, f"PNG too small ({size_kb:.0f} KB)"
    print("\n  [OK] visual.py ALL CHECKS PASSED")
