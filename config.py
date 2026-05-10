"""
config.py — CROOKS MARKET FREE ENERGY LANDSCAPE
=================================================
Central configuration for the entire project.

Contains:
  • Sector / ticker mappings (30 S&P 500 stocks)
  • Bloomberg Dark THEME dict (exact match to SKILL.md)
  • Two custom colormaps for forward (orange) and backward (cyan) surfaces
  • CONFIG dict with all numerical / output parameters
"""

import os
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# ═══════════════════════════════════════════════════════════════════════════════
# SECTOR / TICKER UNIVERSE  (30 S&P 500 stocks, 6 sectors × 5 stocks)
# ═══════════════════════════════════════════════════════════════════════════════

SECTORS = {
    "TECHNOLOGY":  ["AAPL", "MSFT", "NVDA", "GOOGL", "META"],
    "FINANCIALS":  ["JPM",  "BAC",  "GS",   "MS",    "C"],
    "HEALTHCARE":  ["JNJ",  "UNH",  "PFE",  "ABBV",  "MRK"],
    "ENERGY":      ["XOM",  "CVX",  "COP",  "SLB",   "EOG"],
    "CONSUMER":    ["AMZN", "TSLA", "HD",   "MCD",   "NKE"],
    "INDUSTRIALS": ["GE",   "CAT",  "BA",   "RTX",   "HON"],
}

TICKERS = [t for sector in SECTORS.values() for t in sector]

TICKER_SECTOR = {}
for sector_name, ticks in SECTORS.items():
    for t in ticks:
        TICKER_SECTOR[t] = sector_name

SECTOR_COLORS = {
    "TECHNOLOGY":  "#00f2ff",   # cyan
    "FINANCIALS":  "#ff9500",   # orange
    "HEALTHCARE":  "#00ff41",   # green
    "ENERGY":      "#ff3050",   # red
    "CONSUMER":    "#ff1493",   # magenta
    "INDUSTRIALS": "#ffd400",   # yellow
}

# ═══════════════════════════════════════════════════════════════════════════════
# BLOOMBERG DARK THEME  (exact match to SKILL.md)
# ═══════════════════════════════════════════════════════════════════════════════

THEME = {
    "BG":         "#000000",
    "PANEL_BG":   "#0a0a0a",
    "GRID":       "#1a1a1a",
    "SPINE":      "#333333",
    "TEXT":       "#ffffff",
    "TEXT_DIM":   "#aaaaaa",

    # === The Neon 8 ===
    "ORANGE":     "#ff9500",
    "ORANGE_HOT": "#ff6b00",
    "CYAN":       "#00f2ff",
    "YELLOW":     "#ffd400",
    "GREEN":      "#00ff41",
    "RED":        "#ff3050",
    "MAGENTA":    "#ff1493",
    "PINK":       "#ff2a9e",
    "BLUE":       "#00bfff",
    "PURPLE":     "#bb66ff",

    "FONT":       "Arial",
    "WATERMARK":  "@Laksh",
}

# ═══════════════════════════════════════════════════════════════════════════════
# CUSTOM COLORMAPS  (forward = orange/magenta, backward = cyan/blue)
# ═══════════════════════════════════════════════════════════════════════════════

CMAP_FORWARD = LinearSegmentedColormap.from_list("crooks_forward", [
    "#000000",   # P=0.00 (no density)
    "#1a0020",   # P=0.10
    "#5a0040",   # P=0.25
    "#ff1493",   # P=0.45 — magenta
    "#ff6b00",   # P=0.70 — orange-hot
    "#ff9500",   # P=0.87 — orange
    "#ffd400",   # P=0.95 — yellow
    "#ffffff",   # P=1.00 — white-hot peak
], N=512)

CMAP_BACKWARD = LinearSegmentedColormap.from_list("crooks_backward", [
    "#000000",   # P=0.00
    "#000033",   # P=0.10
    "#001a4d",   # P=0.25
    "#0040aa",   # P=0.45 — deep blue
    "#00bfff",   # P=0.65 — blue
    "#00f2ff",   # P=0.82 — cyan
    "#80ffff",   # P=0.93 — light cyan
    "#ffffff",   # P=1.00 — white-hot peak
], N=512)

# ═══════════════════════════════════════════════════════════════════════════════
# PROJECT CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

CONFIG = {
    "T_DAYS":        504,
    "SEED":          42,
    "WINDOW_SIZE":   40,          # rolling window width for KDE estimation
    "STEP_SIZE":     3,           # window step (days between consecutive windows)
    "GRID_N":        150,         # work axis grid points
    "SUBSAMPLE":     70,          # number of time-points on 3D surface
    "KDE_BW":        "silverman", # KDE bandwidth method
    "MIN_FWD_WIN":   3,           # minimum forward windows needed for KDE
    "MIN_BWD_WIN":   3,           # minimum backward windows needed for KDE
    "COLLECTION_WINDOW": 150,     # rolling collection window for KDE estimation
    "OUT_DIR":       "outputs",
    "STATIC_PNG":    "outputs/crooks_free_energy.png",
    "ANIM_GIF":      "outputs/crooks_animation.gif",
    "DPI":           100,
    "FIG_SIZE":      (19.2, 10.8),
    "GIF_DPI":       80,
    "GIF_FPS":       10,
}
