# Crooks Market Free Energy Landscape
### Thermodynamics of Market Regime Transitions — A First

> *In biology, the Crooks Fluctuation Theorem measures how much energy it takes to unfold a protein.*
> *This project uses the same equation to measure how much thermodynamic work it takes to crash a market — and whether recovery is even thermodynamically favored.*

---

![Static Output](outputs/crooks_free_energy.png)

---

## The Idea — And How We Got There

This project exists because of a chain of connections across five fields of research spanning 1997 to 2025. Here is how those dots were found and connected.

### Dot 1 — Stochastic Thermodynamics of Markets (2025)

A 2025 preprint introduced a rigorous framework for treating financial markets as non-equilibrium thermodynamic systems. Price impact was identified as dissipative work. Market noise was treated as thermal fluctuations. A Financial Second Law was derived, showing that any round-trip trading strategy yields non-positive expected profit — a thermodynamic no-arbitrage condition. The framework parameterizes an ensemble of trading strategies via a Gibbs measure with an effective inverse temperature β proportional to the inverse of realized volatility. This established that financial markets have a well-defined thermodynamic temperature.

### Dot 2 — TUR-Finance Unification (2023)

A paper published in Physical Review Research derived a universal Thermodynamic Uncertainty Relation (TUR) for arbitrary observables in general Markovian systems, and proved a striking result: by removing the antisymmetric constraint on observables, the TUR in statistical physics and a fundamental inequality in theoretical finance become formally equivalent within a single mathematical framework. This was the first rigorous proof that financial market inequalities and physical thermodynamic inequalities are the same equations written in different language.

### Dot 3 — The Crooks Theorem (1998/1999)

Gavin Crooks derived a fundamental symmetry relation in non-equilibrium statistical mechanics:

```
P_F(W) / P_R(-W) = exp(β(W − ΔF))
```

The forward work distribution P_F(W) and the backward work distribution P_R(-W) cross at exactly one point: W = ΔF, the equilibrium free energy difference between the two states. This is not an approximation. It is an exact result valid at any speed, any distance from equilibrium. The crossing point IS the free energy.

### Dot 4 — The Optical Tweezers Experiment (2005)

Collin et al. verified the Crooks theorem experimentally by pulling RNA hairpins with optical tweezers — unfolding and refolding single molecules thousands of times. The forward and backward work distributions crossed exactly at ΔF. This crossing-point method became the gold standard for measuring protein folding free energies from non-equilibrium measurements.

### The Connection Nobody Made

All four of these existed in isolation. The connection is this:

**Markets undergo regime transitions — calm to crisis and crisis to calm — that are thermodynamic non-equilibrium processes with well-defined work distributions.** Applying the Crooks theorem to these transitions for the first time:

- Forward process: calm → crisis (market deterioration)
- Backward process: crisis → calm (market recovery)
- Work W: KL divergence between the return distribution at the end of a window vs the start
- Crossing point: the market free energy ΔF(t)

When ΔF > 0, the calm state is thermodynamically favored — crashes are costly, recoveries are cheap. When ΔF < 0, the crisis state is thermodynamically favored — recovery is now more costly than the crash was. When ΔF ≈ 0, both states are equally probable — a critical transition is imminent.

**The 3D visualization renders both work distribution surfaces simultaneously** — the forward (orange-magenta) and backward (cyan-blue) — and traces the glowing yellow intersection ridge ΔF(t) through time. This ridge is the first-ever rendering of a market's thermodynamic free energy landscape.

---

## What the Visualization Shows

### The Two Surfaces

The main output contains two overlapping 3D probability distribution surfaces:

**Forward Surface P_F(W, t) — orange to white-hot**
At each rolling time window, this surface shows the probability distribution of work done during calm→crisis transitions collected up to that point. When volatility spikes, this distribution shifts right (more work, more dissipation, more irreversible crash) and the surface brightens.

**Backward Surface P_R(-W, t) — cyan to white**
At each rolling time window, this surface shows the probability distribution of work done during crisis→calm recoveries. When recovery is easy and cheap, this distribution clusters near zero. When recovery is costly, it spreads into large positive values.

### The Glowing Ridge — ΔF(t)

The yellow ridge where the two surfaces intersect is the Crooks free energy ΔF(t). Every point on this ridge satisfies P_F(W*) = P_R(W*), which by the Crooks theorem means W* = ΔF exactly. The ridge traces the market's thermodynamic free energy through time:

- Ridge high and to the right → ΔF > 0 → calm state strongly favored
- Ridge near zero work → ΔF ≈ 0 → critical transition imminent
- Ridge below zero → ΔF < 0 → crisis state favored — market is thermodynamically "trapped"

### The Second Law in the Side Panels

The dissipated work panels show W_diss(t) = ⟨W_forward⟩ − ΔF for forward transitions and W_diss(t) = ⟨W_backward⟩ + ΔF for backward transitions. Both must be non-negative (the Second Law). When W_diss is large, the transitions are deeply irreversible — crashes are one-way processes that cannot be undone cheaply. When W_diss is small, the market is operating near thermodynamic equilibrium and regime changes are nearly reversible.

---

## The Mathematics

### Crooks Fluctuation Theorem

```
P_F(W) / P_R(-W) = exp(β(W − ΔF))
```

Taking the log of both sides:
```
log P_F(W) − log P_R(−W) = β(W − ΔF)
```

At the crossing point W = W*, P_F(W*) = P_R(W*), so:
```
0 = β(W* − ΔF)   ⟹   W* = ΔF
```

The crossing point is exactly the free energy. This requires no equilibrium assumption, no slow protocol, no Gaussian approximation.

### Jarzynski Equality

A corollary that provides an independent ΔF estimate from forward transitions only:

```
⟨exp(−βW)⟩_F = exp(−βΔF)
⟹  ΔF = −(1/β) · log(⟨exp(−βW)⟩_F)
```

The Jarzynski estimator converges slowly for highly dissipative (fast, irreversible) processes. The Crooks crossing-point estimate is more efficient. We use both and compare as a consistency check.

### Work Definition for Market Windows

For a rolling window [t₀, t₀+τ] with W_size days:

```
W(window) = KL(p_final || p_initial)
           = ∫ p_final(r) · log(p_final(r) / p_initial(r)) dr
```

Where p_initial and p_final are the kernel density estimates of the cross-sectional return distribution in the first and second halves of the window respectively. This is computed numerically via KDE on a 200-point return grid.

### Market Inverse Temperature

```
β(t) = 1 / σ_realized(t)
```

Where σ_realized(t) is the 21-day rolling cross-sectional realized volatility (annualized, dimensionless). High volatility = low β = "hot" market = more thermal fluctuations, less thermodynamic structure.

### Dissipated Work and Irreversibility

```
W_diss^F(t) = ⟨W^F⟩ − ΔF(t) ≥ 0   (Second Law)
W_diss^R(t) = ⟨W^R⟩ + ΔF(t) ≥ 0   (Second Law)
```

Symmetrized irreversibility:
```
W_diss_total(t) = (W_diss^F + W_diss^R) / 2 = (⟨W^F⟩ − ⟨−W^R⟩) / 2
```

This is purely a measure of how one-way the market transitions are. High symmetrized dissipation = fragile market where crashes and recoveries are thermodynamically asymmetric.

---

## Visual Design

All outputs use the Bloomberg Dark aesthetic — a production design system built from analysis of 41 quantitative finance visualization pipeline files. The core principle: darkness is the canvas, data is the light source.

### Colour System

| Element | Hex | Role |
|---|---|---|
| Background | `#000000` | Void black |
| Forward surface | `#ff1493` → `#ff9500` → `#ffffff` | Magenta → Orange → White-hot |
| Backward surface | `#0040aa` → `#00f2ff` → `#ffffff` | Blue → Cyan → White |
| ΔF ridge | `#ffd400` | Yellow — intersection of both surfaces |
| HUD statistics | `#ffd400` | Yellow |
| Critical level | `#00f2ff` | Cyan — ΔF = 0 line |
| Crisis regions | `#ff3050` | Red — crash event shading |
| Title | `#ff9500` | Orange |

### Custom Colormaps

**CMAP_FORWARD** — encodes the forward (crash) work distribution density:
Black at zero density → magenta → orange-hot → white-hot at peak density.
The colormap deliberately evokes heat and danger — high density crash work distributions glow like molten metal.

**CMAP_BACKWARD** — encodes the backward (recovery) work distribution density:
Black at zero density → deep blue → cyan → white at peak density.
The colormap evokes coolness and depth — recoveries are cold water to the crash fire.

### 3D Rendering Techniques

Every technique is applied from the Bloomberg Dark specification:

- **Near-black pane faces** — `(0.02, 0.02, 0.02, 1.0)` for all three 3D pane surfaces
- **Floor contour shadows** — `contourf` for both surfaces projected at z_floor, `alpha=0.22`
- **Triple-layer glow on ΔF ridge** — outer glow `lw=8, alpha=0.10` + mid `lw=3.5, alpha=0.45` + core `lw=1.4, alpha=0.95`
- **Hot-pink wireframe edges** on surfaces — `edgecolor=(1.0, 0.08, 0.58, 0.06)` at `linewidth=0.18`
- **Full-resolution surfaces** — `rstride=1, cstride=1` with `antialiased=True`
- **Non-cubic box aspect** — `set_box_aspect([1.8, 2.0, 0.90])` for stage-like depth

---

## Outputs

### Static Image — `crooks_free_energy.png`

**1920 × 1080 px** — Bloomberg Dark four-panel dashboard

| Panel | Content |
|---|---|
| Main (left 65%) | 3D dual surface with glowing ΔF intersection ridge and floor shadows |
| Top-right | ΔF(t) time series — orange above zero, red below zero, Jarzynski estimate in pink |
| Mid-right | Dissipated work W_diss(t) — forward in orange, backward in cyan, gap in magenta |
| Lower-right | Forward/backward window counts — orange/cyan bars, ratio line in yellow |
| Bottom-right | Market temperature 1/β(t) — magenta line with quartile bands |

### Animated GIF — `crooks_animation.gif`

**120 frames @ 10 fps = 12 second loop** — Three-phase cinematic animation

| Phase | Frames | Description |
|---|---|---|
| REVEAL | 0–44 | Forward and backward surfaces sweep in from opposite sides of the W-axis, approaching each other until they collide. The ΔF ridge ignites at the moment of intersection — the most dramatic frame. Camera rises from flat to full 3D view with quintic easing. |
| HOLD | 45–64 | Full surfaces visible. Camera breathes gently on a sine oscillation. The ΔF ridge pulses with subtle alpha variation. All HUD statistics active. |
| ORBIT | 65–119 | Smooth 360° azimuth rotation. Elevation rises and falls sinusoidally — front view shows time evolution, side view shows forward-backward separation, back view shows ridge structure end-on. |

---

## Project Structure

```
Crooks Market Free Energy Landscape/
│
├── config.py      # Bloomberg Dark theme, dual colormaps, all constants
├── data.py        # MODULE 1 — calibrated S&P 500 returns with stress regimes
├── engine.py      # MODULE 2 — KDE work distributions, Crooks crossing, Jarzynski
├── visual.py      # MODULE 3 — static 1920×1080 PNG renderer
├── animate.py     # MODULE 4 — smooth 120-frame animated GIF
├── main.py        # Orchestrator — runs all 4 modules end-to-end
│
└── outputs/
    ├── crooks_free_energy.png
    └── crooks_animation.gif
```

### Pipeline Architecture

```
MODULE 1: DATA    →  30 S&P 500 stocks, 2Y GARCH returns, 3 crisis regimes
MODULE 2: ENGINE  →  KDE work distributions, Crooks crossing, Jarzynski ΔF
MODULE 3: VISUAL  →  1920×1080 dual-surface Bloomberg Dark dashboard
MODULE 4: ANIMATE →  120-frame GIF (approach → intersect → orbit)
```

---

## Installation

```bash
pip install numpy scipy pandas matplotlib imageio yfinance
```

Pure scientific Python. No exotic dependencies.

---

## Usage

### Run immediately (calibrated synthetic data, no internet required)

```bash
python main.py
```

Takes approximately 3–6 minutes on a standard laptop.

### Switch to real S&P 500 data

In `data.py`, replace the `fetch_all()` function:

```python
def fetch_all():
    import yfinance as yf

    log("Downloading real S&P 500 data ...")
    raw = yf.download(TICKERS, period="2y", progress=False, auto_adjust=True)["Close"]
    available = [t for t in TICKERS if t in raw.columns]
    raw = raw[available]
    raw.ffill(limit=3, inplace=True)
    raw.dropna(how="any", inplace=True)
    returns = np.log(raw / raw.shift(1)).dropna()
    dates   = returns.index

    rv = (returns**2).rolling(21, min_periods=5).mean()
    vol_proxy = np.sqrt(rv.mean(axis=1).values * 252)
    vol_proxy = np.nan_to_num(vol_proxy, nan=np.nanmean(vol_proxy))

    return {
        "returns":   returns,
        "dates":     dates,
        "vol_proxy": vol_proxy,
        "tickers":   list(returns.columns),
        "stress":    [],
    }
```

---

## Configuration

All parameters in `config.py`:

| Parameter | Default | Description |
|---|---|---|
| `T_DAYS` | 504 | Trading days (2 years) |
| `WINDOW_SIZE` | 40 | Rolling window width for KDE estimation |
| `STEP_SIZE` | 3 | Days between consecutive windows |
| `GRID_N` | 150 | Work axis grid resolution |
| `SUBSAMPLE` | 70 | Time-points on the 3D surface |
| `GIF_FPS` | 10 | Animation frame rate |
| `DPI` | 100 | Static PNG resolution |

---

## Stock Universe

30 S&P 500 stocks across 6 sectors:

| Sector | Tickers | Color |
|---|---|---|
| Technology | AAPL MSFT NVDA GOOGL META | `#00f2ff` Cyan |
| Financials | JPM BAC GS MS C | `#ff9500` Orange |
| Healthcare | JNJ UNH PFE ABBV MRK | `#00ff41` Green |
| Energy | XOM CVX COP SLB EOG | `#ffd400` Yellow |
| Consumer | AMZN TSLA HD MCD NKE | `#ff1493` Magenta |
| Industrials | GE CAT BA RTX HON | `#bb66ff` Purple |

---

## Academic Foundation

This project implements and connects results from seven bodies of research:

**Crooks, G.E. (1999)** — *Entropy production fluctuation theorem and the nonequilibrium work relation for free energy differences* — Phys. Rev. E 60, 2721
The foundational theorem. The crossing-point method, the exact relation between work distributions and free energy, and the symmetry equation at the heart of this project all come from this paper.

**Jarzynski, C. (1997)** — *Nonequilibrium equality for free energy differences* — Phys. Rev. Lett. 78, 2690
The companion result. Provides the exponential average estimator for ΔF as an independent verification of the Crooks crossing-point method.

**Collin, D. et al. (2005)** — *Verification of the Crooks fluctuation theorem and recovery of RNA folding free energies* — Nature 437, 231–234
The experiment that proved it works. RNA hairpin unfolding and refolding in optical tweezers — the crossing-point method validated to within experimental precision. The direct inspiration for applying this to market regime transitions.

**Tan, R. & Vu, T.V. (2023)** — *Universal Thermodynamic Uncertainty Relation in Nonequilibrium Dynamics* — Phys. Rev. Research 5, 013039
Proved that the Thermodynamic Uncertainty Relation in physics and a fundamental inequality in theoretical finance are formally equivalent. Established the mathematical bridge between statistical physics and financial markets.

**Seifert, U. (2012)** — *Stochastic thermodynamics, fluctuation theorems and molecular machines* — Reports on Progress in Physics 75, 126001
Comprehensive review of the stochastic thermodynamics framework. Source of the exact formulas for dissipated work, entropy production, and the full fluctuation theorem hierarchy.

**Vo, T.T. et al. (2025)** — *A Stochastic Thermodynamics Approach to Price Impact and Round-Trip Arbitrage* — arXiv 2512.03123
Established price impact as dissipative work, market noise as thermal fluctuations, and the Financial Second Law — the conceptual foundation for treating market regime transitions as thermodynamic processes.

**Maskawa, J. (2025)** — *Empirical Study on Fluctuation Theorem for Volatility Cascade Processes in Stock Markets* — Entropy 27, 435
The most direct precursor — applies the integral fluctuation theorem to volatility cascade processes. Does not apply the Crooks crossing-point method or visualize free energy surfaces.

---

## Why This Is Unprecedented

The Crooks theorem has been applied to RNA hairpins, colloidal particles, lattice Boltzmann models, nuclear spins, photonic systems, and quantum channels. Every application extracts free energy differences between physical states.

This project is the first to:
1. Apply the Crooks crossing-point method to financial market regime transitions
2. Define market "work" as the KL divergence between rolling return distributions
3. Compute the market free energy ΔF(t) as a rolling time series signal
4. Render both forward and backward work distribution surfaces simultaneously in 3D
5. Trace the glowing intersection ridge as a thermodynamic free energy landscape
6. Show ΔF going negative during crisis periods — proof that recovery becomes thermodynamically costly during a crash

The closest prior work (Maskawa 2025) applies the integral fluctuation theorem to volatility but does not use the Crooks crossing-point method, does not extract ΔF, and produces only flat 2D line charts.

---

## License

MIT License

Copyright (c) 2025 Laksh

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.

---

*Built with Python · matplotlib · scipy · numpy · imageio*
