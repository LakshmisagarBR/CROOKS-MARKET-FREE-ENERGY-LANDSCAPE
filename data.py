"""
data.py — MODULE 1: DATA
=========================
Generates calibrated GARCH(1,1) synthetic market data with Cholesky-correlated
returns and three embedded stress regimes that force clear forward/backward
regime transitions for the Crooks Fluctuation Theorem visualization.

The three stress regimes create the distinct work-distribution spikes essential
for producing visible P_F / P_R surface separation and Crooks crossing points.

Output:
    dict with keys:
        returns   — pd.DataFrame (T × N)
        dates     — pd.DatetimeIndex
        vol_proxy — np.ndarray (T,) : 21-day rolling realized vol, annualized
        tickers   — list[str]
        stress    — list of (start, end, vol_multiplier) tuples
"""

import numpy as np
import pandas as pd
from config import TICKERS, SECTORS, CONFIG


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 1 — SYNTHETIC MARKET DATA GENERATOR
# ═══════════════════════════════════════════════════════════════════════════════

def _build_sector_correlation_matrix(n_assets=30, n_per_sector=5,
                                     intra=0.55, inter=0.18):
    """
    Build a 6-sector block correlation matrix.

    Physics analogy: intra-sector correlation is like coupling strength between
    neighbouring spins in a lattice; inter-sector is the long-range coupling.

    Parameters:
        n_assets     : total number of assets
        n_per_sector : assets per sector block
        intra        : within-sector pairwise correlation
        inter        : between-sector pairwise correlation

    Returns:
        np.ndarray shape (n_assets, n_assets) — positive-definite correlation matrix
    """
    C = np.full((n_assets, n_assets), inter)
    for s in range(n_assets // n_per_sector):
        sl = slice(s * n_per_sector, (s + 1) * n_per_sector)
        C[sl, sl] = intra
    np.fill_diagonal(C, 1.0)
    return C


def _garch_variance_path(T, omega, alpha, beta_g, seed_var, rng):
    """
    Generate a GARCH(1,1) conditional-variance path.

    σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}

    Parameters:
        T        : number of time steps
        omega    : long-run variance weight  (4e-6 calibrated to S&P 500)
        alpha    : shock impact coefficient   (0.09)
        beta_g   : persistence coefficient    (0.88)
        seed_var : initial variance σ²_0
        rng      : numpy random generator

    Returns:
        np.ndarray shape (T,) — conditional variance path
    """
    var = np.empty(T)
    var[0] = seed_var
    z = rng.standard_normal(T)
    for t in range(1, T):
        eps_sq = var[t - 1] * z[t - 1] ** 2
        var[t] = omega + alpha * eps_sq + beta_g * var[t - 1]
        var[t] = max(var[t], 1e-10)
    return var


def fetch_all():
    """
    Generate calibrated synthetic market data for Crooks analysis.

    Physics: The three embedded stress regimes act as "pulling experiments" —
    analogous to optical-tweezer pulls on RNA hairpins. Each regime forces a
    forward (calm→crisis) transition followed by a backward (crisis→calm)
    recovery, generating the paired work distributions needed for the Crooks
    fluctuation theorem.

    Financial interpretation: The GARCH(1,1) process captures volatility
    clustering (the tendency of large moves to follow large moves), while
    the Cholesky correlation structure captures cross-asset contagion during
    stress events.

    Returns:
        dict with keys:
            returns   : pd.DataFrame (504 × 30) daily log-returns
            dates     : pd.DatetimeIndex (504 trading days)
            vol_proxy : np.ndarray (504,) 21-day rolling realized vol, annualized
            tickers   : list[str] (30 tickers)
            stress    : list of (start, end, multiplier) tuples
    """
    rng = np.random.default_rng(CONFIG["SEED"])
    T = CONFIG["T_DAYS"]
    N = len(TICKERS)

    # --- GARCH(1,1) parameters (calibrated to S&P 500 2022-2024) ---
    omega   = 4e-6
    alpha   = 0.09
    beta_g  = 0.88
    base_mu = 0.0003          # daily drift ≈ 7.5% annualized

    # --- Stress regimes ---
    stress_regimes = [
        (80,  110, 2.5),      # mild correction
        (210, 270, 4.2),      # sharp crash
        (380, 420, 5.8),      # flash crash
    ]

    # --- Sector correlation matrix → Cholesky factor ---
    C = _build_sector_correlation_matrix(N, n_per_sector=5)
    L = np.linalg.cholesky(C)

    # --- Generate GARCH variance path (single representative) ---
    seed_var = (0.015) ** 2   # initial daily vol ≈ 1.5%
    var_path = _garch_variance_path(T, omega, alpha, beta_g, seed_var, rng)

    # --- Apply stress regime multipliers ---
    vol_mult = np.ones(T)
    for s_start, s_end, s_mult in stress_regimes:
        # Ramp up over first third, sustain, ramp down over last third
        length = s_end - s_start
        ramp_len = max(length // 3, 1)
        for d in range(length):
            day = s_start + d
            if day >= T:
                break
            if d < ramp_len:
                frac = d / ramp_len
            elif d >= length - ramp_len:
                frac = (length - d) / ramp_len
            else:
                frac = 1.0
            vol_mult[day] = 1.0 + (s_mult - 1.0) * frac

    stressed_var = var_path * (vol_mult ** 2)

    # --- Generate correlated returns ---
    Z = rng.standard_normal((T, N))
    Z_corr = Z @ L.T                            # apply Cholesky correlation

    sigma_t = np.sqrt(stressed_var)              # (T,)
    returns_arr = base_mu + sigma_t[:, None] * Z_corr

    # --- Negative drift during stress (crisis = falling prices) ---
    for s_start, s_end, s_mult in stress_regimes:
        for d in range(s_start, min(s_end, T)):
            returns_arr[d, :] -= 0.003 * (s_mult / 3.0)

    # --- Build DataFrame ---
    dates = pd.bdate_range(start="2023-01-03", periods=T)
    returns_df = pd.DataFrame(returns_arr, index=dates, columns=TICKERS)

    # --- 21-day rolling realized volatility (annualized) ---
    rolling_var = pd.Series(
        np.mean(returns_arr ** 2, axis=1)
    ).rolling(window=21, min_periods=5).mean().values
    vol_proxy = np.sqrt(rolling_var) * np.sqrt(252)
    # Fill leading NaNs with first valid value
    first_valid = np.nanargmin(np.isnan(vol_proxy).astype(int))
    vol_proxy[:first_valid] = vol_proxy[first_valid]

    return {
        "returns":   returns_df,
        "dates":     dates,
        "vol_proxy": vol_proxy,
        "tickers":   TICKERS,
        "stress":    stress_regimes,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# STANDALONE TEST
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 70)
    print("  MODULE 1 — DATA GENERATION TEST")
    print("=" * 70)
    bundle = fetch_all()

    ret = bundle["returns"]
    vol = bundle["vol_proxy"]

    print(f"\n  returns shape : {ret.shape}  (expected 504 × 30)")
    print(f"  dates range   : {bundle['dates'][0].date()} -> {bundle['dates'][-1].date()}")
    print(f"  vol_proxy     : min={np.nanmin(vol):.4f}  max={np.nanmax(vol):.4f}")
    print(f"  NaN in vol    : {np.isnan(vol).sum()}")
    print(f"  tickers       : {len(bundle['tickers'])} stocks")
    print(f"  stress regimes: {bundle['stress']}")

    # Verify stress spikes
    for s, e, m in bundle["stress"]:
        peak_vol = np.nanmax(vol[s:e])
        calm_vol = np.nanmedian(vol[:s])
        print(f"  Regime [{s}:{e}] mult={m:.1f}  "
              f"peak_vol={peak_vol:.4f}  calm_vol={calm_vol:.4f}  "
              f"ratio={peak_vol / calm_vol:.1f}x")

    assert ret.shape == (504, 30), f"Shape mismatch: {ret.shape}"
    assert np.isnan(vol).sum() == 0, "NaN in vol_proxy"
    print("\n  [OK] data.py ALL CHECKS PASSED")
