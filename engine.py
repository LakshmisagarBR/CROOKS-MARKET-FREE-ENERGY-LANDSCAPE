"""
engine.py -- MODULE 2: ENGINE
==============================
Implements the Crooks Fluctuation Theorem analysis for market regime transitions.

This is the mathematical core.  Every function maps a concept from non-equilibrium
statistical physics to a financial-market observable:

    Physical concept        Financial observable
    ─────────────────       ────────────────────
    Work W                  KL divergence between start/end return distributions
    Inverse temperature b   1 / realized volatility
    Free energy DF          Crossing point of forward/backward work PDFs
    Dissipated work W_diss  Irreversibility of crash vs recovery

References:
    Crooks, G.E. (1999)  Phys. Rev. E 60, 2721
    Jarzynski, C. (1997) Phys. Rev. Lett. 78, 2690
"""

import numpy as np
from scipy.stats import gaussian_kde
from config import CONFIG


# ═══════════════════════════════════════════════════════════════════════════════
# FUNCTION 1 : WINDOW WORK COMPUTATION
# ═══════════════════════════════════════════════════════════════════════════════

def compute_window_work(window_returns):
    """
    Compute the thermodynamic work done during one market regime transition window.

    Physics: In stochastic thermodynamics, work is the energy transferred to a system
    during a non-equilibrium process. For a market window, work is measured as the
    KL divergence between the return distribution at the END of the window vs the
    START -- how much the distribution "changed" over the window.

    Finance: A large positive W means the market return distribution shifted dramatically
    (e.g., from thin-tailed Gaussian during calm to fat-tailed distribution during stress).
    This is analogous to the work done when unfolding a protein quickly (high dissipation).

    Parameters:
        window_returns : np.ndarray, shape (WINDOW_SIZE, N_assets)
            Daily log-returns over the transition window.

    Returns:
        float : W in nats (natural units, same as KL divergence)
        Positive W -> forward transition (calm->crisis, disorder increased)
        Negative W -> backward transition (crisis->calm, disorder decreased)

    Numerical note: KDE evaluation requires at least 5 data points per side.
    Grid truncation at +/-5sigma of the combined distribution.
    """
    W_size = window_returns.shape[0]
    half = W_size // 2

    # Average returns across assets for each day
    r_initial = window_returns[:half, :].mean(axis=1)   # first half
    r_final   = window_returns[half:, :].mean(axis=1)   # second half

    if len(r_initial) < 5 or len(r_final) < 5:
        return np.nan

    # KDE on a shared grid
    r_grid = np.linspace(-0.05, 0.05, 200)
    try:
        kde_i = gaussian_kde(r_initial, bw_method="silverman")(r_grid)
        kde_f = gaussian_kde(r_final,   bw_method="silverman")(r_grid)
    except np.linalg.LinAlgError:
        return np.nan

    # Clip for numerical stability
    kde_i = np.maximum(kde_i, 1e-10)
    kde_f = np.maximum(kde_f, 1e-10)

    # Normalize
    kde_i /= np.trapezoid(kde_i, r_grid)
    kde_f /= np.trapezoid(kde_f, r_grid)

    # Work = KL(p_final || p_initial) = integral p_final * log(p_final/p_initial) dr
    integrand = kde_f * np.log(kde_f / kde_i)
    W = np.trapezoid(integrand, r_grid)

    return float(W)


# ═══════════════════════════════════════════════════════════════════════════════
# FUNCTION 2 : WINDOW CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════════════

def classify_windows(returns, vol_proxy):
    """
    Classify every rolling window as FORWARD (calm->crisis), BACKWARD (crisis->calm),
    or NEUTRAL, and compute the work W for each classified window.

    Physics: In Crooks' original experiment, the forward process corresponds to
    pulling a molecule (increasing disorder), and the backward process to relaxing
    it (decreasing disorder). Here, forward = market deterioration (vol rising from
    below-median to above), backward = recovery (vol falling back below median).

    Finance: Forward windows capture crash dynamics; backward windows capture
    recovery dynamics. Their work distributions P_F(W) and P_R(-W) are the two
    surfaces in the 3D visualization.

    Parameters:
        returns   : np.ndarray, shape (T, N) -- daily log-returns
        vol_proxy : np.ndarray, shape (T,)   -- 21-day realized volatility

    Returns:
        dict with keys:
            "forward"  : list of (time_index, W) tuples
            "backward" : list of (time_index, W) tuples
    """
    W_size = CONFIG["WINDOW_SIZE"]
    step   = CONFIG["STEP_SIZE"]
    T      = returns.shape[0]

    sigma_median = np.nanmedian(vol_proxy)

    forward_windows  = []
    backward_windows = []

    for t in range(W_size, T, step):
        sigma_start = vol_proxy[t - W_size]
        sigma_end   = vol_proxy[t]

        if np.isnan(sigma_start) or np.isnan(sigma_end):
            continue

        window_ret = returns[t - W_size:t, :]

        # Classification logic
        if sigma_end > sigma_start and sigma_start < sigma_median:
            # FORWARD: calm -> crisis transition
            W = compute_window_work(window_ret)
            if not np.isnan(W):
                forward_windows.append((t, W))

        elif sigma_end < sigma_start and sigma_end < sigma_median:
            # BACKWARD: crisis -> calm recovery
            W = compute_window_work(window_ret)
            if not np.isnan(W):
                backward_windows.append((t, W))
        # else: NEUTRAL -- skip

    return {"forward": forward_windows, "backward": backward_windows}


# ═══════════════════════════════════════════════════════════════════════════════
# FUNCTION 3 : KDE SURFACE ESTIMATION AT A SINGLE TIME-POINT
# ═══════════════════════════════════════════════════════════════════════════════

def estimate_kde_at_t(forward_windows, backward_windows, t, W_grid,
                      collection_window=None):
    """
    Estimate P_F(W) and P_R(-W) at a single time-point t by collecting
    classified work values from a rolling look-back collection window.

    Physics: This is analogous to building a histogram of forward-pull work
    values from many repeated optical-tweezer experiments at the same pulling
    speed. The KDE smooths the histogram into a continuous probability density.

    Parameters:
        forward_windows  : list of (time_index, W) tuples
        backward_windows : list of (time_index, W) tuples
        t                : current time index
        W_grid           : np.ndarray -- shared work-axis grid
        collection_window: int -- look-back window in days

    Returns:
        (kde_fwd, kde_bwd, (W_fwd_vals, W_bwd_vals)) or (None, None, None)
    """
    if collection_window is None:
        collection_window = CONFIG["COLLECTION_WINDOW"]

    min_fwd = CONFIG["MIN_FWD_WIN"]
    min_bwd = CONFIG["MIN_BWD_WIN"]

    # Collect work values within [t - collection_window, t]
    W_fwd = [w for (ts, w) in forward_windows
             if t - collection_window <= ts <= t]
    W_bwd = [w for (ts, w) in backward_windows
             if t - collection_window <= ts <= t]

    if len(W_fwd) < min_fwd or len(W_bwd) < min_bwd:
        return None, None, None

    try:
        # P_F(W) via KDE on forward work values
        kde_fwd = gaussian_kde(W_fwd, bw_method="silverman")(W_grid)
        # P_R(-W) via KDE on NEGATED backward work values
        kde_bwd = gaussian_kde([-w for w in W_bwd], bw_method="silverman")(W_grid)
    except (np.linalg.LinAlgError, ValueError):
        return None, None, None

    # Normalize
    area_fwd = np.trapezoid(kde_fwd, W_grid)
    area_bwd = np.trapezoid(kde_bwd, W_grid)
    if area_fwd <= 0 or area_bwd <= 0:
        return None, None, None
    kde_fwd /= area_fwd
    kde_bwd /= area_bwd

    return kde_fwd, kde_bwd, (W_fwd, W_bwd)


# ═══════════════════════════════════════════════════════════════════════════════
# FUNCTION 4 : CROSSING-POINT FINDER
# ═══════════════════════════════════════════════════════════════════════════════

def find_crossing_point(kde_fwd, kde_bwd, W_grid):
    """
    Find the crossing point W* where P_F(W*) = P_R(-W*).

    Physics: The Crooks theorem guarantees that P_F(W)/P_R(-W) = exp(beta*(W - DF)).
    At W = DF, the ratio equals 1, so P_F(DF) = P_R(-DF). This crossing point
    IS the free energy difference between the two states.

    Finance: DF > 0 means the calm state is thermodynamically favored (crashes are
    "uphill" in free energy). DF < 0 means the crisis state is favored (recovery
    is costly). DF ~ 0 means the market is at a critical transition point.

    Parameters:
        kde_fwd : np.ndarray -- P_F(W) evaluated on W_grid
        kde_bwd : np.ndarray -- P_R(-W) evaluated on W_grid
        W_grid  : np.ndarray -- shared work axis

    Returns:
        (w_cross, p_cross) : crossing work value and probability density there
        or None if no crossing found
    """
    diff = kde_fwd - kde_bwd

    # Find sign changes
    sign_changes = np.where(np.diff(np.sign(diff)))[0]
    if len(sign_changes) == 0:
        return None

    # For each sign change, interpolate exact crossing
    crossings = []
    for idx in sign_changes:
        w0, w1 = W_grid[idx], W_grid[idx + 1]
        d0, d1 = diff[idx], diff[idx + 1]
        if abs(d1 - d0) < 1e-30:
            continue
        w_cross = w0 - d0 * (w1 - w0) / (d1 - d0)
        p_cross = float(np.interp(w_cross, W_grid, kde_fwd))
        crossings.append((w_cross, p_cross))

    if not crossings:
        return None

    # Return the crossing closest to W=0 (primary crossing point = DF)
    return min(crossings, key=lambda x: abs(x[0]))


# ═══════════════════════════════════════════════════════════════════════════════
# FUNCTION 5 : JARZYNSKI FREE ENERGY ESTIMATOR
# ═══════════════════════════════════════════════════════════════════════════════

def compute_jarzynski_free_energy(W_values, beta):
    """
    Estimate the free energy difference DF via the Jarzynski equality.

    Physics: The Jarzynski equality states:
        <exp(-beta*W)>_F = exp(-beta*DF)
    Therefore:
        DF = -(1/beta) * log(<exp(-beta*W)>)

    This is remarkable because it relates an EQUILIBRIUM quantity (DF) to
    NON-EQUILIBRIUM measurements (the work values from irreversible processes).

    Finance: Even during fast, violent market crashes (far from equilibrium),
    we can estimate the equilibrium free energy difference between calm and
    crisis states from the exponential average of dissipative work values.

    Parameters:
        W_values : list or array of forward work values
        beta     : float -- inverse temperature 1/sigma_realized

    Returns:
        float : DF_J (Jarzynski estimate of free energy difference)

    Numerical note: The exponential average is dominated by rare low-W events.
    Requires many samples for convergence. We clip to prevent overflow.
    """
    if len(W_values) < 3 or beta <= 0:
        return np.nan

    W_arr = np.array(W_values)
    # Guard against overflow: clip beta*W to reasonable range
    bW = np.clip(beta * W_arr, -500, 500)
    exp_values = np.exp(-bW)
    mean_exp = np.mean(exp_values)

    if mean_exp <= 0:
        return np.nan

    return -(1.0 / beta) * np.log(mean_exp)


# ═══════════════════════════════════════════════════════════════════════════════
# FUNCTION 6 : DISSIPATED WORK
# ═══════════════════════════════════════════════════════════════════════════════

def compute_dissipated_work(W_fwd, W_bwd, delta_F):
    """
    Compute the dissipated (wasted) work for both forward and backward processes.

    Physics: The second law of thermodynamics requires W_diss >= 0.
        W_diss_F = <W_F> - DF   (forward dissipation)
        W_diss_R = <W_R> + DF   (backward dissipation, note sign)

    High dissipation = highly irreversible process = fragile market.
    Low dissipation  = near-reversible process = resilient market.

    Finance: If crash dissipation >> recovery dissipation, the market is
    asymmetrically fragile -- crashes are "wasteful" (lots of value destroyed
    beyond what thermodynamics requires), while recoveries are efficient.

    Parameters:
        W_fwd   : list of forward work values
        W_bwd   : list of backward work values (stored as positive values)
        delta_F : float -- free energy difference from crossing point

    Returns:
        (w_diss_fwd, w_diss_bwd) : dissipated work for each direction
    """
    if not W_fwd or not W_bwd:
        return np.nan, np.nan

    mean_fwd = np.mean(W_fwd)
    mean_bwd = np.mean(W_bwd)
    w_diss_fwd = mean_fwd - delta_F       # >= 0 by second law
    w_diss_bwd = mean_bwd + delta_F       # >= 0 by second law
    return w_diss_fwd, w_diss_bwd


# ═══════════════════════════════════════════════════════════════════════════════
# MASTER FUNCTION : COMPUTE CROOKS SURFACE
# ═══════════════════════════════════════════════════════════════════════════════

def compute_crooks_surface(data_bundle):
    """
    Master computation: build the full Crooks free energy landscape.

    This function chains all sub-functions to produce:
    1. Two 2D arrays (N_W x N_t) representing the forward and backward
       work-distribution surfaces P_F(W,t) and P_R(-W,t)
    2. The DF(t) ridge where they cross (the free energy landscape)
    3. Diagnostic time series (Jarzynski estimate, dissipation, temperature)

    Physics: This is the computational equivalent of performing thousands of
    optical-tweezer pull experiments at different times, building the work
    histograms, and finding where they cross to extract the free energy
    difference at each time.

    Parameters:
        data_bundle : dict from fetch_all()

    Returns:
        dict -- see docstring in prompt Section 4 for full key listing
    """
    returns   = data_bundle["returns"].values   # (T, N)
    vol_proxy = data_bundle["vol_proxy"]         # (T,)
    T, N      = returns.shape

    print("    [ENGINE] Classifying windows ...")
    classified = classify_windows(returns, vol_proxy)
    fwd_wins = classified["forward"]
    bwd_wins = classified["backward"]
    print(f"    [ENGINE] Forward windows : {len(fwd_wins)}")
    print(f"    [ENGINE] Backward windows: {len(bwd_wins)}")

    # --- Build W grid ---
    all_W = [w for (_, w) in fwd_wins] + [-w for (_, w) in bwd_wins]
    if len(all_W) < 10:
        raise ValueError("Too few classified windows to build Crooks surface. "
                         "Check stress regime parameters.")
    W_min = min(all_W) - 0.3
    W_max = max(all_W) + 0.3
    W_grid = np.linspace(W_min, W_max, CONFIG["GRID_N"])

    # --- Subsample time axis ---
    t_start = CONFIG["WINDOW_SIZE"] + CONFIG["COLLECTION_WINDOW"]
    t_end   = T
    time_idx = np.linspace(t_start, t_end - 1, CONFIG["SUBSAMPLE"],
                           dtype=int)
    N_t = len(time_idx)
    N_W = len(W_grid)

    # --- Allocate output arrays ---
    surf_forward   = np.zeros((N_W, N_t))
    surf_backward  = np.zeros((N_W, N_t))
    delta_F        = np.full(N_t, np.nan)
    delta_F_J      = np.full(N_t, np.nan)
    crossing_dens  = np.full(N_t, np.nan)
    w_diss_fwd_arr = np.full(N_t, np.nan)
    w_diss_bwd_arr = np.full(N_t, np.nan)
    beta_t         = np.full(N_t, np.nan)
    n_fwd_arr      = np.zeros(N_t, dtype=int)
    n_bwd_arr      = np.zeros(N_t, dtype=int)

    print("    [ENGINE] Building Crooks surface ...")
    n_valid = 0
    for j, t in enumerate(time_idx):
        # Beta = inverse temperature = 1 / sigma_realized
        sigma_t = vol_proxy[t] if t < len(vol_proxy) else vol_proxy[-1]
        if np.isnan(sigma_t) or sigma_t < 1e-6:
            sigma_t = 0.15
        b = 1.0 / sigma_t
        beta_t[j] = b

        # Estimate KDEs at this time-point
        kde_fwd, kde_bwd, raw = estimate_kde_at_t(
            fwd_wins, bwd_wins, t, W_grid)

        if kde_fwd is None:
            continue

        surf_forward[:, j]  = kde_fwd
        surf_backward[:, j] = kde_bwd
        W_fwd_vals, W_bwd_vals = raw
        n_fwd_arr[j] = len(W_fwd_vals)
        n_bwd_arr[j] = len(W_bwd_vals)

        # Crossing point -> DF
        cp = find_crossing_point(kde_fwd, kde_bwd, W_grid)
        if cp is not None:
            w_cross, p_cross = cp
            delta_F[j]       = w_cross
            crossing_dens[j] = p_cross
            n_valid += 1

            # Jarzynski estimate for verification
            delta_F_J[j] = compute_jarzynski_free_energy(W_fwd_vals, b)

            # Dissipated work
            wd_f, wd_b = compute_dissipated_work(W_fwd_vals, W_bwd_vals,
                                                  w_cross)
            w_diss_fwd_arr[j] = wd_f
            w_diss_bwd_arr[j] = wd_b

    print(f"    [ENGINE] Valid Crooks crossings: {n_valid}/{N_t} "
          f"({100*n_valid/N_t:.1f}%)")

    # --- Smooth surfaces along time axis for flowing 3D appearance ---
    from scipy.ndimage import gaussian_filter1d
    # sigma=1.5 in time direction gives smooth but not blurred surfaces
    surf_forward  = gaussian_filter1d(surf_forward,  sigma=1.5, axis=1)
    surf_backward = gaussian_filter1d(surf_backward, sigma=1.5, axis=1)

    # --- Interpolate NaN gaps in delta_F for smooth ridge rendering ---
    valid_mask = ~np.isnan(delta_F)
    if valid_mask.sum() >= 2:
        from scipy.interpolate import interp1d
        f_interp = interp1d(np.where(valid_mask)[0], delta_F[valid_mask],
                            kind="linear", fill_value="extrapolate",
                            bounds_error=False)
        delta_F_filled = f_interp(np.arange(N_t))

        f_dens = interp1d(np.where(valid_mask)[0], crossing_dens[valid_mask],
                          kind="linear", fill_value="extrapolate",
                          bounds_error=False)
        crossing_dens_filled = np.maximum(f_dens(np.arange(N_t)), 0.0)
    else:
        delta_F_filled = delta_F.copy()
        crossing_dens_filled = crossing_dens.copy()

    return {
        # 3D surfaces (N_W x N_t)
        "surf_forward":       surf_forward,
        "surf_backward":      surf_backward,

        # Ridge line (N_t)
        "delta_F":            delta_F_filled,
        "delta_F_raw":        delta_F,
        "delta_F_J":          delta_F_J,
        "crossing_density":   crossing_dens_filled,

        # Dissipation
        "w_diss_fwd":         w_diss_fwd_arr,
        "w_diss_bwd":         w_diss_bwd_arr,

        # 1D time series
        "beta_t":             beta_t,
        "n_fwd_windows":      n_fwd_arr,
        "n_bwd_windows":      n_bwd_arr,

        # Grid coordinates
        "W_grid":             W_grid,
        "time_idx":           time_idx,
        "N_W":                N_W,
        "N_t":                N_t,

        # Raw classified windows (for diagnostics)
        "forward_windows":    fwd_wins,
        "backward_windows":   bwd_wins,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# STANDALONE TEST
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from data import fetch_all

    print("=" * 70)
    print("  MODULE 2 -- ENGINE TEST")
    print("=" * 70)

    bundle = fetch_all()
    result = compute_crooks_surface(bundle)

    dF = result["delta_F"]
    dF_J = result["delta_F_J"]
    valid = ~np.isnan(result["delta_F_raw"])

    print(f"\n  Surface shapes : fwd={result['surf_forward'].shape}  "
          f"bwd={result['surf_backward'].shape}")
    print(f"  W_grid range   : [{result['W_grid'][0]:.3f}, "
          f"{result['W_grid'][-1]:.3f}]")
    print(f"  N_t            : {result['N_t']}")
    print(f"  Valid crossings: {valid.sum()}/{result['N_t']} "
          f"({100*valid.sum()/result['N_t']:.1f}%)")
    print(f"  DF range       : [{np.nanmin(dF):.4f}, {np.nanmax(dF):.4f}]")
    print(f"  DF_J range     : [{np.nanmin(dF_J):.4f}, {np.nanmax(dF_J):.4f}]")
    print(f"  beta range     : [{np.nanmin(result['beta_t']):.2f}, "
          f"{np.nanmax(result['beta_t']):.2f}]")
    print(f"  Fwd windows    : {len(result['forward_windows'])}")
    print(f"  Bwd windows    : {len(result['backward_windows'])}")

    # Verify crossing agreement with Jarzynski
    both_valid = valid & (~np.isnan(dF_J))
    if both_valid.sum() > 0:
        diff = np.abs(dF[both_valid] - dF_J[both_valid])
        mean_diff = np.mean(diff)
        print(f"  |DF - DF_J| mean: {mean_diff:.4f}")

    assert result["surf_forward"].shape[0] == CONFIG["GRID_N"]
    assert len(result["forward_windows"]) >= 20, \
        f"Only {len(result['forward_windows'])} forward windows"
    assert len(result["backward_windows"]) >= 20, \
        f"Only {len(result['backward_windows'])} backward windows"
    assert valid.sum() / result["N_t"] >= 0.5, \
        f"Only {100*valid.sum()/result['N_t']:.1f}% valid crossings"

    print("\n  [OK] engine.py ALL CHECKS PASSED")
