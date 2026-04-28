"""TTF options market data utilities.

Provides a vol-surface interpolator that returns implied vol for any strike
or delta input, plus a sample TTF surface with realistic level and smile.

Surface format
--------------
A vol surface is a nested dict ``{maturity_in_years: {strike: implied_vol}}``.
Strikes are in EUR/MWh, vols are decimals (0.50 = 50%), maturities are
expressed in years (1M = 1/12, 3M = 0.25, ...).
"""

from __future__ import annotations

from collections.abc import Mapping
from math import exp, log, sqrt

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.stats import norm

VolSurface = Mapping[float, Mapping[float, float]]


def _smile_spline(smile: Mapping[float, float]) -> CubicSpline:
    """Build a cubic spline across strike for a single-maturity smile."""
    strikes = np.array(sorted(smile.keys()), dtype=float)
    if len(strikes) < 2:
        raise ValueError("Need at least two strikes to interpolate a smile.")
    vols = np.array([smile[float(k)] if float(k) in smile else smile[k] for k in strikes])
    # Natural BC keeps the wings well-behaved when extrapolating slightly.
    return CubicSpline(strikes, vols, bc_type="natural", extrapolate=True)


def _vol_at_strike_for_maturity(K: float, smile: Mapping[float, float]) -> float:
    return float(_smile_spline(smile)(K))


def _interp_vol_across_maturities(K: float, T: float, vol_surface: VolSurface) -> float:
    """Vol at (K, T): cubic-spline in strike, linear-in-variance across maturities."""
    maturities = sorted(vol_surface.keys())
    if T <= maturities[0]:
        return _vol_at_strike_for_maturity(K, vol_surface[maturities[0]])
    if T >= maturities[-1]:
        return _vol_at_strike_for_maturity(K, vol_surface[maturities[-1]])

    # Find bracketing maturities and interpolate total variance linearly in T.
    for t_lo, t_hi in zip(maturities[:-1], maturities[1:]):
        if t_lo <= T <= t_hi:
            v_lo = _vol_at_strike_for_maturity(K, vol_surface[t_lo])
            v_hi = _vol_at_strike_for_maturity(K, vol_surface[t_hi])
            var_lo = v_lo * v_lo * t_lo
            var_hi = v_hi * v_hi * t_hi
            w = (T - t_lo) / (t_hi - t_lo)
            var_T = var_lo + w * (var_hi - var_lo)
            return sqrt(max(var_T, 1e-12) / T)
    raise RuntimeError("Failed to bracket maturity (should be unreachable).")


def get_vol_by_strike(F: float, K: float, T: float, vol_surface: VolSurface) -> float:
    """Implied vol for a given strike via cubic-spline interpolation.

    Parameters
    ----------
    F : float
        Forward price (used only for context; spline is in strike space).
    K : float
        Strike at which to evaluate the smile.
    T : float
        Time to maturity in years.
    vol_surface : dict
        ``{maturity: {strike: vol}}``.
    """
    if F <= 0 or K <= 0 or T <= 0:
        raise ValueError("F, K, T must be positive.")
    return _interp_vol_across_maturities(K, T, vol_surface)


def _strike_from_call_delta(F: float, delta: float, T: float, sigma: float, r: float) -> float:
    """Invert Black-76 call delta to a strike, given a vol guess.

    Black-76 call delta:  Delta = exp(-rT) * N(d1),
    with d1 = (ln(F/K) + 0.5 sigma^2 T) / (sigma sqrt(T)).
    """
    target = delta * exp(r * T)
    if not 0.0 < target < 1.0:
        raise ValueError(
            f"Delta {delta} not invertible at r={r}, T={T} (implied N(d1)={target})."
        )
    d1 = norm.ppf(target)
    return F * exp(-d1 * sigma * sqrt(T) + 0.5 * sigma * sigma * T)


def get_vol_by_delta(
    F: float,
    delta: float,
    T: float,
    vol_surface: VolSurface,
    r: float = 0.0,
    *,
    max_iter: int = 50,
    tol: float = 1e-6,
) -> float:
    """Implied vol for a given Black-76 call delta.

    The strike implied by a delta depends on the vol itself (sticky-strike
    smile), so we iterate: start from the ATM vol, invert delta -> K, look
    up the smile at K, repeat until the strike converges.

    Parameters
    ----------
    F : float
        Forward price.
    delta : float
        Call delta in (0, 1). Use ``1 - |put_delta|`` for puts.
    T : float
        Time to maturity in years.
    vol_surface : dict
        ``{maturity: {strike: vol}}``.
    r : float
        Continuously-compounded risk-free rate.
    """
    if F <= 0 or T <= 0:
        raise ValueError("F and T must be positive.")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must be in (0, 1) (call-delta convention).")

    sigma = _interp_vol_across_maturities(F, T, vol_surface)  # ATM seed
    K = F
    for _ in range(max_iter):
        K_new = _strike_from_call_delta(F, delta, T, sigma, r)
        sigma_new = _interp_vol_across_maturities(K_new, T, vol_surface)
        if abs(K_new - K) < tol * F and abs(sigma_new - sigma) < tol:
            return sigma_new
        K, sigma = K_new, sigma_new
    return sigma


# ---------------------------------------------------------------------------
# Sample TTF vol surface
# ---------------------------------------------------------------------------

# Forward ~30 EUR/MWh. Vols decrease with maturity (typical term structure)
# and rise toward low strikes (downside skew typical for European gas: scarcity
# risk on the put wing dominates the call wing in normal regimes).
SAMPLE_TTF_FORWARD: float = 30.0

SAMPLE_TTF_VOL_SURFACE: dict[float, dict[float, float]] = {
    1.0 / 12.0: {  # 1M
        20.0: 0.85,
        25.0: 0.65,
        27.5: 0.56,
        30.0: 0.52,
        32.5: 0.51,
        35.0: 0.53,
        40.0: 0.58,
    },
    3.0 / 12.0: {  # 3M
        20.0: 0.78,
        25.0: 0.60,
        27.5: 0.53,
        30.0: 0.50,
        32.5: 0.49,
        35.0: 0.51,
        40.0: 0.55,
    },
    6.0 / 12.0: {  # 6M
        20.0: 0.72,
        25.0: 0.56,
        27.5: 0.50,
        30.0: 0.48,
        32.5: 0.47,
        35.0: 0.49,
        40.0: 0.52,
    },
    12.0 / 12.0: {  # 12M
        20.0: 0.65,
        25.0: 0.52,
        27.5: 0.47,
        30.0: 0.45,
        32.5: 0.44,
        35.0: 0.46,
        40.0: 0.49,
    },
}
