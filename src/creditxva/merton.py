"""Merton (1974) structural credit model: asset value/vol inversion, Distance-to-Default & credit spread."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import root
from scipy.stats import norm


@dataclass(frozen=True)
class MertonResult:
    """Calibrated Merton structural model outputs."""

    asset_value: float  # V_0
    asset_vol: float  # sigma_V
    distance_to_default_rn: float  # risk-neutral DD = d2
    distance_to_default_phys: float  # physical DD using drift mu
    pd_risk_neutral: float  # N(-d2)
    pd_physical: float  # N(-DD_phys)
    credit_spread_bps: float  # implied credit spread over risk-free rate
    debt_pv: float


def calibrate_merton_from_equity(
    equity_value: float,
    equity_vol: float,
    debt_face: float,
    maturity: float = 1.0,
    rate: float = 0.04,
    asset_drift: float = 0.07,
) -> MertonResult:
    """Invert unobserved firm asset value V_0 and asset vol sigma_V from equity (E_0, sigma_E).

    Solves the 2x2 nonlinear Merton system:
        E_0 = V_0 * N(d1) - D * exp(-r T) * N(d2)
        sigma_E * E_0 = N(d1) * sigma_V * V_0
    """
    disc_d = debt_face * np.exp(-rate * maturity)
    sqrt_t = np.sqrt(maturity)

    def equations(x: np.ndarray) -> np.ndarray:
        v0 = float(np.exp(x[0]))
        sig_v = float(np.exp(x[1]))
        d1 = (np.log(v0 / debt_face) + (rate + 0.5 * sig_v * sig_v) * maturity) / (sig_v * sqrt_t)
        d2 = d1 - sig_v * sqrt_t
        e_model = v0 * float(norm.cdf(d1)) - disc_d * float(norm.cdf(d2))
        sige_e_model = float(norm.cdf(d1)) * sig_v * v0
        return np.array([e_model - equity_value, sige_e_model - equity_vol * equity_value], dtype=float)

    v_init = equity_value + disc_d
    sig_init = equity_vol * equity_value / v_init
    sol = root(equations, x0=np.log([v_init, max(sig_init, 0.05)]), method="hybr")
    if not sol.success:
        raise RuntimeError(f"Merton calibration failed: {sol.message}")

    v0 = float(np.exp(sol.x[0]))
    sig_v = float(np.exp(sol.x[1]))
    d1 = (np.log(v0 / debt_face) + (rate + 0.5 * sig_v * sig_v) * maturity) / (sig_v * sqrt_t)
    d2 = d1 - sig_v * sqrt_t
    dd_phys = (np.log(v0 / debt_face) + (asset_drift - 0.5 * sig_v * sig_v) * maturity) / (sig_v * sqrt_t)

    debt_pv = v0 - equity_value
    ytm_debt = -np.log(debt_pv / debt_face) / maturity
    spread_bps = max((ytm_debt - rate) * 1e4, 0.0)

    return MertonResult(
        asset_value=v0,
        asset_vol=sig_v,
        distance_to_default_rn=float(d2),
        distance_to_default_phys=float(dd_phys),
        pd_risk_neutral=float(norm.cdf(-d2)),
        pd_physical=float(norm.cdf(-dd_phys)),
        credit_spread_bps=float(spread_bps),
        debt_pv=float(debt_pv),
    )
