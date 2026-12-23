"""One-Factor Gaussian Copula (Vasicek LHP) portfolio loss distribution & CDO Tranche pricing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class CDOTrancheResult:
    """Expected loss and fair running spread for a synthetic CDO tranche [attachment, detachment]."""

    name: str
    attachment: float
    detachment: float
    expected_loss_pct: float  # % of tranche notional
    fair_spread_bps: float  # approximate running spread (bps)


def vasicek_loss_cdf(
    loss_levels: np.ndarray,
    pd: float,
    rho: float,
    lgd: float = 0.60,
) -> np.ndarray:
    """Closed-form Vasicek (2002) Large Homogeneous Portfolio (LHP) loss CDF P(L <= x)."""
    x = np.asarray(loss_levels, dtype=float)
    z_pd = float(norm.ppf(np.clip(pd, 1e-10, 1.0 - 1e-10)))
    frac = np.clip(x / lgd, 1e-10, 1.0 - 1e-10)
    arg = (np.sqrt(1.0 - rho) * norm.ppf(frac) - z_pd) / np.sqrt(max(rho, 1e-8))
    cdf = norm.cdf(arg)
    cdf = np.where(x <= 0.0, 0.0, cdf)
    cdf = np.where(x >= lgd, 1.0, cdf)
    return np.asarray(cdf, dtype=float)


def _tranche_expected_loss(
    attachment: float,
    detachment: float,
    pd: float,
    rho: float,
    lgd: float = 0.60,
    n_quad: int = 80,
) -> float:
    """Exact Gauss-Hermite quadrature for LHP CDO tranche expected loss fraction."""
    nodes, weights = np.polynomial.hermite.hermgauss(n_quad)
    # Transform standard normal factor M = sqrt(2) * nodes, weights / sqrt(pi)
    m_vals = np.sqrt(2.0) * nodes
    w_norm = weights / np.sqrt(np.pi)

    z_pd = float(norm.ppf(np.clip(pd, 1e-10, 1.0 - 1e-10)))
    cond_pd = norm.cdf((z_pd - np.sqrt(rho) * m_vals) / np.sqrt(max(1.0 - rho, 1e-8)))
    port_loss = lgd * cond_pd
    tranche_loss = np.clip(port_loss - attachment, 0.0, detachment - attachment) / (detachment - attachment)
    return float(np.dot(w_norm, tranche_loss))


def price_cdo_tranches(
    hazard_rate: float = 0.020,
    rho: float = 0.25,
    recovery: float = 0.40,
    maturity: float = 5.0,
    rate: float = 0.04,
    freq: int = 4,
) -> list[CDOTrancheResult]:
    """Price standard CDX.NA.IG synthetic CDO tranches under 1-Factor Gaussian Copula."""
    tranches = [
        ("Equity (0-3%)", 0.00, 0.03),
        ("Mezzanine (3-7%)", 0.03, 0.07),
        ("Junior Senior (7-15%)", 0.07, 0.15),
        ("Super Senior (15-100%)", 0.15, 1.00),
    ]
    lgd = 1.0 - recovery
    n_steps = int(round(maturity * freq))
    dt = 1.0 / freq
    times = np.arange(1, n_steps + 1, dtype=float) * dt
    dfs = np.exp(-rate * times)

    results: list[CDOTrancheResult] = []
    for name, att, det in tranches:
        # Compute cumulative expected tranche loss EL(t_i) at each payment date
        el = np.array(
            [
                _tranche_expected_loss(att, det, 1.0 - float(np.exp(-hazard_rate * t)), rho, lgd)
                for t in times
            ],
            dtype=float,
        )
        el_prev = np.concatenate([[0.0], el[:-1]])
        d_el = np.maximum(el - el_prev, 0.0)
        # Protection leg PV and risky tranche annuity (outstanding notional = 1 - EL(t))
        prot_pv = float(np.dot(dfs, d_el))
        annuity = float(np.sum(dfs * dt * (1.0 - 0.5 * (el + el_prev))))
        fair_bps = (prot_pv / max(annuity, 1e-10)) * 1e4
        results.append(
            CDOTrancheResult(
                name=name,
                attachment=att,
                detachment=det,
                expected_loss_pct=float(el[-1] * 100.0),
                fair_spread_bps=float(fair_bps),
            )
        )
    return results
