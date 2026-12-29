"""Counterparty Credit Risk & XVA Engine: IRS EE, EPE, PFE, CVA, DVA, FVA, Wrong-Way Risk & CSA."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class XVAConfig:
    """Configuration for 10Y Interest Rate Swap XVA Monte Carlo simulation."""

    notional: float = 100_000_000.0
    maturity: float = 10.0
    fixed_rate: float = 0.042
    r0: float = 0.042
    a: float = 0.05  # Hull-White mean reversion
    sigma: float = 0.011  # Hull-White short-rate vol (110bp)
    cpty_hazard: float = 0.020  # counterparty hazard rate (200bp, ~120bp CDS)
    own_hazard: float = 0.008  # own bank hazard rate (80bp, ~48bp CDS)
    recovery: float = 0.40
    funding_spread: float = 0.006  # 60bp unsecured funding spread for FVA
    wwr_beta: float = 0.0  # Wrong-Way Risk intensity sensitivity to rate shock
    csa_threshold: float | None = None  # None = uncollateralized; e.g. 0.0 = zero-threshold CSA
    mpor_years: float = 10.0 / 252.0  # 10-day Margin Period of Risk under CSA
    n_steps: int = 80
    n_paths: int = 4000
    seed: int = 42


@dataclass(frozen=True)
class XVAResult:
    """Simulated exposure profiles and XVA valuation adjustments ($)."""

    times: np.ndarray
    ee: np.ndarray  # Expected Positive Exposure E[V+]
    ene: np.ndarray  # Expected Negative Exposure E[V-]
    pfe_95: np.ndarray  # 95% Potential Future Exposure
    pfe_99: np.ndarray  # 99% Potential Future Exposure
    epe: float  # Time-averaged Expected Positive Exposure ($)
    peak_pfe_95: float
    cva: float  # Unilateral Credit Valuation Adjustment ($)
    dva: float  # Debit Valuation Adjustment ($)
    bcva: float  # Bilateral CVA = CVA - DVA ($)
    fva: float  # Funding Valuation Adjustment ($)
    total_xva: float  # CVA - DVA + FVA ($)


def _hw_zcb(t: float, T: float, r_t: np.ndarray, r0: float, a: float, sigma: float) -> np.ndarray:
    """Analytical Hull-White 1F discount factor P(t, T; r_t) on flat initial curve r0."""
    if T <= t + 1e-12:
        return np.ones_like(r_t)
    b = (1.0 - np.exp(-a * (T - t))) / a
    pm_t = np.exp(-r0 * t)
    pm_T = np.exp(-r0 * T)
    var_term = (sigma**2 / (4.0 * a)) * (1.0 - np.exp(-2.0 * a * t)) * (b**2)
    a_fac = (pm_T / pm_t) * np.exp(b * r0 - var_term)
    return a_fac * np.exp(-b * r_t)


def compute_irs_xva(cfg: XVAConfig) -> XVAResult:
    """Simulate Hull-White 1F paths and compute IRS exposure profiles & CVA/DVA/FVA."""
    rng = np.random.default_rng(cfg.seed)
    times = np.linspace(0.0, cfg.maturity, cfg.n_steps + 1)
    dt = cfg.maturity / cfg.n_steps

    # Antithetic exact OU transition for x_t, r_t = x_t + alpha(t)
    half = cfg.n_paths // 2
    z_half = rng.standard_normal((half, cfg.n_steps))
    z = np.vstack([z_half, -z_half])
    if z.shape[0] < cfg.n_paths:
        z = np.vstack([z, rng.standard_normal((1, cfg.n_steps))])

    exp_adt = np.exp(-cfg.a * dt)
    std_x = cfg.sigma * np.sqrt((1.0 - np.exp(-2.0 * cfg.a * dt)) / (2.0 * cfg.a))
    x = np.zeros((cfg.n_paths, cfg.n_steps + 1), dtype=float)
    for k in range(cfg.n_steps):
        x[:, k + 1] = x[:, k] * exp_adt + std_x * z[:, k]

    alpha = cfg.r0 + (cfg.sigma**2 / (2.0 * cfg.a**2)) * (1.0 - np.exp(-cfg.a * times)) ** 2
    r_paths = x + alpha[None, :]

    # Compute Payer IRS MtM at every grid date t_k along every path
    # Semi-annual payment schedule
    pay_dates = np.arange(0.5, cfg.maturity + 1e-9, 0.5)
    mtm = np.zeros((cfg.n_paths, cfg.n_steps + 1), dtype=float)
    for k, t in enumerate(times):
        rem_dates = pay_dates[pay_dates > t + 1e-9]
        if len(rem_dates) == 0:
            continue
        r_t = r_paths[:, k]
        p_end = _hw_zcb(float(t), float(rem_dates[-1]), r_t, cfg.r0, cfg.a, cfg.sigma)
        ann = np.zeros(cfg.n_paths, dtype=float)
        for td in rem_dates:
            ann += 0.5 * _hw_zcb(float(t), float(td), r_t, cfg.r0, cfg.a, cfg.sigma)
        # Payer swap: float leg (1 - P(t, T)) - fixed leg (K * Annuity)
        mtm[:, k] = cfg.notional * ((1.0 - p_end) - cfg.fixed_rate * ann)

    # Apply CSA collateralization with Margin Period of Risk (MPOR) if enabled
    if cfg.csa_threshold is not None:
        mpor_steps = max(1, int(round(cfg.mpor_years / dt)))
        eff_mtm = np.zeros_like(mtm)
        for k in range(cfg.n_steps + 1):
            lag = max(0, k - mpor_steps)
            # Collateral posted at t - MPOR is max(V(t - MPOR) - threshold, 0) - max(-V(t - MPOR) - threshold, 0)
            v_lag = mtm[:, lag]
            coll = np.where(
                v_lag > cfg.csa_threshold,
                v_lag - cfg.csa_threshold,
                np.where(v_lag < -cfg.csa_threshold, v_lag + cfg.csa_threshold, 0.0),
            )
            eff_mtm[:, k] = mtm[:, k] - coll
    else:
        eff_mtm = mtm

    pos_exp = np.maximum(eff_mtm, 0.0)
    neg_exp = np.minimum(eff_mtm, 0.0)

    ee = np.mean(pos_exp, axis=0)
    ene = np.mean(neg_exp, axis=0)
    pfe_95 = np.percentile(pos_exp, 95, axis=0)
    pfe_99 = np.percentile(pos_exp, 99, axis=0)

    # Stochastic hazard rate for Wrong-Way Risk (WWR):
    # For a payer swap, positive exposure rises when rates rise; wwr_beta > 0 links higher rates to higher default intensity
    lgd = 1.0 - cfg.recovery
    dfs = np.exp(-cfg.r0 * times)

    if abs(cfg.wwr_beta) > 1e-12:
        # Pathwise stochastic survival intensity lambda_t = h0 * exp(wwr_beta * (r_t - r0))
        lam_c = cfg.cpty_hazard * np.exp(np.clip(cfg.wwr_beta * (r_paths - cfg.r0), -4.0, 4.0))
        cum_lam_c = np.zeros_like(lam_c)
        cum_lam_c[:, 1:] = np.cumsum(0.5 * (lam_c[:, :-1] + lam_c[:, 1:]) * dt, axis=1)
        surv_c = np.exp(-cum_lam_c)
        d_pd_c = surv_c[:, :-1] - surv_c[:, 1:]
        mid_pos = 0.5 * (pos_exp[:, :-1] + pos_exp[:, 1:])
        mid_df = 0.5 * (dfs[:-1] + dfs[1:])
        cva = float(lgd * np.mean(np.sum(mid_pos * d_pd_c * mid_df[None, :], axis=1)))
    else:
        surv_c = np.exp(-cfg.cpty_hazard * times)
        d_pd_c = surv_c[:-1] - surv_c[1:]
        mid_ee = 0.5 * (ee[:-1] + ee[1:])
        mid_df = 0.5 * (dfs[:-1] + dfs[1:])
        cva = float(lgd * np.sum(mid_ee * d_pd_c * mid_df))

    # DVA (own default on negative exposure)
    surv_own = np.exp(-cfg.own_hazard * times)
    d_pd_own = surv_own[:-1] - surv_own[1:]
    mid_ene = 0.5 * (ene[:-1] + ene[1:])
    mid_df = 0.5 * (dfs[:-1] + dfs[1:])
    dva = float(lgd * np.sum((-mid_ene) * d_pd_own * mid_df))

    # FVA = funding cost on uncollateralized net expected exposure E[V_t]
    surv_joint = np.exp(-(cfg.cpty_hazard + cfg.own_hazard) * times)
    mid_surv_j = 0.5 * (surv_joint[:-1] + surv_joint[1:])
    mid_net_exp = 0.5 * ((ee + ene)[:-1] + (ee + ene)[1:])
    fva = float(cfg.funding_spread * np.sum(mid_net_exp * mid_surv_j * mid_df * dt))

    return XVAResult(
        times=times,
        ee=ee,
        ene=ene,
        pfe_95=pfe_95,
        pfe_99=pfe_99,
        epe=float(np.trapezoid(ee, times) / cfg.maturity),
        peak_pfe_95=float(np.max(pfe_95)),
        cva=cva,
        dva=dva,
        bcva=cva - dva,
        fva=fva,
        total_xva=cva - dva + fva,
    )


@dataclass(frozen=True)
class CVASensitivities:
    """Common-Random-Numbers CVA hedging Greeks ($ per +1 bp bump)."""

    cs01_cva: float  # d(CVA) / d(counterparty CDS spread +1bp)
    dv01_cva: float  # d(CVA) / d(parallel interest rate +1bp)
    vega_cva: float  # d(CVA) / d(Hull-White short-rate vol +1bp)


def compute_cva_sensitivities(cfg: XVAConfig, bump_bps: float = 1.0) -> CVASensitivities:
    """Computes CRN central finite-difference CVA hedging Greeks (CS01, DV01, IR Vega)."""
    bp = bump_bps * 1e-4
    lgd = 1.0 - cfg.recovery
    dh = bp / max(lgd, 1e-6)  # +1bp CDS spread ~ +1bp / LGD hazard rate

    cva_cs_up = compute_irs_xva(replace(cfg, cpty_hazard=cfg.cpty_hazard + dh)).cva
    cva_cs_dn = compute_irs_xva(replace(cfg, cpty_hazard=max(cfg.cpty_hazard - dh, 1e-6))).cva
    cs01_cva = (cva_cs_up - cva_cs_dn) / (2.0 * bump_bps)

    cva_r_up = compute_irs_xva(replace(cfg, r0=cfg.r0 + bp)).cva
    cva_r_dn = compute_irs_xva(replace(cfg, r0=cfg.r0 - bp)).cva
    dv01_cva = (cva_r_up - cva_r_dn) / (2.0 * bump_bps)

    cva_v_up = compute_irs_xva(replace(cfg, sigma=cfg.sigma + bp)).cva
    cva_v_dn = compute_irs_xva(replace(cfg, sigma=max(cfg.sigma - bp, 1e-5))).cva
    vega_cva = (cva_v_up - cva_v_dn) / (2.0 * bump_bps)

    return CVASensitivities(cs01_cva=cs01_cva, dv01_cva=dv01_cva, vega_cva=vega_cva)
