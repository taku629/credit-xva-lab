"""Tests for CDS bootstrapping, Merton structural model, Copula CDO tranches, and IRS XVA."""

from __future__ import annotations

import numpy as np

from creditxva.cds import bootstrap_cds_curve, cds_risk_metrics, default_ig_cds_quotes
from creditxva.copula import price_cdo_tranches, vasicek_loss_cdf
from creditxva.merton import calibrate_merton_from_equity
from creditxva.xva import XVAConfig, compute_cva_sensitivities, compute_irs_xva


def test_cds_bootstrap_exact_repricing_and_risk_metrics() -> None:
    quotes = default_ig_cds_quotes()
    hc, max_err_bps = bootstrap_cds_curve(quotes, rate=0.04)
    assert max_err_bps < 1e-8
    assert 0.85 < float(hc.survival_prob(5.0)) < 0.95

    metrics = cds_risk_metrics(quotes, maturity=5.0, contract_spread_bps=100.0, notional=10_000_000.0)
    # Par spread (120bp) > contract spread (100bp) => protection buyer MtM > 0, CS01 > 0
    assert metrics.mtm_pv > 0.0
    assert metrics.cs01 > 3_500.0
    assert metrics.jtd > 5_000_000.0


def test_merton_structural_inversion_and_leverage_monotonicity() -> None:
    low_lev = calibrate_merton_from_equity(equity_value=70.0, equity_vol=0.30, debt_face=40.0)
    high_lev = calibrate_merton_from_equity(equity_value=35.0, equity_vol=0.45, debt_face=75.0)

    assert low_lev.asset_value > 100.0
    assert low_lev.distance_to_default_rn > high_lev.distance_to_default_rn
    assert high_lev.pd_risk_neutral > low_lev.pd_risk_neutral
    assert high_lev.credit_spread_bps > low_lev.credit_spread_bps


def test_copula_cdo_tranche_ordering_and_correlation_sensitivity() -> None:
    cdf = vasicek_loss_cdf(np.array([0.01, 0.05, 0.15]), pd=0.08, rho=0.25)
    assert np.all(np.diff(cdf) > 0.0)

    tr_low = price_cdo_tranches(hazard_rate=0.020, rho=0.15)
    tr_high = price_cdo_tranches(hazard_rate=0.020, rho=0.45)

    # Spreads strictly decrease from Equity -> Mezzanine -> Senior -> Super Senior
    spreads = [t.fair_spread_bps for t in tr_low]
    assert spreads == sorted(spreads, reverse=True)

    # Higher asset correlation reduces Equity tranche spread and increases Senior tranche spread
    assert tr_high[0].fair_spread_bps < tr_low[0].fair_spread_bps
    assert tr_high[2].fair_spread_bps > tr_low[2].fair_spread_bps


def test_irs_xva_wwr_increases_cva_and_csa_reduces_cva() -> None:
    base = compute_irs_xva(XVAConfig(n_paths=2000, seed=42))
    wwr = compute_irs_xva(XVAConfig(n_paths=2000, seed=42, wwr_beta=35.0))
    csa = compute_irs_xva(XVAConfig(n_paths=2000, seed=42, csa_threshold=0.0))

    assert base.cva > 0.0
    assert base.dva > 0.0
    assert base.peak_pfe_95 > base.epe
    # Positive Wrong-Way Risk must increase CVA materially
    assert wwr.cva > 1.20 * base.cva
    # Zero-threshold CSA with 10-day MPOR must slash CVA by > 70%
    assert csa.cva < 0.30 * base.cva


def test_cva_hedging_sensitivities_crn() -> None:
    sens = compute_cva_sensitivities(XVAConfig(n_paths=2000, seed=42))
    # Higher counterparty credit spread, higher rates (payer IRS), and higher rate vol all raise CVA
    assert sens.cs01_cva > 1_000.0
    assert sens.dv01_cva > 1_000.0
    assert sens.vega_cva > 500.0
