"""Publication-quality SVG figures for credit-xva-lab."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from creditxva.cds import HazardCurve
from creditxva.copula import price_cdo_tranches, vasicek_loss_cdf
from creditxva.xva import XVAResult


def save_all_figures(
    hazard_curve: HazardCurve,
    xva_base: XVAResult,
    xva_wwr: XVAResult,
    xva_csa: XVAResult,
    out_dir: str | Path,
) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Bootstrapped CDS Hazard Rate & Survival Probability Curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    t_grid = np.linspace(0.0, 10.0, 200)
    h_vals = np.array([hazard_curve.hazard_rate(float(t)) * 1e4 for t in t_grid])
    surv = np.asarray(hazard_curve.survival_prob(t_grid), dtype=float) * 100.0
    cum_pd = 100.0 - surv

    ax1.step(t_grid, h_vals, where="post", color="#1f77b4", lw=2.2, label="Piecewise Hazard λ(t)")
    ax1.set_title("Bootstrapped CDS Hazard-Rate Term Structure")
    ax1.set_xlabel("Maturity (Years)")
    ax1.set_ylabel("Hazard Rate (bps / yr)")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5)

    ax2.plot(t_grid, surv, color="#2ca02c", lw=2.2, label="Survival Probability S(t)")
    ax2.plot(t_grid, cum_pd, color="#d62728", lw=2.0, ls="--", label="Cumulative Default Prob 1-S(t)")
    ax2.set_title("Risk-Neutral Survival & Cumulative Default Probabilities")
    ax2.set_xlabel("Maturity (Years)")
    ax2.set_ylabel("Probability (%)")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.5)

    p1 = out / "cds_hazard_survival.svg"
    fig.tight_layout()
    fig.savefig(p1, format="svg")
    plt.close(fig)
    saved.append(p1)

    # 2. Gaussian Copula Portfolio Loss Distribution & CDO Tranche Correlation Sensitivity
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    losses = np.linspace(0.001, 0.25, 250)
    for rho, col in [(0.10, "#1f77b4"), (0.25, "#2ca02c"), (0.50, "#d62728")]:
        cdf = vasicek_loss_cdf(losses, pd=0.095, rho=rho, lgd=0.60)
        pdf = np.gradient(cdf, losses)
        ax1.plot(losses * 100.0, pdf, lw=2.0, color=col, label=f"ρ = {rho:.2f}")
    ax1.set_title("Vasicek LHP Portfolio Loss Density vs Correlation ρ")
    ax1.set_xlabel("Portfolio Loss (% of Notional)")
    ax1.set_ylabel("Density")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5)

    rhos = np.linspace(0.05, 0.65, 13)
    eq_sp, mz_sp, sr_sp = [], [], []
    for r in rhos:
        tr = price_cdo_tranches(hazard_rate=0.020, rho=float(r))
        eq_sp.append(tr[0].fair_spread_bps)
        mz_sp.append(tr[1].fair_spread_bps)
        sr_sp.append(tr[2].fair_spread_bps)

    ax2.plot(rhos, eq_sp, marker="o", lw=2.0, color="#d62728", label="Equity (0–3%)")
    ax2.plot(rhos, mz_sp, marker="s", lw=2.0, color="#ff7f0e", label="Mezzanine (3–7%)")
    ax2.plot(rhos, sr_sp, marker="^", lw=2.0, color="#1f77b4", label="Junior Senior (7–15%)")
    ax2.set_title("CDO Tranche Spread Sensitivity to Asset Correlation ρ")
    ax2.set_xlabel("Asset Correlation ρ")
    ax2.set_ylabel("Fair Running Spread (bps)")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.5)

    p2 = out / "copula_cdo_tranches.svg"
    fig.tight_layout()
    fig.savefig(p2, format="svg")
    plt.close(fig)
    saved.append(p2)

    # 3. 10Y IRS Exposure Profile (EE / PFE 95% / PFE 99%) & XVA Comparison (Base vs WWR vs CSA)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax1.plot(xva_base.times, xva_base.pfe_99 / 1e6, color="#d62728", lw=1.9, ls="--", label="PFE 99% (Uncollateralized)")
    ax1.plot(xva_base.times, xva_base.pfe_95 / 1e6, color="#ff7f0e", lw=2.0, label="PFE 95% (Uncollateralized)")
    ax1.plot(xva_base.times, xva_base.ee / 1e6, color="#1f77b4", lw=2.3, label="EE (Uncollateralized)")
    ax1.plot(xva_csa.times, xva_csa.ee / 1e6, color="#2ca02c", lw=2.2, ls="-.", label="EE (CSA 10d MPOR)")
    ax1.set_title("$100M 10Y IRS Counterparty Exposure Profile")
    ax1.set_xlabel("Time (Years)")
    ax1.set_ylabel("Exposure ($M)")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)

    labels = ["Base\n(Uncoll.)", "Wrong-Way\nRisk (WWR)", "CSA Collateral\n(10d MPOR)"]
    cva_vals = [xva_base.cva / 1e3, xva_wwr.cva / 1e3, xva_csa.cva / 1e3]
    bcva_vals = [xva_base.bcva / 1e3, xva_wwr.bcva / 1e3, xva_csa.bcva / 1e3]
    x = np.arange(len(labels))
    w = 0.34
    ax2.bar(x - w / 2, cva_vals, w, color="#d62728", alpha=0.85, label="Unilateral CVA ($k)")
    ax2.bar(x + w / 2, bcva_vals, w, color="#1f77b4", alpha=0.85, label="Bilateral CVA (CVA-DVA, $k)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_title("CVA Impact of Wrong-Way Risk & CSA Collateralization")
    ax2.set_ylabel("Valuation Adjustment ($k)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8.5)

    p3 = out / "irs_exposure_xva.svg"
    fig.tight_layout()
    fig.savefig(p3, format="svg")
    plt.close(fig)
    saved.append(p3)

    return saved
