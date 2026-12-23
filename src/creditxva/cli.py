"""Command-line interface for credit-xva-lab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from creditxva.cds import bootstrap_cds_curve, cds_risk_metrics, default_ig_cds_quotes
from creditxva.copula import price_cdo_tranches
from creditxva.merton import calibrate_merton_from_equity
from creditxva.plots import save_all_figures
from creditxva.xva import XVAConfig, compute_irs_xva


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="creditxva",
        description="CDS bootstrapping, Merton structural model, Copula CDO tranches & IRS XVA.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_p = sub.add_parser("run", help="Run full credit risk & XVA pipeline")
    run_p.add_argument("--paths", type=int, default=4000)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--figures-dir", type=str, default="docs/figures")
    run_p.add_argument("--out", type=str, default="results")

    args = parser.parse_args(argv)
    if args.cmd != "run":
        return 1

    # 1. CDS hazard-rate bootstrapping & CS01 / JTD
    quotes = default_ig_cds_quotes()
    hc, max_err_bps = bootstrap_cds_curve(quotes, rate=0.04)
    cds_risk = cds_risk_metrics(quotes, maturity=5.0, contract_spread_bps=100.0, notional=10_000_000.0)

    # 2. Merton structural model calibration from equity
    merton = calibrate_merton_from_equity(
        equity_value=45.0, equity_vol=0.38, debt_face=60.0, maturity=1.0, rate=0.04
    )

    # 3. 1-Factor Gaussian Copula CDO tranches (CDX.NA.IG style)
    tranches = price_cdo_tranches(hazard_rate=0.020, rho=0.25, recovery=0.40, maturity=5.0)

    # 4. 10Y $100M Payer IRS XVA: Base vs Wrong-Way Risk vs CSA Collateral (10d MPOR)
    base_cfg = XVAConfig(n_paths=args.paths, seed=args.seed)
    wwr_cfg = XVAConfig(n_paths=args.paths, seed=args.seed, wwr_beta=35.0)
    csa_cfg = XVAConfig(n_paths=args.paths, seed=args.seed, csa_threshold=0.0)

    xva_base = compute_irs_xva(base_cfg)
    xva_wwr = compute_irs_xva(wwr_cfg)
    xva_csa = compute_irs_xva(csa_cfg)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = save_all_figures(hc, xva_base, xva_wwr, xva_csa, args.figures_dir)

    summary = {
        "cds_bootstrap_max_err_bps": max_err_bps,
        "cds_5y_10m": {
            "mtm_pv": cds_risk.mtm_pv,
            "cs01": cds_risk.cs01,
            "jtd": cds_risk.jtd,
            "surv_5y": float(hc.survival_prob(5.0)),
        },
        "merton": {
            "asset_value": merton.asset_value,
            "asset_vol": merton.asset_vol,
            "dd_rn": merton.distance_to_default_rn,
            "pd_rn_pct": merton.pd_risk_neutral * 100.0,
            "credit_spread_bps": merton.credit_spread_bps,
        },
        "cdo_tranches": [
            {
                "name": t.name,
                "expected_loss_pct": t.expected_loss_pct,
                "fair_spread_bps": t.fair_spread_bps,
            }
            for t in tranches
        ],
        "xva_10y_100m_irs": {
            "base": {"epe": xva_base.epe, "peak_pfe95": xva_base.peak_pfe_95, "cva": xva_base.cva, "dva": xva_base.dva, "fva": xva_base.fva},
            "wwr": {"cva": xva_wwr.cva, "bcva": xva_wwr.bcva},
            "csa_10d_mpor": {"epe": xva_csa.epe, "cva": xva_csa.cva, "bcva": xva_csa.bcva},
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== credit-xva-lab Summary ===")
    print(
        f"CDS Curve Bootstrap : max reprice err={max_err_bps:.2e} bps | "
        f"5Y Surv={float(hc.survival_prob(5.0)) * 100:.2f}% | "
        f"$10M 5Y CDS CS01=${cds_risk.cs01:,.0f} | JTD=${cds_risk.jtd:,.0f}"
    )
    print(
        f"Merton Structural   : V0={merton.asset_value:.2f}, sigma_V={merton.asset_vol * 100:.2f}% | "
        f"DD={merton.distance_to_default_rn:.2f} | RN PD={merton.pd_risk_neutral * 100:.2f}% | "
        f"Spread={merton.credit_spread_bps:.1f} bps"
    )
    print("Gaussian Copula CDO Tranches (5Y, h=200bp, rho=0.25):")
    for t in tranches:
        print(f"  - {t.name:<24s}: EL={t.expected_loss_pct:5.2f}% | Fair Spread={t.fair_spread_bps:7.1f} bps")
    print("10Y $100M Payer IRS XVA:")
    print(
        f"  - Uncollateralized Base : EPE=${xva_base.epe / 1e6:.2f}M | Peak PFE95=${xva_base.peak_pfe_95 / 1e6:.2f}M | "
        f"CVA=${xva_base.cva / 1e3:.1f}k | DVA=${xva_base.dva / 1e3:.1f}k | FVA=${xva_base.fva / 1e3:+.1f}k"
    )
    print(
        f"  - Wrong-Way Risk (WWR)  : CVA=${xva_wwr.cva / 1e3:.1f}k (+{(xva_wwr.cva / xva_base.cva - 1.0) * 100:.1f}% vs Base)"
    )
    print(
        f"  - CSA (0-Thresh, 10d)   : EPE=${xva_csa.epe / 1e6:.2f}M | CVA=${xva_csa.cva / 1e3:.1f}k "
        f"({(1.0 - xva_csa.cva / xva_base.cva) * 100:.1f}% CVA reduction)"
    )
    print(f"Saved {len(figs)} SVG figures to {args.figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
