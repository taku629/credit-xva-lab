# credit-xva-lab

**Credit risk & Counterparty Valuation Adjustment (XVA) engine: ISDA-style CDS hazard-rate bootstrapping, Merton structural model, 1-Factor Gaussian Copula CDO tranches, and 10Y IRS EE / PFE / CVA / DVA / FVA with Wrong-Way Risk & CSA collateralization.**

## Modules

| Module | What it implements |
|---|---|
| `creditxva.cds` | Piecewise-constant hazard-rate curve $\lambda(t)$ bootstrapping from par CDS spreads (with accrual-on-default), exact survival probabilities $S(t)$, **CS01**, Risky PV01, and **Jump-to-Default (JTD)**. |
| `creditxva.merton` | **Merton (1974) Structural Credit Model**: 2×2 nonlinear inversion of unobserved firm asset value $(V_0, \sigma_V)$ from equity $(E_0, \sigma_E)$ & debt $D$, Distance-to-Default (DD), physical/risk-neutral PD, and implied credit spread. |
| `creditxva.copula` | **1-Factor Gaussian Copula (Vasicek LHP)** portfolio loss CDF & exact Gauss-Hermite quadrature pricing for Equity / Mezzanine / Senior / Super-Senior synthetic CDO tranches and correlation sensitivity. |
| `creditxva.xva` | **Counterparty Credit Risk & XVA Engine**: Hull-White 1F Monte Carlo exposure simulation (`EE`, `ENE`, `EPE`, `PFE 95%/99%`), **CVA**, **DVA**, **FVA**, stochastic-intensity **Wrong-Way Risk (WWR)**, and **CSA collateralization with 10-day Margin Period of Risk (MPOR)**. |

## Verified Results (`seed=42`, 4,000 Hull-White paths)

Reproduce all tables and figures:

```bash
creditxva run --paths 4000 --seed 42 --figures-dir docs/figures --out results
```

### 1. CDS Hazard-Rate Bootstrapping & Credit Risk

- **Max repricing error** (1Y–10Y BBB+ IG CDS curve): **`4.96e-12 bps`**
- **5Y Survival Probability**: `90.26%` | **$10M 5Y CDS CS01**: `$4,297` | **Jump-to-Default (JTD)**: `$5,913,353`

![CDS Hazard and Survival](docs/figures/cds_hazard_survival.svg)

### 2. Gaussian Copula CDO Tranches (5Y, $\lambda=200\text{ bp}, \rho=0.25$)

| Tranche | Attachment–Detachment | 5Y Expected Loss (%) | Fair Running Spread (bps) |
|---|---|---:|---:|
| Equity | 0–3% | 78.98% | 3,300.4 |
| Mezzanine | 3–7% | 42.33% | 1,030.7 |
| Junior Senior | 7–15% | 15.48% | 318.9 |
| Super Senior | 15–100% | 0.48% | 9.2 |

![Copula CDO Tranches](docs/figures/copula_cdo_tranches.svg)

### 3. 10Y $100M Payer IRS Exposure & XVA (Base vs WWR vs CSA)

| Regime | EPE ($M) | Peak PFE 95% ($M) | Unilateral CVA ($k) | Impact vs Base |
|---|---:|---:|---:|---|
| Uncollateralized Base | 2.53 | 15.35 | 233.8 | Baseline (DVA `$108.8k`, FVA `-$12.1k`) |
| **Wrong-Way Risk (WWR)** | 2.53 | 15.35 | **557.9** | **`+138.7%` CVA surge** |
| **CSA Collateral (0-Thresh, 10d MPOR)** | **0.71** | — | **66.9** | **`-71.4%` CVA reduction** |

![IRS Exposure and XVA](docs/figures/irs_exposure_xva.svg)

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check src tests && pytest -v
creditxva run --paths 4000 --seed 42 --figures-dir docs/figures --out results
```
