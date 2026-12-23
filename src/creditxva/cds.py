"""ISDA-style CDS hazard-rate curve bootstrapping, survival probabilities, CS01 & Jump-to-Default."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class CDSQuote:
    """Par Credit Default Swap spread quote."""

    maturity: float  # years
    spread_bps: float  # running par spread in bps (e.g. 120.0 = 1.20%)
    recovery: float = 0.40


@dataclass(frozen=True)
class CDSRiskMetrics:
    """CDS valuation and credit risk sensitivities (CS01, Jump-to-Default, risky PV01)."""

    mtm_pv: float  # protection buyer MtM ($)
    par_spread_bps: float
    risky_pv01: float  # risky annuity per $1 notional
    cs01: float  # $ change for +1bp parallel spread widening
    jtd: float  # Jump-to-Default instantaneous P&L for protection buyer


class HazardCurve:
    """Piecewise-constant hazard rate curve lambda(t) with exact survival probabilities."""

    def __init__(
        self,
        pillars: np.ndarray,
        hazards: np.ndarray,
        recovery: float = 0.40,
        rate: float = 0.04,
    ) -> None:
        self.pillars = np.asarray(pillars, dtype=float)
        self.hazards = np.asarray(hazards, dtype=float)
        self.recovery = float(recovery)
        self.rate = float(rate)

    def hazard_rate(self, t: float) -> float:
        idx = int(np.searchsorted(self.pillars, t, side="left"))
        idx = min(idx, len(self.hazards) - 1)
        return float(self.hazards[idx])

    def cumulative_hazard(self, t: float) -> float:
        if t <= 0.0:
            return 0.0
        total = 0.0
        prev = 0.0
        for p, h in zip(self.pillars, self.hazards, strict=True):
            if t <= p:
                total += h * (t - prev)
                return float(total)
            total += h * (p - prev)
            prev = p
        total += self.hazards[-1] * (t - prev)
        return float(total)

    def survival_prob(self, t: float | np.ndarray) -> float | np.ndarray:
        t_arr = np.asarray(t, dtype=float)
        if t_arr.ndim == 0:
            return float(np.exp(-self.cumulative_hazard(float(t_arr))))
        return np.array([np.exp(-self.cumulative_hazard(float(x))) for x in t_arr], dtype=float)

    def default_prob(self, t: float | np.ndarray) -> float | np.ndarray:
        return 1.0 - self.survival_prob(t)

    def df(self, t: float) -> float:
        return float(np.exp(-self.rate * t))

    def cds_legs(
        self,
        maturity: float,
        freq: int = 4,
        n_sub: int = 4,
    ) -> tuple[float, float]:
        """Compute (protection_leg_pv, risky_annuity) per $1 notional with accrual-on-default."""
        n_pay = int(round(maturity * freq))
        dt = 1.0 / freq
        prot = 0.0
        ann = 0.0
        lgd = 1.0 - self.recovery

        for i in range(n_pay):
            t0 = i * dt
            t1 = (i + 1) * dt
            # Regular coupon on survival at t1
            ann += dt * self.df(t1) * float(self.survival_prob(t1))

            # Sub-step integration for protection leg and accrued-on-default premium
            sub_dt = dt / n_sub
            for m in range(n_sub):
                s0 = t0 + m * sub_dt
                s1 = s0 + sub_dt
                sm = 0.5 * (s0 + s1)
                dp = float(self.survival_prob(s0)) - float(self.survival_prob(s1))
                df_m = self.df(sm)
                prot += lgd * df_m * dp
                ann += 0.5 * (sm - t0) * df_m * dp

        return float(prot), float(ann)

    def par_spread_bps(self, maturity: float, freq: int = 4) -> float:
        prot, ann = self.cds_legs(maturity, freq=freq)
        return float((prot / ann) * 1e4)


def default_ig_cds_quotes() -> list[CDSQuote]:
    """Realistic BBB+ Investment Grade corporate CDS term structure (bps)."""
    return [
        CDSQuote(1.0, 55.0, recovery=0.40),
        CDSQuote(3.0, 88.0, recovery=0.40),
        CDSQuote(5.0, 120.0, recovery=0.40),
        CDSQuote(7.0, 142.0, recovery=0.40),
        CDSQuote(10.0, 160.0, recovery=0.40),
    ]


def bootstrap_cds_curve(
    quotes: list[CDSQuote],
    rate: float = 0.04,
    freq: int = 4,
) -> tuple[HazardCurve, float]:
    """Bootstrap piecewise-constant hazard rates repricing all CDS par spreads exactly."""
    ordered = sorted(quotes, key=lambda q: q.maturity)
    recovery = ordered[0].recovery
    pillars: list[float] = []
    hazards: list[float] = []

    for q in ordered:
        t = q.maturity
        target = q.spread_bps

        def obj(h_val: float, t_val: float = t, tgt: float = target) -> float:
            hc = HazardCurve(
                pillars=np.array(pillars + [t_val], dtype=float),
                hazards=np.array(hazards + [h_val], dtype=float),
                recovery=recovery,
                rate=rate,
            )
            return hc.par_spread_bps(t_val, freq=freq) - tgt

        h_sol = float(brentq(obj, 1e-6, 2.0, xtol=1e-13))
        pillars.append(t)
        hazards.append(h_sol)

    curve = HazardCurve(np.array(pillars), np.array(hazards), recovery=recovery, rate=rate)
    max_err_bps = max(abs(curve.par_spread_bps(q.maturity, freq=freq) - q.spread_bps) for q in ordered)
    return curve, float(max_err_bps)


def cds_risk_metrics(
    quotes: list[CDSQuote],
    maturity: float = 5.0,
    contract_spread_bps: float = 100.0,
    notional: float = 10_000_000.0,
    rate: float = 0.04,
) -> CDSRiskMetrics:
    """Compute protection buyer MtM, CS01, Risky PV01, and Jump-to-Default (JTD)."""
    curve, _ = bootstrap_cds_curve(quotes, rate=rate)
    prot, ann = curve.cds_legs(maturity)
    par_bps = (prot / ann) * 1e4
    mtm = notional * (prot - (contract_spread_bps * 1e-4) * ann)

    # Parallel +1bp / -1bp spread bump for CS01
    q_up = [CDSQuote(q.maturity, q.spread_bps + 1.0, q.recovery) for q in quotes]
    q_dn = [CDSQuote(q.maturity, max(q.spread_bps - 1.0, 0.5), q.recovery) for q in quotes]
    c_up, _ = bootstrap_cds_curve(q_up, rate=rate)
    c_dn, _ = bootstrap_cds_curve(q_dn, rate=rate)
    p_up, a_up = c_up.cds_legs(maturity)
    p_dn, a_dn = c_dn.cds_legs(maturity)
    mtm_up = notional * (p_up - (contract_spread_bps * 1e-4) * a_up)
    mtm_dn = notional * (p_dn - (contract_spread_bps * 1e-4) * a_dn)
    cs01 = 0.5 * (mtm_up - mtm_dn)

    # Instantaneous Jump-to-Default P&L for protection buyer = LGD * Notional - MtM
    jtd = notional * (1.0 - curve.recovery) - mtm
    return CDSRiskMetrics(
        mtm_pv=float(mtm),
        par_spread_bps=float(par_bps),
        risky_pv01=float(ann),
        cs01=float(cs01),
        jtd=float(jtd),
    )
