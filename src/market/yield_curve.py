"""Deterministic yield curve construction, discount factors, and forward rate projection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Sequence

from src.engine.daycount import year_fraction
from src.engine.types import DayCountConvention


@dataclass(frozen=True, slots=True)
class CurvePoint:
    tenor_years: Decimal
    zero_rate: Decimal  # Continuous zero rate as decimal (e.g., 0.0715 = 7.15%)


class YieldCurve:
    """Piecewise-linear continuous zero-rate curve with flat extrapolation and exact Decimal support."""

    def __init__(
        self,
        reference_date: date,
        points: Sequence[CurvePoint],
        day_count: DayCountConvention = DayCountConvention.ACT_365F,
        name: str = "CUSTOM",
    ) -> None:
        if not points:
            raise ValueError("YieldCurve requires at least one CurvePoint")
        sorted_pts = sorted(points, key=lambda p: p.tenor_years)
        for idx, pt in enumerate(sorted_pts):
            if pt.tenor_years <= Decimal("0"):
                raise ValueError(f"Curve tenor must be positive, got {pt.tenor_years}")
            if idx > 0 and pt.tenor_years == sorted_pts[idx - 1].tenor_years:
                raise ValueError(f"Duplicate curve tenor: {pt.tenor_years}")

        self.reference_date = reference_date
        self.points = tuple(sorted_pts)
        self.day_count = day_count
        self.name = name

    @classmethod
    def nelson_siegel(
        cls,
        reference_date: date,
        beta0: float,
        beta1: float,
        beta2: float,
        tau: float,
        tenors: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 30.0),
        name: str = "IN_GSEC_NS",
    ) -> "YieldCurve":
        """Construct a smooth parametric Nelson-Siegel yield curve."""
        if tau <= 0:
            raise ValueError("Nelson-Siegel tau must be positive")
        pts: list[CurvePoint] = []
        for t in tenors:
            x = t / tau
            factor1 = (1.0 - math.exp(-x)) / x
            factor2 = factor1 - math.exp(-x)
            r = beta0 + beta1 * factor1 + beta2 * factor2
            pts.append(CurvePoint(Decimal(str(t)), Decimal(f"{r:.10f}")))
        return cls(reference_date=reference_date, points=pts, name=name)

    def zero_rate(self, t: Decimal) -> Decimal:
        """Interpolate continuous zero rate at year fraction t >= 0."""
        if t <= Decimal("0"):
            return self.points[0].zero_rate
        if t <= self.points[0].tenor_years:
            return self.points[0].zero_rate
        if t >= self.points[-1].tenor_years:
            return self.points[-1].zero_rate

        for i in range(len(self.points) - 1):
            p0 = self.points[i]
            p1 = self.points[i + 1]
            if p0.tenor_years <= t <= p1.tenor_years:
                w = (t - p0.tenor_years) / (p1.tenor_years - p0.tenor_years)
                return p0.zero_rate + w * (p1.zero_rate - p0.zero_rate)

        return self.points[-1].zero_rate

    def discount_factor(self, target_date: date, spread_bps: Decimal = Decimal("0")) -> Decimal:
        if target_date <= self.reference_date:
            return Decimal("1")
        t = year_fraction(self.reference_date, target_date, self.day_count)
        return self.discount_factor_at_time(t, spread_bps=spread_bps)

    def discount_factor_at_time(self, t: Decimal, spread_bps: Decimal = Decimal("0")) -> Decimal:
        if t <= Decimal("0"):
            return Decimal("1")
        r = self.zero_rate(t) + (spread_bps / Decimal("10000"))
        exponent = -(r * t)
        return exponent.exp()

    def forward_rate(self, start: date, end: date, fixed_fallback: Decimal | None = None) -> Decimal:
        """Compute simple annualized forward rate between two dates (or fixed_fallback for past resets)."""
        if start < self.reference_date or end <= self.reference_date or end <= start:
            if fixed_fallback is not None:
                return fixed_fallback
            return self.zero_rate(Decimal("0"))
        t1 = year_fraction(self.reference_date, start, self.day_count) if start > self.reference_date else Decimal("0")
        t2 = year_fraction(self.reference_date, end, self.day_count)
        dt = t2 - t1
        if dt <= Decimal("0"):
            return self.zero_rate(t2)
        df1 = self.discount_factor_at_time(t1)
        df2 = self.discount_factor_at_time(t2)
        return (df1 / df2 - Decimal("1")) / dt

    def parallel_shift(self, shift_bps: Decimal) -> "YieldCurve":
        delta = shift_bps / Decimal("10000")
        shifted = [CurvePoint(p.tenor_years, p.zero_rate + delta) for p in self.points]
        return YieldCurve(
            reference_date=self.reference_date,
            points=shifted,
            day_count=self.day_count,
            name=f"{self.name}_SHIFT_{shift_bps}BPS",
        )


def default_indian_gsec_curve(reference_date: date) -> YieldCurve:
    """Realistic deterministic Indian Sovereign G-Sec baseline curve (~6.65% short to ~7.25% long)."""
    return YieldCurve.nelson_siegel(
        reference_date=reference_date,
        beta0=0.0735,
        beta1=-0.0085,
        beta2=0.0040,
        tau=2.5,
        name="IN_GSEC_BASE",
    )
