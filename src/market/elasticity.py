"""Institutional Price Elasticity of Demand & primary/secondary market clearing engine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True, slots=True)
class InvestorCohort:
    """Represents a distinct institutional buyer segment (e.g., Banks HTM, Mutual Funds, Insurance)."""

    name: str
    base_demand_units: float
    reference_price: float
    price_elasticity: float    # Must be strictly negative: d(ln Q) / d(ln P) < 0
    reservation_price: float   # Maximum price above which demand decays exponentially

    def __post_init__(self) -> None:
        if self.base_demand_units < 0:
            raise ValueError("base_demand_units must be non-negative")
        if self.reference_price <= 0 or self.reservation_price <= 0:
            raise ValueError("Prices must be positive")
        if self.price_elasticity >= 0:
            raise ValueError(f"InvestorCohort {self.name}: price_elasticity must be < 0, got {self.price_elasticity}")

    def demand_at_price(self, price: float, stress_multiplier: float = 1.0) -> float:
        """Smooth, strictly decreasing demand function Q(P) >= 0."""
        if price <= 0.0:
            raise ValueError("Price must be strictly positive")
        core = self.base_demand_units * stress_multiplier * ((price / self.reference_price) ** self.price_elasticity)
        if price > self.reservation_price:
            # Smooth exponential taper above mandate ceiling (strictly preserves monotonicity)
            excess = (price - self.reservation_price) / self.reservation_price
            core *= math.exp(-8.0 * excess)
        return max(0.0, core)


@dataclass(frozen=True, slots=True)
class DemandCurvePoint:
    price: float
    yield_pct: float
    total_demand_units: float
    allocated_units: float
    point_price_elasticity: float
    yield_elasticity: float
    issuer_proceeds: float
    bid_to_cover: float


@dataclass(frozen=True, slots=True)
class MarketClearingReport:
    clearing_price: float
    clearing_yield_pct: float
    issue_size_units: int
    total_demand_at_clearing: float
    allocated_units: float
    bid_to_cover: float
    point_price_elasticity_at_clearing: float
    issuer_proceeds: float
    curve_samples: tuple[DemandCurvePoint, ...]


class DemandElasticityModel:
    """Aggregates multi-cohort institutional demand and computes clearing equilibria."""

    def __init__(self, cohorts: Sequence[InvestorCohort]) -> None:
        if not cohorts:
            raise ValueError("At least one InvestorCohort is required")
        self.cohorts = tuple(cohorts)

    @classmethod
    def default_indian_institutional(cls, reference_price: float = 100.0, issue_size_units: int = 1_000_000) -> "DemandElasticityModel":
        return cls(
            cohorts=(
                InvestorCohort("Banks_HTM", issue_size_units * 0.40, reference_price, -1.35, reference_price * 1.10),
                InvestorCohort("Mutual_Funds", issue_size_units * 0.30, reference_price, -2.40, reference_price * 1.08),
                InvestorCohort("Insurance_Pension", issue_size_units * 0.25, reference_price, -0.85, reference_price * 1.12),
                InvestorCohort("Wealth_HNI", issue_size_units * 0.15, reference_price, -3.10, reference_price * 1.06),
            )
        )

    def total_demand(self, price: float, stress_multiplier: float = 1.0) -> float:
        if stress_multiplier < 0.0 or not math.isfinite(stress_multiplier):
            raise ValueError(f"stress_multiplier must be finite and >= 0, got {stress_multiplier}")
        return sum(c.demand_at_price(price, stress_multiplier=stress_multiplier) for c in self.cohorts)

    def point_price_elasticity(self, price: float, stress_multiplier: float = 1.0) -> float:
        """Exact numerical log-derivative d(ln Q)/d(ln P) <= 0."""
        h = max(1e-5, price * 1e-4)
        q_lo = self.total_demand(price - h, stress_multiplier=stress_multiplier)
        q_hi = self.total_demand(price + h, stress_multiplier=stress_multiplier)
        q_mid = self.total_demand(price, stress_multiplier=stress_multiplier)
        if q_mid <= 1e-12:
            return 0.0
        dq_dp = (q_hi - q_lo) / (2.0 * h)
        return (dq_dp * price) / q_mid

    def solve_clearing_price(
        self,
        issue_size_units: int,
        min_price: float = 50.0,
        max_price: float = 150.0,
        stress_multiplier: float = 1.0,
    ) -> float:
        """Find market-clearing price P* where Q(P*) == issue_size_units (or boundary)."""
        if issue_size_units <= 0:
            raise ValueError("issue_size_units must be positive")
        target = float(issue_size_units)
        if self.total_demand(min_price, stress_multiplier) <= target:
            return min_price
        if self.total_demand(max_price, stress_multiplier) >= target:
            return max_price

        lo, hi = min_price, max_price
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            q_mid = self.total_demand(mid, stress_multiplier)
            if abs(q_mid - target) <= 1e-6:
                return mid
            if q_mid > target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def analyze_market_clearing(
        self,
        issue_size_units: int,
        price_to_yield_fn,
        reference_price: float = 100.0,
        stress_multiplier: float = 1.0,
        num_samples: int = 15,
    ) -> MarketClearingReport:
        p_star = self.solve_clearing_price(
            issue_size_units,
            min_price=max(10.0, reference_price * 0.70),
            max_price=reference_price * 1.30,
            stress_multiplier=stress_multiplier,
        )
        y_star = float(price_to_yield_fn(p_star)) * 100.0
        q_star = self.total_demand(p_star, stress_multiplier)
        alloc_star = min(float(issue_size_units), q_star)
        eps_star = self.point_price_elasticity(p_star, stress_multiplier)

        p_low = max(10.0, reference_price * 0.90)
        p_high = reference_price * 1.10
        step = (p_high - p_low) / max(1, num_samples - 1)
        samples: list[DemandCurvePoint] = []
        for k in range(num_samples):
            p = p_low + k * step
            y_val = float(price_to_yield_fn(p))
            q = self.total_demand(p, stress_multiplier)
            alloc = min(float(issue_size_units), q)
            eps_p = self.point_price_elasticity(p, stress_multiplier)
            eps_y = 0.0
            # Direct numerical yield elasticity d(ln Q)/d(ln y)
            p_up = p * 1.0005
            p_dn = p * 0.9995
            y_up = float(price_to_yield_fn(p_up))
            y_dn = float(price_to_yield_fn(p_dn))
            q_up = self.total_demand(p_up, stress_multiplier)
            q_dn = self.total_demand(p_dn, stress_multiplier)
            if abs(y_up - y_dn) > 1e-12 and q > 1e-12 and abs(y_val) > 1e-12:
                dq_dy = (q_up - q_dn) / (y_up - y_dn)
                eps_y = (dq_dy * y_val) / q

            samples.append(
                DemandCurvePoint(
                    price=round(p, 6),
                    yield_pct=round(y_val * 100.0, 6),
                    total_demand_units=round(q, 2),
                    allocated_units=round(alloc, 2),
                    point_price_elasticity=round(eps_p, 6),
                    yield_elasticity=round(eps_y, 6),
                    issuer_proceeds=round(p * alloc, 2),
                    bid_to_cover=round(q / float(issue_size_units), 4),
                )
            )

        return MarketClearingReport(
            clearing_price=round(p_star, 6),
            clearing_yield_pct=round(y_star, 6),
            issue_size_units=issue_size_units,
            total_demand_at_clearing=round(q_star, 2),
            allocated_units=round(alloc_star, 2),
            bid_to_cover=round(q_star / float(issue_size_units), 4),
            point_price_elasticity_at_clearing=round(eps_star, 6),
            issuer_proceeds=round(p_star * alloc_star, 2),
            curve_samples=tuple(samples),
        )
