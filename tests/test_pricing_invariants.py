"""Mathematical invariant tests: dirty/clean parity, convexity, YTM/Z-spread round-trips, options."""

from __future__ import annotations

import unittest
from datetime import date
from decimal import Decimal

from src.engine.pricer import (
    price_bond_full,
    price_from_curve_exact,
    price_from_yield_exact,
    solve_ytm_exact,
    solve_z_spread_exact,
)
from src.engine.types import (
    BondSpec,
    BusinessDayConvention,
    CouponType,
    DayCountConvention,
    EmbeddedOption,
    Frequency,
)
from src.market.workload import generate_adversarial_portfolio
from src.market.yield_curve import default_indian_gsec_curve


class TestPricingInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.settlement = date(2026, 12, 7)
        self.curve = default_indian_gsec_curve(self.settlement)

    def test_dirty_clean_accrued_identity_across_adversarial_sample(self) -> None:
        bonds, yields = generate_adversarial_portfolio(count=60, seed=99)
        for bond, ytm in zip(bonds, yields):
            res = price_bond_full(bond, self.settlement, ytm=ytm)
            self.assertLess(abs((res.clean_price + res.accrued_interest) - res.dirty_price), Decimal("1e-18"))
            self.assertGreater(res.dirty_price, Decimal("0"))

    def test_strict_monotonicity_and_positive_convexity_including_negative_yields(self) -> None:
        bond = BondSpec(
            isin="INV_MONO",
            issue_date=date(2024, 1, 15),
            maturity_date=date(2034, 1, 15),
            coupon_rate=Decimal("0.0750"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
        )
        yield_grid = [Decimal("-0.02"), Decimal("0.00"), Decimal("0.05"), Decimal("0.10"), Decimal("0.25")]
        prices = []
        for y in yield_grid:
            res = price_bond_full(bond, self.settlement, ytm=y)
            prices.append(res.dirty_price)
            self.assertGreater(res.modified_duration, Decimal("0"))
            self.assertGreater(res.convexity, Decimal("0"))
            self.assertGreater(res.dv01, Decimal("0"))

        # Strict downward monotonicity in yield
        for i in range(len(prices) - 1):
            self.assertGreater(prices[i], prices[i + 1])

        # Jensen's inequality / strict convexity across wide yield interval
        p_mid_actual, _, _, _, _, _ = price_from_yield_exact(bond, self.settlement, Decimal("0.125"))
        p_linear_avg = (prices[1] + prices[4]) / Decimal("2")
        self.assertLess(p_mid_actual, p_linear_avg)

    def test_ytm_and_z_spread_round_trip_precision(self) -> None:
        bonds, yields = generate_adversarial_portfolio(count=40, seed=1234)
        for bond, ytm in zip(bonds, yields):
            dirty, _, _, _, _, _ = price_from_yield_exact(bond, self.settlement, ytm)
            solved_y = solve_ytm_exact(bond, self.settlement, dirty)
            self.assertLess(abs(solved_y - ytm), Decimal("1e-9"))

        sample = bonds[0]
        target_spread = Decimal("142.75")
        p_curve, _, _, _ = price_from_curve_exact(sample, self.settlement, self.curve, z_spread_bps=target_spread)
        solved_z = solve_z_spread_exact(sample, self.settlement, self.curve, p_curve)
        self.assertLess(abs(solved_z - target_spread), Decimal("1e-5"))

    def test_embedded_option_dominance_bounds(self) -> None:
        straight = BondSpec(
            isin="STRAIGHT_BASE",
            issue_date=date(2024, 6, 15),
            maturity_date=date(2032, 6, 15),
            coupon_rate=Decimal("0.0950"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            bdc=BusinessDayConvention.UNADJUSTED,
            calendar_id="NONE",
        )
        callable_bond = BondSpec(
            isin="CALLABLE_TEST",
            issue_date=straight.issue_date,
            maturity_date=straight.maturity_date,
            coupon_rate=straight.coupon_rate,
            frequency=straight.frequency,
            day_count=straight.day_count,
            bdc=straight.bdc,
            calendar_id=straight.calendar_id,
            embedded_options=(EmbeddedOption("CALL", date(2028, 6, 15), Decimal("100.00")),),
        )
        puttable_bond = BondSpec(
            isin="PUTTABLE_TEST",
            issue_date=straight.issue_date,
            maturity_date=straight.maturity_date,
            coupon_rate=straight.coupon_rate,
            frequency=straight.frequency,
            day_count=straight.day_count,
            bdc=straight.bdc,
            calendar_id=straight.calendar_id,
            embedded_options=(EmbeddedOption("PUT", date(2028, 6, 15), Decimal("105.00")),),
        )
        y = Decimal("0.0650")  # Low rates -> call is in-the-money, put is valuable in rate spikes
        r_straight = price_bond_full(straight, self.settlement, ytm=y)
        r_call = price_bond_full(callable_bond, self.settlement, ytm=y)
        r_put = price_bond_full(puttable_bond, self.settlement, ytm=Decimal("0.1100"))
        r_straight_hi = price_bond_full(straight, self.settlement, ytm=Decimal("0.1100"))

        self.assertLessEqual(r_call.option_adjusted_price, r_straight.dirty_price)
        self.assertGreaterEqual(r_put.option_adjusted_price, r_straight_hi.dirty_price)

    def test_ex_dividend_continuity_invariant(self) -> None:
        bond = BondSpec(
            isin="EXDIV_CONT",
            issue_date=date(2025, 1, 10),
            maturity_date=date(2030, 1, 10),
            coupon_rate=Decimal("0.0800"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            ex_dividend_days=5,
            bdc=BusinessDayConvention.UNADJUSTED,
            calendar_id="NONE",
        )
        # Day before ex-dividend vs first day of ex-dividend (pay date 2027-01-10 -> ex-div starts 2027-01-05)
        r_cum = price_bond_full(bond, date(2027, 1, 4), ytm=Decimal("0.0800"))
        r_ex = price_bond_full(bond, date(2027, 1, 5), ytm=Decimal("0.0800"))
        # Clean price should remain nearly continuous (< 5 bps jump) even though dirty price drops by coupon
        self.assertLess(abs(r_cum.clean_price - r_ex.clean_price), Decimal("0.05"))
        self.assertGreater(r_cum.dirty_price - r_ex.dirty_price, Decimal("3.5"))


if __name__ == "__main__":
    unittest.main()
