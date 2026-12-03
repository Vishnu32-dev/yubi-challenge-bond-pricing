"""Unit and edge-case tests for day-count conventions, business calendars, and schedules."""

from __future__ import annotations

import unittest
from datetime import date
from decimal import Decimal

from src.engine.calendar import get_calendar
from src.engine.daycount import year_fraction
from src.engine.schedule import build_cash_flow_schedule, compute_accrued_interest
from src.engine.types import (
    AmortizationEntry,
    BondSpec,
    BusinessDayConvention,
    CouponType,
    DayCountConvention,
    Frequency,
    StepScheduleEntry,
    StubType,
)


class TestDayCountAndSchedules(unittest.TestCase):
    def test_act_act_isda_leap_year_split(self) -> None:
        # 2024 is leap (366), 2025 is non-leap (365)
        start = date(2024, 7, 1)
        end = date(2025, 7, 1)
        dcf = year_fraction(start, end, DayCountConvention.ACT_ACT_ISDA)
        expected = Decimal("184") / Decimal("366") + Decimal("181") / Decimal("365")
        self.assertLess(abs(dcf - expected), Decimal("1e-24"))

    def test_thirty_360_us_feb_eom_and_31_rules(self) -> None:
        dcf = year_fraction(date(2024, 2, 29), date(2024, 3, 31), DayCountConvention.THIRTY_360_US)
        self.assertEqual(dcf, Decimal("30") / Decimal("360"))

        dcf_euro = year_fraction(date(2024, 1, 31), date(2024, 3, 31), DayCountConvention.THIRTY_E_360)
        self.assertEqual(dcf_euro, Decimal("60") / Decimal("360"))

    def test_modified_following_month_end_rollback(self) -> None:
        # 2025-05-31 is Saturday; Following is 2025-06-02 (crosses month), so ModFollowing -> 2025-05-30
        cal = get_calendar("IN_MUMBAI")
        adjusted = cal.adjust(date(2025, 5, 31), BusinessDayConvention.MODIFIED_FOLLOWING)
        self.assertEqual(adjusted, date(2025, 5, 30))
        self.assertTrue(cal.is_business_day(adjusted))

    def test_every_adjusted_payment_date_is_business_day(self) -> None:
        cal = get_calendar("IN_MUMBAI")
        bond = BondSpec(
            isin="TEST_HOLIDAY",
            issue_date=date(2023, 8, 15),
            maturity_date=date(2028, 8, 15),
            coupon_rate=Decimal("0.0750"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            bdc=BusinessDayConvention.MODIFIED_FOLLOWING,
            calendar_id="IN_MUMBAI",
        )
        sched = build_cash_flow_schedule(bond)
        for cf in sched:
            self.assertTrue(cal.is_business_day(cf.payment_date), f"Non-business pay date {cf.payment_date}")

    def test_amortizing_principal_conservation_and_step_up(self) -> None:
        bond = BondSpec(
            isin="TEST_AMORT_STEP",
            issue_date=date(2024, 1, 15),
            maturity_date=date(2028, 1, 15),
            face_value=Decimal("1000.00"),
            coupon_rate=Decimal("0.0800"),
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            coupon_type=CouponType.STEP_UP,
            step_schedule=(StepScheduleEntry(date(2026, 1, 15), Decimal("0.0950")),),
            amortization_schedule=(
                AmortizationEntry(date(2026, 1, 15), Decimal("0.30")),
                AmortizationEntry(date(2027, 1, 15), Decimal("0.30")),
                AmortizationEntry(date(2028, 1, 15), Decimal("0.40")),
            ),
        )
        sched = build_cash_flow_schedule(bond)
        self.assertEqual(sum(cf.principal_amount for cf in sched), Decimal("1000.00"))
        self.assertEqual(sched[0].coupon_rate, Decimal("0.0800"))
        self.assertEqual(sched[2].coupon_rate, Decimal("0.0950"))
        self.assertEqual(sched[3].notional_start, Decimal("400.00"))

    def test_short_front_stub_detection_and_ex_dividend_sign_flip(self) -> None:
        bond = BondSpec(
            isin="TEST_STUB_EXDIV",
            issue_date=date(2025, 3, 1),
            maturity_date=date(2027, 6, 15),
            coupon_rate=Decimal("0.0800"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            stub_type=StubType.SHORT_FRONT,
            ex_dividend_days=5,
            calendar_id="NONE",
            bdc=BusinessDayConvention.UNADJUSTED,
        )
        sched = build_cash_flow_schedule(bond)
        self.assertTrue(sched[0].is_stub)
        self.assertFalse(sched[1].is_stub)

        # Cum-dividend vs ex-dividend
        acc_cum = compute_accrued_interest(bond, date(2025, 12, 1), sched)
        acc_ex = compute_accrued_interest(bond, date(2025, 12, 12), sched)
        self.assertGreater(acc_cum, Decimal("0"))
        self.assertLess(acc_ex, Decimal("0"))


if __name__ == "__main__":
    unittest.main()
