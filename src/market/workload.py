"""Deterministic, seeded out-of-sample and adversarial bond workload generator."""

from __future__ import annotations

import random
from datetime import date, timedelta
from decimal import Decimal

from src.engine.types import (
    AmortizationEntry,
    BondSpec,
    BusinessDayConvention,
    CouponType,
    DayCountConvention,
    EmbeddedOption,
    Frequency,
    StepScheduleEntry,
    StubType,
)


def generate_adversarial_portfolio(
    count: int,
    seed: int = 20261206,
    settlement_date: date = date(2026, 12, 7),
) -> tuple[list[BondSpec], list[Decimal]]:
    """Generate `count` diverse, out-of-sample active bonds plus market yields (no hardcoded lookups)."""
    rng = random.Random(seed)
    base_issue_dates = [
        date(2020, 2, 29),  # Leap day issue
        date(2021, 8, 31),  # EOM August
        date(2023, 1, 15),
        date(2024, 5, 1),   # Holiday boundary
        date(2025, 3, 30),
    ]
    day_counts = list(DayCountConvention)
    bdcs = list(BusinessDayConvention)
    freqs = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY]
    stubs = [StubType.SHORT_FRONT, StubType.LONG_FRONT, StubType.SHORT_BACK]
    calendars = ["IN_MUMBAI", "US_NY", "TARGET", "NONE"]

    bonds: list[BondSpec] = []
    yields: list[Decimal] = []

    for idx in range(count):
        issue = rng.choice(base_issue_dates) + timedelta(days=rng.randint(0, 120))
        min_maturity = settlement_date + timedelta(days=90)
        min_tenor_from_issue = max(210, (min_maturity - issue).days)
        tenor_days = rng.randint(min_tenor_from_issue, min_tenor_from_issue + 365 * 20)
        maturity = issue + timedelta(days=tenor_days)
        is_zero = (idx % 10 == 0)
        freq = Frequency.ZERO if is_zero else rng.choice(freqs)
        coupon_type = CouponType.ZERO_COUPON if is_zero else CouponType.FIXED
        coupon_rate = Decimal("0") if is_zero else Decimal(f"{rng.uniform(0.035, 0.145):.4f}")

        # Inject edge-case structures periodically
        step_sched: tuple[StepScheduleEntry, ...] = ()
        amort_sched: tuple[AmortizationEntry, ...] = ()
        options: tuple[EmbeddedOption, ...] = ()
        ex_div = 7 if idx % 7 == 0 else 0

        if not is_zero and idx % 15 == 1 and tenor_days > 1460:
            coupon_type = CouponType.STEP_UP
            mid_d = issue + timedelta(days=tenor_days // 2)
            step_sched = (StepScheduleEntry(mid_d, coupon_rate + Decimal("0.0150")),)

        if not is_zero and idx % 20 == 2 and tenor_days > 1095:
            call_d = issue + timedelta(days=tenor_days // 2)
            options = (EmbeddedOption("CALL", call_d, Decimal("101.00")),)

        if not is_zero and idx % 25 == 3 and tenor_days > 1095:
            put_d = issue + timedelta(days=tenor_days // 2)
            options = (EmbeddedOption("PUT", put_d, Decimal("99.50")),)

        if not is_zero and idx % 30 == 4 and tenor_days > 1095:
            amort_sched = (
                AmortizationEntry(issue + timedelta(days=tenor_days // 2), Decimal("0.40")),
                AmortizationEntry(maturity, Decimal("0.60")),
            )

        spec = BondSpec(
            isin=f"INE{idx:09d}",
            issue_date=issue,
            maturity_date=maturity,
            face_value=Decimal("100.00"),
            coupon_rate=coupon_rate,
            frequency=freq,
            day_count=rng.choice(day_counts),
            bdc=rng.choice(bdcs),
            calendar_id=rng.choice(calendars),
            coupon_type=coupon_type,
            stub_type=rng.choice(stubs),
            step_schedule=step_sched,
            amortization_schedule=amort_sched,
            embedded_options=options,
            ex_dividend_days=ex_div,
            issue_size_units=rng.randint(250_000, 5_000_000),
        )
        y_val = Decimal(f"{rng.uniform(0.03, 0.16):.5f}")
        bonds.append(spec)
        yields.append(y_val)

    return bonds, yields
