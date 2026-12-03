"""Institutional coupon, stub, step-up, floating, and amortization cash-flow schedule builder."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from typing import Callable, Optional

from src.engine.calendar import add_months, get_calendar
from src.engine.daycount import year_fraction
from src.engine.types import (
    BondSpec,
    CashFlow,
    CouponType,
    Frequency,
    StubType,
)


def _generate_unadjusted_dates(bond: BondSpec) -> list[tuple[date, date, bool]]:
    """Build (accrual_start, accrual_end, is_stub) periods."""
    if bond.coupon_type == CouponType.ZERO_COUPON or bond.frequency == Frequency.ZERO:
        return [(bond.issue_date, bond.maturity_date, False)]

    months = bond.frequency.months_per_period
    periods: list[tuple[date, date, bool]] = []

    if bond.stub_type in (StubType.NONE, StubType.SHORT_FRONT, StubType.LONG_FRONT):
        # Backward generation from maturity_date
        dates_desc: list[date] = [bond.maturity_date]
        step = 1
        while True:
            prev_date = add_months(bond.maturity_date, -step * months, preserve_eom=bond.end_of_month)
            if prev_date <= bond.issue_date:
                break
            dates_desc.append(prev_date)
            step += 1

        dates_asc = list(reversed(dates_desc))
        if dates_asc[0] > bond.issue_date:
            if bond.stub_type == StubType.LONG_FRONT and len(dates_asc) >= 2:
                dates_asc[0] = bond.issue_date
                is_first_stub = True
            else:
                dates_asc.insert(0, bond.issue_date)
                is_first_stub = (add_months(dates_asc[1], -months, preserve_eom=bond.end_of_month) != bond.issue_date)
        else:
            is_first_stub = False

        for i in range(len(dates_asc) - 1):
            periods.append((dates_asc[i], dates_asc[i + 1], i == 0 and is_first_stub))
        return periods

    # Forward generation from issue_date for SHORT_BACK / LONG_BACK
    dates_asc = [bond.issue_date]
    step = 1
    while True:
        next_date = add_months(bond.issue_date, step * months, preserve_eom=bond.end_of_month)
        if next_date >= bond.maturity_date:
            break
        dates_asc.append(next_date)
        step += 1

    if dates_asc[-1] < bond.maturity_date:
        if bond.stub_type == StubType.LONG_BACK and len(dates_asc) >= 2:
            dates_asc[-1] = bond.maturity_date
            is_last_stub = True
        else:
            dates_asc.append(bond.maturity_date)
            is_last_stub = (add_months(dates_asc[-2], months, preserve_eom=bond.end_of_month) != bond.maturity_date)
    else:
        is_last_stub = False

    n = len(dates_asc) - 1
    for i in range(n):
        periods.append((dates_asc[i], dates_asc[i + 1], i == n - 1 and is_last_stub))
    return periods


def _resolve_coupon_rate(
    bond: BondSpec,
    accrual_start: date,
    accrual_end: date,
    forward_rate_fn: Optional[Callable[[date, date, Decimal], Decimal]] = None,
) -> Decimal:
    if bond.coupon_type == CouponType.ZERO_COUPON:
        return Decimal("0")

    if bond.coupon_type == CouponType.STEP_UP and bond.step_schedule:
        active_rate = bond.coupon_rate
        for entry in sorted(bond.step_schedule, key=lambda x: x.effective_date):
            if entry.effective_date <= accrual_start:
                active_rate = entry.annual_rate
        return active_rate

    if bond.coupon_type == CouponType.FLOATING:
        ref_rate = (
            forward_rate_fn(accrual_start, accrual_end, bond.coupon_rate)
            if forward_rate_fn is not None
            else bond.coupon_rate
        )
        return max(Decimal("0"), ref_rate + (bond.spread_bps / Decimal("10000")))

    return bond.coupon_rate


def build_cash_flow_schedule(
    bond: BondSpec,
    forward_rate_fn: Optional[Callable[[date, date, Decimal], Decimal]] = None,
) -> tuple[CashFlow, ...]:
    """Generate the complete deterministic cash-flow schedule for a bond."""
    cal = get_calendar(bond.calendar_id)
    unadjusted_periods = _generate_unadjusted_dates(bond)
    months = bond.frequency.months_per_period if bond.frequency != Frequency.ZERO else 0

    amort_map: dict[date, Decimal] = {}
    if bond.amortization_schedule:
        for entry in bond.amortization_schedule:
            adj_d = cal.adjust(entry.payment_date, bond.bdc)
            amort_map[adj_d] = amort_map.get(adj_d, Decimal("0")) + entry.principal_fraction

    remaining_notional = bond.face_value
    flows: list[CashFlow] = []
    num_periods = len(unadjusted_periods)

    for idx, (u_start, u_end, is_stub) in enumerate(unadjusted_periods):
        pay_date = cal.adjust(u_end, bond.bdc)
        rate = _resolve_coupon_rate(bond, u_start, u_end, forward_rate_fn)

        if is_stub and months > 0:
            # Reference regular period for ACT/ACT ICMA stub calculations
            if idx == 0:
                ref_end = u_end
                ref_start = add_months(u_end, -months, preserve_eom=bond.end_of_month)
            else:
                ref_start = u_start
                ref_end = add_months(u_start, months, preserve_eom=bond.end_of_month)
        else:
            ref_start, ref_end = u_start, u_end

        dcf = year_fraction(
            u_start,
            u_end,
            bond.day_count,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=max(1, bond.frequency.value),
        )

        coupon_amt = (remaining_notional * rate * dcf) if bond.coupon_type != CouponType.ZERO_COUPON else Decimal("0")

        if bond.amortization_schedule:
            if idx == num_periods - 1:
                principal_amt = remaining_notional
            else:
                frac = amort_map.get(pay_date, Decimal("0"))
                principal_amt = bond.face_value * frac
                principal_amt = min(principal_amt, remaining_notional)
        else:
            principal_amt = remaining_notional if idx == num_periods - 1 else Decimal("0")

        total_amt = coupon_amt + principal_amt
        flows.append(
            CashFlow(
                period_index=idx + 1,
                accrual_start=u_start,
                accrual_end=u_end,
                payment_date=pay_date,
                notional_start=remaining_notional,
                coupon_rate=rate,
                day_count_fraction=dcf,
                coupon_amount=coupon_amt,
                principal_amount=principal_amt,
                total_amount=total_amt,
                is_stub=is_stub,
            )
        )
        remaining_notional = max(Decimal("0"), remaining_notional - principal_amt)

    return tuple(flows)


def is_ex_dividend_coupon(
    bond: BondSpec,
    settlement_date: date,
    cf: CashFlow,
) -> bool:
    """Return True if settlement falls in the ex-dividend window for cash flow `cf`."""
    if bond.ex_dividend_days <= 0 or bond.coupon_type == CouponType.ZERO_COUPON:
        return False
    if not (cf.accrual_start <= settlement_date < cf.accrual_end):
        return False
    cal = get_calendar(bond.calendar_id)
    ex_div_cutoff = cal.shift_business_days(cf.payment_date, -bond.ex_dividend_days)
    return settlement_date >= ex_div_cutoff


def compute_accrued_interest(
    bond: BondSpec,
    settlement_date: date,
    schedule: tuple[CashFlow, ...],
) -> Decimal:
    """Compute exact accrued interest at settlement, honoring ex-dividend windows."""
    if bond.coupon_type == CouponType.ZERO_COUPON or settlement_date <= bond.issue_date:
        return Decimal("0")

    months = bond.frequency.months_per_period if bond.frequency != Frequency.ZERO else 0

    for cf in schedule:
        if cf.accrual_start <= settlement_date < cf.accrual_end:
            if cf.is_stub and months > 0 and cf.period_index == 1:
                ref_end = cf.accrual_end
                ref_start = add_months(cf.accrual_end, -months, preserve_eom=bond.end_of_month)
            else:
                ref_start, ref_end = cf.accrual_start, cf.accrual_end

            if is_ex_dividend_coupon(bond, settlement_date, cf):
                # Negative accrued interest when settling ex-dividend (buyer forfeits upcoming coupon)
                rem_dcf = year_fraction(
                    settlement_date,
                    cf.accrual_end,
                    bond.day_count,
                    ref_start=ref_start,
                    ref_end=ref_end,
                    frequency=max(1, bond.frequency.value),
                )
                return -(cf.notional_start * cf.coupon_rate * rem_dcf)

            acc_dcf = year_fraction(
                cf.accrual_start,
                settlement_date,
                bond.day_count,
                ref_start=ref_start,
                ref_end=ref_end,
                frequency=max(1, bond.frequency.value),
            )
            return cf.notional_start * cf.coupon_rate * acc_dcf

    return Decimal("0")
