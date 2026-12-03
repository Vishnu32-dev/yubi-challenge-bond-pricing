"""Exact fixed-point day-count fraction calculations across institutional conventions."""

from __future__ import annotations

import calendar as std_calendar
from datetime import date
from decimal import Decimal, getcontext
from typing import Optional

from src.engine.calendar import add_months
from src.engine.types import DayCountConvention

getcontext().prec = 28


def _is_end_of_february(d: date) -> bool:
    if d.month != 2:
        return False
    return d.day == (29 if std_calendar.isleap(d.year) else 28)


def _icma_quasi_periods_fraction(
    start: date,
    end: date,
    ref_start: date,
    ref_end: date,
    frequency: int,
) -> Decimal:
    """Exact ICMA Rule 251 day-count fraction supporting both short and long stubs."""
    ref_days = (ref_end - ref_start).days
    if ref_days <= 0 or frequency <= 0 or (12 % frequency) != 0:
        return Decimal((end - start).days) / Decimal("365")

    if start >= ref_start and end <= ref_end:
        return Decimal((end - start).days) / (Decimal(frequency) * Decimal(ref_days))

    months = 12 // frequency
    total = Decimal("0")
    # Walk quasi-coupon periods covering [start, end] anchored on ref_end
    q_end = ref_end
    while q_end < end:
        q_end = add_months(q_end, months, preserve_eom=True)
    while q_end > start:
        q_start = add_months(q_end, -months, preserve_eom=True)
        seg_start = max(start, q_start)
        seg_end = min(end, q_end)
        if seg_end > seg_start:
            q_days = (q_end - q_start).days
            total += Decimal((seg_end - seg_start).days) / (Decimal(frequency) * Decimal(q_days))
        q_end = q_start
    return total


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    *,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    frequency: int = 2,
) -> Decimal:
    """Compute exact day-count year fraction in Decimal(28) precision."""
    if end < start:
        raise ValueError(f"end date ({end}) cannot precede start date ({start})")
    if end == start:
        return Decimal("0")

    if convention == DayCountConvention.ACT_360:
        return Decimal((end - start).days) / Decimal("360")

    if convention == DayCountConvention.ACT_365F:
        return Decimal((end - start).days) / Decimal("365")

    if convention == DayCountConvention.ACT_ACT_ISDA:
        total = Decimal("0")
        curr_year = start.year
        while curr_year <= end.year:
            year_start = date(curr_year, 1, 1)
            next_year_start = date(curr_year + 1, 1, 1)
            seg_start = max(start, year_start)
            seg_end = min(end, next_year_start)
            if seg_end > seg_start:
                days_in_year = Decimal("366") if std_calendar.isleap(curr_year) else Decimal("365")
                total += Decimal((seg_end - seg_start).days) / days_in_year
            curr_year += 1
        return total

    if convention == DayCountConvention.ACT_ACT_ICMA:
        r_start = ref_start or start
        r_end = ref_end or end
        return _icma_quasi_periods_fraction(start, end, r_start, r_end, frequency)

    if convention == DayCountConvention.THIRTY_360_US:
        d1 = start.day
        m1 = start.month
        y1 = start.year
        d2 = end.day
        m2 = end.month
        y2 = end.year

        eom_feb_start = _is_end_of_february(start)
        eom_feb_end = _is_end_of_february(end)

        if eom_feb_start and eom_feb_end:
            d2 = 30
        if eom_feb_start or d1 == 31:
            d1 = 30
        if d2 == 31 and d1 == 30:
            d2 = 30

        days_360 = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
        return Decimal(days_360) / Decimal("360")

    if convention == DayCountConvention.THIRTY_E_360:
        d1 = min(start.day, 30)
        d2 = min(end.day, 30)
        days_360 = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
        return Decimal(days_360) / Decimal("360")

    raise ValueError(f"Unsupported DayCountConvention: {convention}")
