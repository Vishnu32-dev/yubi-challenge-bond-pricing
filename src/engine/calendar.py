"""Deterministic business-day calendars and date-roll arithmetic."""

from __future__ import annotations

import calendar as std_calendar
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import FrozenSet

from src.engine.types import BusinessDayConvention


@dataclass(frozen=True, slots=True)
class BusinessCalendar:
    calendar_id: str
    weekend_weekdays: FrozenSet[int] = frozenset({5, 6})  # Saturday=5, Sunday=6
    fixed_month_days: FrozenSet[tuple[int, int]] = frozenset()
    extra_holidays: FrozenSet[date] = frozenset()

    def is_holiday(self, d: date) -> bool:
        if d.weekday() in self.weekend_weekdays:
            return True
        if (d.month, d.day) in self.fixed_month_days:
            return True
        return d in self.extra_holidays

    def is_business_day(self, d: date) -> bool:
        return not self.is_holiday(d)

    def adjust(self, d: date, bdc: BusinessDayConvention) -> date:
        if bdc == BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d

        if bdc == BusinessDayConvention.FOLLOWING:
            curr = d
            while not self.is_business_day(curr):
                curr += timedelta(days=1)
            return curr

        if bdc == BusinessDayConvention.PRECEDING:
            curr = d
            while not self.is_business_day(curr):
                curr -= timedelta(days=1)
            return curr

        if bdc == BusinessDayConvention.MODIFIED_FOLLOWING:
            curr = d
            while not self.is_business_day(curr):
                curr += timedelta(days=1)
            if curr.month != d.month:
                curr = d
                while not self.is_business_day(curr):
                    curr -= timedelta(days=1)
            return curr

        raise ValueError(f"Unsupported BusinessDayConvention: {bdc}")

    def shift_business_days(self, d: date, offset: int) -> date:
        if offset == 0:
            return d
        step = 1 if offset > 0 else -1
        remaining = abs(offset)
        curr = d
        while remaining > 0:
            curr += timedelta(days=step)
            if self.is_business_day(curr):
                remaining -= 1
        return curr


_CALENDAR_REGISTRY: dict[str, BusinessCalendar] = {
    "NONE": BusinessCalendar(
        calendar_id="NONE",
        weekend_weekdays=frozenset(),
        fixed_month_days=frozenset(),
    ),
    "IN_MUMBAI": BusinessCalendar(
        calendar_id="IN_MUMBAI",
        weekend_weekdays=frozenset({5, 6}),
        fixed_month_days=frozenset(
            {
                (1, 26),   # Republic Day
                (5, 1),    # Maharashtra Day
                (8, 15),   # Independence Day
                (10, 2),   # Gandhi Jayanti
                (12, 25),  # Christmas Day
            }
        ),
    ),
    "US_NY": BusinessCalendar(
        calendar_id="US_NY",
        weekend_weekdays=frozenset({5, 6}),
        fixed_month_days=frozenset(
            {
                (1, 1),    # New Year's Day
                (6, 19),   # Juneteenth
                (7, 4),    # Independence Day
                (11, 11),  # Veterans Day
                (12, 25),  # Christmas Day
            }
        ),
    ),
    "TARGET": BusinessCalendar(
        calendar_id="TARGET",
        weekend_weekdays=frozenset({5, 6}),
        fixed_month_days=frozenset(
            {
                (1, 1),    # New Year's Day
                (5, 1),    # Labour Day
                (12, 25),  # Christmas Day
                (12, 26),  # Boxing Day
            }
        ),
    ),
}


def get_calendar(calendar_id: str) -> BusinessCalendar:
    cal = _CALENDAR_REGISTRY.get(calendar_id)
    if cal is None:
        raise ValueError(f"Unknown calendar_id '{calendar_id}'. Available: {sorted(_CALENDAR_REGISTRY)}")
    return cal


def add_months(d: date, months: int, preserve_eom: bool = True) -> date:
    """Shift a date by an exact number of calendar months with optional end-of-month preservation."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year, target_month_zero = divmod(total_months, 12)
    target_month = target_month_zero + 1
    last_day = std_calendar.monthrange(target_year, target_month)[1]
    is_source_eom = d.day == std_calendar.monthrange(d.year, d.month)[1]
    if preserve_eom and is_source_eom:
        target_day = last_day
    else:
        target_day = min(d.day, last_day)
    return date(target_year, target_month, target_day)
