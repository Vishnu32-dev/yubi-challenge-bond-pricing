"""Core immutable domain types and financial conventions for the bond pricing engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Literal, Optional


class DayCountConvention(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


class Frequency(int, Enum):
    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12

    @property
    def months_per_period(self) -> int:
        if self.value == 0:
            return 0
        return 12 // self.value


class CouponType(str, Enum):
    FIXED = "FIXED"
    ZERO_COUPON = "ZERO_COUPON"
    STEP_UP = "STEP_UP"
    FLOATING = "FLOATING"


class StubType(str, Enum):
    NONE = "NONE"
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"


class CompoundingConvention(str, Enum):
    PERIODIC = "PERIODIC"
    CONTINUOUS = "CONTINUOUS"


@dataclass(frozen=True, slots=True)
class StepScheduleEntry:
    effective_date: date
    annual_rate: Decimal


@dataclass(frozen=True, slots=True)
class AmortizationEntry:
    payment_date: date
    principal_fraction: Decimal


@dataclass(frozen=True, slots=True)
class EmbeddedOption:
    option_type: Literal["CALL", "PUT"]
    exercise_date: date
    strike_price: Decimal  # Per 100 face value


@dataclass(frozen=True, slots=True)
class BondSpec:
    isin: str
    issue_date: date
    maturity_date: date
    face_value: Decimal = Decimal("100.00")
    coupon_rate: Decimal = Decimal("0.00")
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    bdc: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar_id: str = "IN_MUMBAI"
    coupon_type: CouponType = CouponType.FIXED
    stub_type: StubType = StubType.SHORT_FRONT
    spread_bps: Decimal = Decimal("0")
    step_schedule: tuple[StepScheduleEntry, ...] = field(default_factory=tuple)
    amortization_schedule: tuple[AmortizationEntry, ...] = field(default_factory=tuple)
    embedded_options: tuple[EmbeddedOption, ...] = field(default_factory=tuple)
    ex_dividend_days: int = 0
    end_of_month: bool = True
    issue_size_units: int = 1_000_000

    def __post_init__(self) -> None:
        if not self.isin or not self.isin.strip():
            raise ValueError("Bond isin must be non-empty")
        if self.maturity_date <= self.issue_date:
            raise ValueError(
                f"Bond {self.isin}: maturity_date ({self.maturity_date}) must be after issue_date ({self.issue_date})"
            )
        if not self.face_value.is_finite() or self.face_value <= Decimal("0"):
            raise ValueError(f"Bond {self.isin}: face_value must be finite and positive")
        if not self.coupon_rate.is_finite() or self.coupon_rate < Decimal("0"):
            raise ValueError(f"Bond {self.isin}: coupon_rate must be finite and non-negative")
        if not self.spread_bps.is_finite():
            raise ValueError(f"Bond {self.isin}: spread_bps must be finite")
        if self.ex_dividend_days < 0:
            raise ValueError(f"Bond {self.isin}: ex_dividend_days cannot be negative")
        if self.issue_size_units <= 0:
            raise ValueError(f"Bond {self.isin}: issue_size_units must be positive")
        if self.coupon_type == CouponType.ZERO_COUPON and self.coupon_rate != Decimal("0"):
            raise ValueError(f"Bond {self.isin}: ZERO_COUPON bond must have coupon_rate == 0")
        if self.amortization_schedule:
            total_frac = sum(a.principal_fraction for a in self.amortization_schedule)
            if total_frac != Decimal("1"):
                raise ValueError(
                    f"Bond {self.isin}: amortization_schedule fractions must sum to 1, got {total_frac}"
                )


@dataclass(frozen=True, slots=True)
class CashFlow:
    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    notional_start: Decimal
    coupon_rate: Decimal
    day_count_fraction: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_amount: Decimal
    is_stub: bool = False


@dataclass(frozen=True, slots=True)
class PricingResult:
    isin: str
    settlement_date: date
    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    ytm: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    z_spread_bps: Optional[Decimal] = None
    option_adjusted_price: Optional[Decimal] = None
    option_value: Decimal = Decimal("0")
    cash_flows: tuple[CashFlow, ...] = field(default_factory=tuple)
