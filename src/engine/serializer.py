"""JSON serialization and validation helpers for BondSpec and PricingResult."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

from src.engine.types import (
    AmortizationEntry,
    BondSpec,
    BusinessDayConvention,
    CouponType,
    DayCountConvention,
    EmbeddedOption,
    Frequency,
    PricingResult,
    StepScheduleEntry,
    StubType,
)
from src.market.elasticity import MarketClearingReport
from src.market.yield_curve import CurvePoint, YieldCurve, default_indian_gsec_curve


def _parse_frequency(val: Any) -> Frequency:
    if isinstance(val, str) and not val.strip().lstrip("-").isdigit():
        key = val.strip().upper()
        if key in Frequency.__members__:
            return Frequency[key]
        raise ValueError(f"Unsupported frequency '{val}'")
    return Frequency(int(val))


def yield_curve_from_payload(payload: dict[str, Any], settlement: date) -> YieldCurve:
    """Build YieldCurve from custom JSON knots if provided, else parametric Nelson-Siegel curve."""
    raw_curve = payload.get("yield_curve")
    if raw_curve:
        pts = [
            CurvePoint(
                tenor_years=Decimal(str(pt["tenor_years"])),
                zero_rate=Decimal(str(pt["zero_rate"])),
            )
            for pt in raw_curve
        ]
        return YieldCurve(reference_date=settlement, points=pts, name=str(payload.get("curve_name", "CUSTOM_CURVE")))
    return default_indian_gsec_curve(settlement)


def bond_spec_from_dict(raw: dict[str, Any]) -> BondSpec:
    step_sched = tuple(
        StepScheduleEntry(
            effective_date=date.fromisoformat(item["effective_date"]),
            annual_rate=Decimal(str(item["annual_rate"])),
        )
        for item in raw.get("step_schedule", [])
    )
    amort_sched = tuple(
        AmortizationEntry(
            payment_date=date.fromisoformat(item["payment_date"]),
            principal_fraction=Decimal(str(item["principal_fraction"])),
        )
        for item in raw.get("amortization_schedule", [])
    )
    options = tuple(
        EmbeddedOption(
            option_type=str(item["option_type"]).upper(),  # type: ignore[arg-type]
            exercise_date=date.fromisoformat(item["exercise_date"]),
            strike_price=Decimal(str(item["strike_price"])),
        )
        for item in raw.get("embedded_options", [])
    )
    return BondSpec(
        isin=str(raw.get("isin", "CUSTOM_BOND")),
        issue_date=date.fromisoformat(raw["issue_date"]),
        maturity_date=date.fromisoformat(raw["maturity_date"]),
        face_value=Decimal(str(raw.get("face_value", "100.00"))),
        coupon_rate=Decimal(str(raw.get("coupon_rate", "0.00"))),
        frequency=_parse_frequency(raw.get("frequency", 2)),
        day_count=DayCountConvention(str(raw.get("day_count", "ACT/ACT_ICMA"))),
        bdc=BusinessDayConvention(str(raw.get("bdc", "MODIFIED_FOLLOWING"))),
        calendar_id=str(raw.get("calendar_id", "IN_MUMBAI")),
        coupon_type=CouponType(str(raw.get("coupon_type", "FIXED"))),
        stub_type=StubType(str(raw.get("stub_type", "SHORT_FRONT"))),
        spread_bps=Decimal(str(raw.get("spread_bps", "0"))),
        step_schedule=step_sched,
        amortization_schedule=amort_sched,
        embedded_options=options,
        ex_dividend_days=int(raw.get("ex_dividend_days", 0)),
        end_of_month=bool(raw.get("end_of_month", True)),
        issue_size_units=int(raw.get("issue_size_units", 1_000_000)),
    )


def pricing_result_to_dict(res: PricingResult) -> dict[str, Any]:
    return {
        "isin": res.isin,
        "settlement_date": res.settlement_date.isoformat(),
        "dirty_price": round(float(res.dirty_price), 6),
        "clean_price": round(float(res.clean_price), 6),
        "accrued_interest": round(float(res.accrued_interest), 6),
        "ytm_pct": round(float(res.ytm) * 100.0, 6),
        "macaulay_duration": round(float(res.macaulay_duration), 6),
        "modified_duration": round(float(res.modified_duration), 6),
        "convexity": round(float(res.convexity), 6),
        "dv01": round(float(res.dv01), 6),
        "z_spread_bps": round(float(res.z_spread_bps), 4) if res.z_spread_bps is not None else None,
        "option_adjusted_price": (
            round(float(res.option_adjusted_price), 6) if res.option_adjusted_price is not None else None
        ),
        "option_value": round(float(res.option_value), 6),
        "cash_flows": [
            {
                "period": cf.period_index,
                "accrual_start": cf.accrual_start.isoformat(),
                "accrual_end": cf.accrual_end.isoformat(),
                "payment_date": cf.payment_date.isoformat(),
                "notional_start": round(float(cf.notional_start), 4),
                "coupon_rate_pct": round(float(cf.coupon_rate) * 100.0, 4),
                "dcf": round(float(cf.day_count_fraction), 6),
                "coupon_amount": round(float(cf.coupon_amount), 6),
                "principal_amount": round(float(cf.principal_amount), 6),
                "total_amount": round(float(cf.total_amount), 6),
                "is_stub": cf.is_stub,
            }
            for cf in res.cash_flows
        ],
    }


def clearing_report_to_dict(report: MarketClearingReport) -> dict[str, Any]:
    return {
        "clearing_price": report.clearing_price,
        "clearing_yield_pct": report.clearing_yield_pct,
        "issue_size_units": report.issue_size_units,
        "total_demand_at_clearing": report.total_demand_at_clearing,
        "allocated_units": report.allocated_units,
        "bid_to_cover": report.bid_to_cover,
        "point_price_elasticity_at_clearing": report.point_price_elasticity_at_clearing,
        "issuer_proceeds": report.issuer_proceeds,
        "curve_samples": [
            {
                "price": pt.price,
                "yield_pct": pt.yield_pct,
                "total_demand_units": pt.total_demand_units,
                "allocated_units": pt.allocated_units,
                "point_price_elasticity": pt.point_price_elasticity,
                "yield_elasticity": pt.yield_elasticity,
                "issuer_proceeds": pt.issuer_proceeds,
                "bid_to_cover": pt.bid_to_cover,
            }
            for pt in report.curve_samples
        ],
    }
