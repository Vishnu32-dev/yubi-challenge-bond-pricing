"""Exact Decimal(28) reference bond pricer, YTM/Z-spread solver, Greeks, and binomial OAS engine."""

from __future__ import annotations

import math
from datetime import date
from decimal import Decimal, getcontext
from typing import Optional

from src.engine.daycount import year_fraction
from src.engine.schedule import (
    build_cash_flow_schedule,
    compute_accrued_interest,
    is_ex_dividend_coupon,
)
from src.engine.types import (
    BondSpec,
    CashFlow,
    CouponType,
    DayCountConvention,
    Frequency,
    PricingResult,
)
from src.market.yield_curve import YieldCurve

getcontext().prec = 28

_ZERO = Decimal("0")
_ONE = Decimal("1")
_HUNDRED = Decimal("100")


def _time_to_payment(
    settlement_date: date,
    payment_date: date,
    convention: DayCountConvention,
) -> Decimal:
    """Time in years from settlement to payment using ACT/365F or bond's continuous basis."""
    if payment_date <= settlement_date:
        return _ZERO
    # Standardize discounting time axis using ACT/365F for smooth cross-convention comparability,
    # while coupon accrual strictly uses the bond's contractual day-count convention.
    if convention in (DayCountConvention.ACT_360, DayCountConvention.ACT_365F, DayCountConvention.ACT_ACT_ISDA):
        return year_fraction(settlement_date, payment_date, convention)
    return year_fraction(settlement_date, payment_date, DayCountConvention.ACT_365F)


def _buyer_cash_flows(
    bond: BondSpec,
    settlement_date: date,
    schedule: tuple[CashFlow, ...],
) -> list[tuple[Decimal, Decimal, CashFlow]]:
    """Return (t_years, buyer_cash_flow_amount, cf) for payments after settlement."""
    result: list[tuple[Decimal, Decimal, CashFlow]] = []
    for cf in schedule:
        if cf.payment_date <= settlement_date:
            continue
        t = _time_to_payment(settlement_date, cf.payment_date, bond.day_count)
        if is_ex_dividend_coupon(bond, settlement_date, cf):
            amt = cf.principal_amount
        else:
            amt = cf.total_amount
        if amt != _ZERO:
            result.append((t, amt, cf))
    return result


def price_from_yield_exact(
    bond: BondSpec,
    settlement_date: date,
    ytm: Decimal,
    schedule: Optional[tuple[CashFlow, ...]] = None,
    curve: Optional[YieldCurve] = None,
) -> tuple[Decimal, Decimal, Decimal, Decimal, Decimal, Decimal]:
    """Compute (dirty, clean, accrued, mac_dur, mod_dur, convexity) in exact Decimal(28)."""
    if schedule is None:
        fwd_fn = curve.forward_rate if (curve is not None and bond.coupon_type == CouponType.FLOATING) else None
        schedule = build_cash_flow_schedule(bond, forward_rate_fn=fwd_fn)

    freq = Decimal(max(1, bond.frequency.value if bond.frequency != Frequency.ZERO else 2))
    periodic_rate = _ONE + (ytm / freq)
    if periodic_rate <= _ZERO:
        raise ValueError(f"Invalid YTM {ytm}: (1 + y/freq) must be strictly positive")

    flows = _buyer_cash_flows(bond, settlement_date, schedule)
    accrued = compute_accrued_interest(bond, settlement_date, schedule)

    dirty = _ZERO
    weighted_t = _ZERO
    weighted_conv = _ZERO

    for t, amt, _ in flows:
        periods = freq * t
        df = periodic_rate ** (-periods)
        pv = amt * df
        dirty += pv
        weighted_t += t * pv
        weighted_conv += t * (t + (_ONE / freq)) * pv

    clean = dirty - accrued

    if dirty > _ZERO:
        mac_dur = weighted_t / dirty
        mod_dur = mac_dur / periodic_rate
        convexity = weighted_conv / (dirty * (periodic_rate ** 2))
    else:
        mac_dur = _ZERO
        mod_dur = _ZERO
        convexity = _ZERO

    return dirty, clean, accrued, mac_dur, mod_dur, convexity


def solve_ytm_exact(
    bond: BondSpec,
    settlement_date: date,
    target_dirty_price: Decimal,
    schedule: Optional[tuple[CashFlow, ...]] = None,
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 80,
) -> Decimal:
    """Solve YTM from dirty price via safeguarded Newton-Raphson + bisection."""
    if schedule is None:
        schedule = build_cash_flow_schedule(bond)

    flows = _buyer_cash_flows(bond, settlement_date, schedule)
    if not flows:
        return _ZERO
    if target_dirty_price <= _ZERO:
        raise ValueError(f"target_dirty_price must be positive, got {target_dirty_price}")

    freq = Decimal(max(1, bond.frequency.value if bond.frequency != Frequency.ZERO else 2))
    low = -freq + Decimal("0.0001")
    high = Decimal("2.00")

    def f_and_df(y: Decimal) -> tuple[Decimal, Decimal]:
        base = _ONE + y / freq
        pv_sum = _ZERO
        dpv_dy = _ZERO
        for t, amt, _ in flows:
            n_per = freq * t
            df = base ** (-n_per)
            pv = amt * df
            pv_sum += pv
            dpv_dy += -t * pv / base
        return pv_sum - target_dirty_price, dpv_dy

    f_low, _ = f_and_df(low)
    f_high, _ = f_and_df(high)
    while f_high > _ZERO and high < Decimal("200.0"):
        high *= Decimal("2")
        f_high, _ = f_and_df(high)

    if f_low < _ZERO or f_high > _ZERO:
        raise ValueError(f"Could not bracket YTM for bond {bond.isin} at dirty price {target_dirty_price}")

    y = max(low + Decimal("0.001"), min(high - Decimal("0.001"), bond.coupon_rate if bond.coupon_rate > _ZERO else Decimal("0.07")))
    eff_tol = tol * min(_ONE, target_dirty_price / _HUNDRED)

    for _ in range(max_iter):
        val, deriv = f_and_df(y)
        if abs(val) <= eff_tol:
            return y
        if val > _ZERO:
            low = max(low, y)
        else:
            high = min(high, y)

        # Safeguarded Newton step
        if deriv != _ZERO:
            cand = y - (val / deriv)
            if low < cand < high:
                if abs(cand - y) <= tol:
                    return cand
                y = cand
                continue
        y = (low + high) / Decimal("2")

    return (low + high) / Decimal("2")


def price_from_curve_exact(
    bond: BondSpec,
    settlement_date: date,
    curve: YieldCurve,
    z_spread_bps: Decimal = _ZERO,
) -> tuple[Decimal, Decimal, Decimal, tuple[CashFlow, ...]]:
    """Discount scheduled cash flows against a zero curve + Z-spread."""
    fwd_fn = curve.forward_rate if bond.coupon_type == CouponType.FLOATING else None
    schedule = build_cash_flow_schedule(bond, forward_rate_fn=fwd_fn)
    flows = _buyer_cash_flows(bond, settlement_date, schedule)
    accrued = compute_accrued_interest(bond, settlement_date, schedule)

    dirty = _ZERO
    for t, amt, _ in flows:
        df = curve.discount_factor_at_time(t, spread_bps=z_spread_bps)
        dirty += amt * df

    return dirty, dirty - accrued, accrued, schedule


def solve_z_spread_exact(
    bond: BondSpec,
    settlement_date: date,
    curve: YieldCurve,
    target_dirty_price: Decimal,
    tol: Decimal = Decimal("1e-9"),
) -> Decimal:
    """Solve constant Z-spread (in basis points) over the benchmark curve."""
    schedule = build_cash_flow_schedule(bond, forward_rate_fn=curve.forward_rate if bond.coupon_type == CouponType.FLOATING else None)
    if not _buyer_cash_flows(bond, settlement_date, schedule):
        return _ZERO

    low = Decimal("-1000")
    high = Decimal("5000")

    while price_from_curve_exact(bond, settlement_date, curve, z_spread_bps=low)[0] < target_dirty_price and low > Decimal("-5000"):
        low -= Decimal("1000")
    while price_from_curve_exact(bond, settlement_date, curve, z_spread_bps=high)[0] > target_dirty_price and high < Decimal("50000"):
        high *= Decimal("2")

    for _ in range(100):
        mid = (low + high) / Decimal("2")
        p_mid, _, _, _ = price_from_curve_exact(bond, settlement_date, curve, z_spread_bps=mid)
        diff = p_mid - target_dirty_price
        if abs(diff) <= tol:
            return mid
        if diff > _ZERO:
            low = mid
        else:
            high = mid
    return (low + high) / Decimal("2")


def _price_embedded_options_lattice(
    bond: BondSpec,
    settlement_date: date,
    base_ytm: float,
    schedule: tuple[CashFlow, ...],
    straight_dirty: Decimal,
    steps: int = 64,
    sigma: float = 0.012,
) -> Decimal:
    """Deterministic short-rate binomial tree enforcing callable/puttable boundary constraints."""
    if not bond.embedded_options:
        return straight_dirty

    maturity_t = float(_time_to_payment(settlement_date, bond.maturity_date, bond.day_count))
    if maturity_t <= 0.0:
        return _ZERO

    dt = maturity_t / steps
    freq = max(1, bond.frequency.value if bond.frequency != Frequency.ZERO else 2)
    r_cont = freq * math.log1p(max(-0.99, base_ytm / freq))

    # Map cash flows onto nearest discrete lattice step > 0
    cf_by_step: dict[int, float] = {}
    for t_dec, amt_dec, _ in _buyer_cash_flows(bond, settlement_date, schedule):
        t_val = float(t_dec)
        idx = min(steps, max(1, round(t_val / dt)))
        cf_by_step[idx] = cf_by_step.get(idx, 0.0) + float(amt_dec)

    # Map call/put options active on or after settlement
    calls_by_step: dict[int, float] = {}
    puts_by_step: dict[int, float] = {}
    scale = float(bond.face_value) / 100.0
    for opt in bond.embedded_options:
        if opt.exercise_date <= settlement_date:
            continue
        t_opt = float(_time_to_payment(settlement_date, opt.exercise_date, bond.day_count))
        idx = min(steps - 1, max(1, round(t_opt / dt)))
        strike_dirty = float(opt.strike_price) * scale + float(compute_accrued_interest(bond, opt.exercise_date, schedule))
        if opt.option_type == "CALL":
            calls_by_step[idx] = min(calls_by_step.get(idx, float("inf")), strike_dirty)
        else:
            puts_by_step[idx] = max(puts_by_step.get(idx, 0.0), strike_dirty)

    def _run_lattice(apply_options: bool) -> float:
        values = [cf_by_step.get(steps, 0.0)] * (steps + 1)
        for step in range(steps - 1, -1, -1):
            new_values = [0.0] * (step + 1)
            cash_here = cf_by_step.get(step, 0.0)
            for j in range(step + 1):
                exponent = (2 * j - step) * sigma * math.sqrt(dt)
                r_node = max(
                    -0.05,
                    r_cont * math.exp(exponent) if r_cont > 0 else r_cont + (2 * j - step) * sigma * math.sqrt(dt),
                )
                disc = math.exp(-r_node * dt)
                cont_val = 0.5 * (values[j] + values[j + 1]) * disc

                if apply_options:
                    if step in calls_by_step:
                        cont_val = min(cont_val, calls_by_step[step])
                    if step in puts_by_step:
                        cont_val = max(cont_val, puts_by_step[step])

                new_values[j] = cont_val + cash_here
            values = new_values
        return values[0]

    straight_lattice = _run_lattice(apply_options=False)
    option_lattice = _run_lattice(apply_options=True)
    option_spread_value = Decimal(f"{(straight_lattice - option_lattice):.10f}")
    return max(_ZERO, straight_dirty - option_spread_value)


def price_bond_full(
    bond: BondSpec,
    settlement_date: date,
    *,
    ytm: Optional[Decimal] = None,
    curve: Optional[YieldCurve] = None,
    market_dirty_price: Optional[Decimal] = None,
) -> PricingResult:
    """Full end-to-end pricing, sensitivity analytics, Z-spread, and option valuation."""
    fwd_fn = curve.forward_rate if (curve is not None and bond.coupon_type == CouponType.FLOATING) else None
    schedule = build_cash_flow_schedule(bond, forward_rate_fn=fwd_fn)

    if market_dirty_price is not None:
        resolved_ytm = solve_ytm_exact(bond, settlement_date, market_dirty_price, schedule=schedule)
    elif ytm is not None:
        resolved_ytm = ytm
    elif curve is not None:
        curve_dirty, _, _, _ = price_from_curve_exact(bond, settlement_date, curve)
        resolved_ytm = solve_ytm_exact(bond, settlement_date, curve_dirty, schedule=schedule)
    else:
        resolved_ytm = bond.coupon_rate if bond.coupon_rate > _ZERO else Decimal("0.07")

    dirty, clean, accrued, mac_dur, mod_dur, convexity = price_from_yield_exact(
        bond, settlement_date, resolved_ytm, schedule=schedule, curve=curve
    )

    # DV01 computed via central 1bp finite difference (with one-sided fallback near -freq boundary)
    bp = Decimal("0.0001")
    freq = Decimal(max(1, bond.frequency.value if bond.frequency != Frequency.ZERO else 2))
    p_up, _, _, _, _, _ = price_from_yield_exact(bond, settlement_date, resolved_ytm + bp, schedule=schedule, curve=curve)
    if _ONE + ((resolved_ytm - bp) / freq) > Decimal("1e-6"):
        p_dn, _, _, _, _, _ = price_from_yield_exact(bond, settlement_date, resolved_ytm - bp, schedule=schedule, curve=curve)
        dv01 = (p_dn - p_up) / Decimal("2")
    else:
        dv01 = dirty - p_up

    z_spread: Optional[Decimal] = None
    if curve is not None:
        z_spread = solve_z_spread_exact(bond, settlement_date, curve, dirty)

    oas_price: Optional[Decimal] = None
    option_val = _ZERO
    if bond.embedded_options:
        oas_price = _price_embedded_options_lattice(bond, settlement_date, float(resolved_ytm), schedule, dirty)
        option_val = dirty - oas_price

    return PricingResult(
        isin=bond.isin,
        settlement_date=settlement_date,
        dirty_price=dirty,
        clean_price=clean,
        accrued_interest=accrued,
        ytm=resolved_ytm,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01=dv01,
        z_spread_bps=z_spread,
        option_adjusted_price=oas_price,
        option_value=option_val,
        cash_flows=schedule,
    )
