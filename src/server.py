"""Zero-dependency HTTP REST API & interactive web UI server for the bond pricing engine."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from src.cli import run_benchmark
from src.engine.calendar import get_calendar
from src.engine.daycount import year_fraction
from src.engine.pricer import price_bond_full, price_from_yield_exact, solve_ytm_exact
from src.engine.schedule import is_ex_dividend_coupon
from src.engine.serializer import (
    bond_spec_from_dict,
    clearing_report_to_dict,
    pricing_result_to_dict,
)
from src.engine.types import CouponType, DayCountConvention, Frequency
from src.market.elasticity import DemandElasticityModel
from src.market.yield_curve import default_indian_gsec_curve

ROOT_DIR = Path(__file__).resolve().parent.parent
UI_HTML_PATH = Path(__file__).resolve().parent / "ui" / "index.html"
SAMPLE_DATA_PATH = ROOT_DIR / "data" / "sample_bonds.json"


def _build_deep_analytics(
    spec: Any,
    settlement: date,
    curve: Any,
    stress_mult: float,
    mkt_ytm: Decimal | None = None,
    mkt_price: Decimal | None = None,
) -> dict[str, Any]:
    """Compute full pricing, PV attribution, shock ladder, curve, cohorts, and live invariants."""
    result = price_bond_full(spec, settlement, ytm=mkt_ytm, curve=curve, market_dirty_price=mkt_price)
    res_dict = pricing_result_to_dict(result)

    # Enrich each cash flow with exact time-to-pay, PV, and PV share %
    freq = Decimal(max(1, spec.frequency.value if spec.frequency != Frequency.ZERO else 2))
    periodic = Decimal("1") + (result.ytm / freq)
    dirty_f = float(result.dirty_price)
    cal = get_calendar(spec.calendar_id)
    for cf_obj, cf_dict in zip(result.cash_flows, res_dict["cash_flows"]):
        is_future = cf_obj.payment_date > settlement
        ex_div = is_ex_dividend_coupon(spec, settlement, cf_obj)
        amt = cf_obj.principal_amount if ex_div else cf_obj.total_amount
        if is_future and amt > Decimal("0") and periodic > Decimal("0"):
            disc_basis = (
                spec.day_count
                if spec.day_count in (DayCountConvention.ACT_360, DayCountConvention.ACT_365F, DayCountConvention.ACT_ACT_ISDA)
                else DayCountConvention.ACT_365F
            )
            t_yrs = year_fraction(settlement, cf_obj.payment_date, disc_basis)
            pv = float(amt * (periodic ** (-(freq * t_yrs))))
            cf_dict["years_to_pay"] = round(float(t_yrs), 4)
            cf_dict["pv"] = round(pv, 6)
            cf_dict["pv_share_pct"] = round((pv / dirty_f) * 100.0, 3) if dirty_f > 0 else 0.0
        else:
            cf_dict["years_to_pay"] = 0.0
            cf_dict["pv"] = 0.0
            cf_dict["pv_share_pct"] = 0.0
        cf_dict["is_ex_dividend"] = ex_div
        cf_dict["is_business_day"] = cal.is_business_day(cf_obj.payment_date)
        cf_dict["status"] = "SETTLED" if not is_future else ("EX_DIV" if ex_div else "ACTIVE")

    # Shock ladder across parallel yield shifts
    shock_ladder = []
    base_dirty = float(result.dirty_price)
    base_mod_dur = float(result.modified_duration)
    base_conv = float(result.convexity)
    for bps in (-200, -100, -50, -25, 0, 25, 50, 100, 200):
        dy = Decimal(bps) / Decimal("10000")
        y_s = result.ytm + dy
        if Decimal("1") + (y_s / freq) <= Decimal("1e-4"):
            continue
        d_s, c_s, _, _, md_s, cv_s = price_from_yield_exact(
            spec, settlement, y_s, schedule=result.cash_flows, curve=curve
        )
        d_f = float(d_s)
        dy_f = float(dy)
        taylor_pct = (-base_mod_dur * dy_f + 0.5 * base_conv * (dy_f ** 2)) * 100.0
        actual_pct = ((d_f - base_dirty) / base_dirty * 100.0) if base_dirty > 0 else 0.0
        shock_ladder.append(
            {
                "shock_bps": bps,
                "ytm_pct": round(float(y_s) * 100.0, 4),
                "dirty_price": round(d_f, 4),
                "clean_price": round(float(c_s), 4),
                "actual_pnl_pct": round(actual_pct, 4),
                "taylor_2nd_pct": round(taylor_pct, 4),
                "mod_duration": round(float(md_s), 4),
                "convexity": round(float(cv_s), 4),
            }
        )

    # Yield curve profile
    curve_profile = []
    for tenor in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0):
        t_dec = Decimal(str(tenor))
        zr = float(curve.zero_rate(t_dec)) * 100.0
        df1 = float(curve.discount_factor_at_time(t_dec))
        df2 = float(curve.discount_factor_at_time(t_dec + Decimal("1")))
        fwd_1y = ((df1 / df2) - 1.0) * 100.0 if df2 > 0 else zr
        curve_profile.append(
            {"tenor_years": tenor, "zero_rate_pct": round(zr, 4), "forward_1y_pct": round(fwd_1y, 4)}
        )

    # Demand elasticity & per-cohort breakdown
    ref_p = max(1.0, float(result.dirty_price))
    elasticity_model = DemandElasticityModel.default_indian_institutional(
        reference_price=ref_p,
        issue_size_units=spec.issue_size_units,
    )
    clearing = elasticity_model.analyze_market_clearing(
        issue_size_units=spec.issue_size_units,
        price_to_yield_fn=lambda p: solve_ytm_exact(
            spec, settlement, Decimal(f"{p:.8f}"), schedule=result.cash_flows
        ),
        reference_price=ref_p,
        stress_multiplier=stress_mult,
    )
    clearing_dict = clearing_report_to_dict(clearing)

    tot_clear_q = max(1e-9, clearing.total_demand_at_clearing)
    cohorts = []
    for c in elasticity_model.cohorts:
        q_c = c.demand_at_price(clearing.clearing_price, stress_multiplier=stress_mult)
        cohorts.append(
            {
                "name": c.name,
                "elasticity": c.price_elasticity,
                "reservation_price": round(c.reservation_price, 4),
                "base_demand_units": round(c.base_demand_units, 0),
                "demand_at_clearing": round(q_c, 0),
                "share_pct": round((q_c / tot_clear_q) * 100.0, 2),
                "allocated_est": round(min(float(spec.issue_size_units), clearing.total_demand_at_clearing) * (q_c / tot_clear_q), 0),
            }
        )

    # Live invariant verification on the current valuation
    acct_err = abs(float((result.clean_price + result.accrued_interest) - result.dirty_price))
    principal_sum = sum(cf.principal_amount for cf in result.cash_flows)
    prices_desc = [row["dirty_price"] for row in shock_ladder]
    mono_ok = all(prices_desc[i] > prices_desc[i + 1] for i in range(len(prices_desc) - 1)) if len(prices_desc) > 1 else True
    demand_q = [pt.total_demand_units for pt in clearing.curve_samples]
    demand_mono_ok = all(demand_q[i] >= demand_q[i + 1] for i in range(len(demand_q) - 1))
    option_ok = True
    if result.option_adjusted_price is not None:
        has_call = any(o.option_type == "CALL" for o in spec.embedded_options)
        has_put = any(o.option_type == "PUT" for o in spec.embedded_options)
        if has_call and not has_put:
            option_ok = result.option_adjusted_price <= result.dirty_price
        elif has_put and not has_call:
            option_ok = result.option_adjusted_price >= result.dirty_price

    invariants = [
        {"name": "Accounting Identity (Clean + Accrued = Dirty)", "value": f"err = {acct_err:.2e}", "passed": acct_err < 1e-12},
        {"name": "Principal Conservation (Sum = Face Value)", "value": f"{float(principal_sum):.2f} / {float(spec.face_value):.2f}", "passed": principal_sum == spec.face_value},
        {"name": "Yield-Price Strict Monotonicity (dP/dy < 0)", "value": f"{len(shock_ladder)} shock points", "passed": mono_ok},
        {"name": "Positive Option-Free Convexity", "value": f"C = {float(result.convexity):.3f}", "passed": float(result.convexity) >= 0.0},
        {"name": "Option Boundary Dominance", "value": "OAS Bound" if result.option_adjusted_price is not None else "Option-Free", "passed": option_ok},
        {"name": "Demand Law Monotonicity (dQ/dP <= 0)", "value": f"eps = {clearing.point_price_elasticity_at_clearing:.2f}", "passed": demand_mono_ok and clearing.allocated_units <= spec.issue_size_units},
    ]

    return {
        "pricing": res_dict,
        "market_clearing": clearing_dict,
        "shock_ladder": shock_ladder,
        "yield_curve": curve_profile,
        "cohorts": cohorts,
        "invariants": invariants,
    }


class BondPricingHandler(BaseHTTPRequestHandler):
    """Thread-safe REST handler for interactive bond valuation, elasticity, and benchmarking."""

    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep console clean during automated probes

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 2_000_000:
            raise ValueError("Invalid request body size")
        raw = self.rfile.read(length)

        def _reject_nonfinite(constant: str) -> Any:
            raise ValueError(f"Non-finite JSON constant rejected: {constant}")

        parsed = json.loads(raw.decode("utf-8"), parse_constant=_reject_nonfinite)
        if not isinstance(parsed, dict):
            raise ValueError("Request body must be a JSON object")
        return parsed

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/index.html"):
            self._send_html(UI_HTML_PATH.read_text(encoding="utf-8"))
            return
        if self.path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "healthy", "engine": "yubi-bond-pricing-engine"})
            return
        if self.path == "/api/sample":
            payload = json.loads(SAMPLE_DATA_PATH.read_text(encoding="utf-8"))
            self._send_json(HTTPStatus.OK, payload)
            return
        if self.path == "/api/portfolio":
            payload = json.loads(SAMPLE_DATA_PATH.read_text(encoding="utf-8"))
            settlement = date.fromisoformat(payload["settlement_date"])
            curve = default_indian_gsec_curve(settlement)
            rows = []
            for idx, raw_bond in enumerate(payload["bonds"]):
                spec = bond_spec_from_dict(raw_bond)
                mkt_ytm = Decimal(str(raw_bond["market_ytm"])) if raw_bond.get("market_ytm") else None
                res = price_bond_full(spec, settlement, ytm=mkt_ytm, curve=curve)
                el = DemandElasticityModel.default_indian_institutional(
                    reference_price=max(1.0, float(res.dirty_price)),
                    issue_size_units=spec.issue_size_units,
                )
                clr = el.analyze_market_clearing(
                    issue_size_units=spec.issue_size_units,
                    price_to_yield_fn=lambda p, s=spec, sch=res.cash_flows: solve_ytm_exact(s, settlement, Decimal(f"{p:.8f}"), schedule=sch),
                    reference_price=max(1.0, float(res.dirty_price)),
                )
                rows.append(
                    {
                        "preset_index": idx,
                        "isin": spec.isin,
                        "name": raw_bond.get("name", spec.isin),
                        "coupon_type": spec.coupon_type.value,
                        "day_count": spec.day_count.value,
                        "frequency": spec.frequency.value,
                        "dirty_price": round(float(res.dirty_price), 4),
                        "clean_price": round(float(res.clean_price), 4),
                        "ytm_pct": round(float(res.ytm) * 100.0, 3),
                        "mod_duration": round(float(res.modified_duration), 3),
                        "convexity": round(float(res.convexity), 2),
                        "dv01": round(float(res.dv01), 4),
                        "z_spread_bps": round(float(res.z_spread_bps), 2) if res.z_spread_bps is not None else None,
                        "oas_price": round(float(res.option_adjusted_price), 4) if res.option_adjusted_price is not None else None,
                        "clearing_price": round(clr.clearing_price, 3),
                        "elasticity": round(clr.point_price_elasticity_at_clearing, 3),
                        "periods": len(res.cash_flows),
                    }
                )
            self._send_json(HTTPStatus.OK, {"settlement_date": settlement.isoformat(), "portfolio": rows})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {self.path}"})

    def do_POST(self) -> None:
        try:
            payload = self._read_json_body()
            if self.path == "/api/price":
                settlement = date.fromisoformat(payload.get("settlement_date", "2026-12-07"))
                spec = bond_spec_from_dict(payload["bond"])
                curve_shift = Decimal(str(payload.get("curve_shift_bps", "0")))
                curve = default_indian_gsec_curve(settlement).parallel_shift(curve_shift)

                mkt_ytm = (
                    Decimal(str(payload["market_ytm"]))
                    if payload.get("market_ytm") not in (None, "")
                    else None
                )
                mkt_price = (
                    Decimal(str(payload["market_dirty_price"]))
                    if payload.get("market_dirty_price") not in (None, "")
                    else None
                )
                stress_mult = float(payload.get("demand_stress_multiplier", 1.0))

                analytics = _build_deep_analytics(
                    spec,
                    settlement,
                    curve,
                    stress_mult,
                    mkt_ytm=mkt_ytm,
                    mkt_price=mkt_price,
                )
                self._send_json(HTTPStatus.OK, analytics)
                return

            if self.path == "/api/benchmark":
                count = int(payload.get("count", 10_000))
                if count < 100 or count > 200_000:
                    raise ValueError("Benchmark count must be between 100 and 200,000")
                metrics = run_benchmark(count=count)
                self._send_json(HTTPStatus.OK, metrics)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {self.path}"})
        except (ValueError, KeyError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def serve_forever(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), BondPricingHandler)
    print(f"Yubi Bond Pricing Workstation running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()
