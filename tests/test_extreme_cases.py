"""Extreme financial, numerical, calendar, and API edge-case stress tests."""

from __future__ import annotations

import json
import threading
import unittest
import warnings
from datetime import date
from decimal import Decimal
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from src.engine.batch_pricer import (
    compile_batch_matrix,
    price_batch_vectorized,
    solve_ytm_batch_vectorized,
)
from src.engine.daycount import year_fraction
from src.engine.pricer import (
    price_bond_full,
    price_from_curve_exact,
    solve_z_spread_exact,
)
from src.engine.schedule import build_cash_flow_schedule
from src.engine.serializer import bond_spec_from_dict, yield_curve_from_payload
from src.engine.types import (
    BondSpec,
    BusinessDayConvention,
    CouponType,
    DayCountConvention,
    EmbeddedOption,
    Frequency,
    StubType,
)
from src.market.yield_curve import default_indian_gsec_curve
from src.server import BondPricingHandler


class TestExtremeCases(unittest.TestCase):
    def test_one_day_overnight_bond_and_ytm_roundtrip(self) -> None:
        bond = BondSpec(
            isin="EXTREME_1DAY",
            issue_date=date(2026, 12, 7),
            maturity_date=date(2026, 12, 8),
            coupon_rate=Decimal("0.0700"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            bdc=BusinessDayConvention.UNADJUSTED,
            calendar_id="NONE",
        )
        res = price_bond_full(bond, date(2026, 12, 7), ytm=Decimal("0.0850"))
        self.assertGreater(res.dirty_price, Decimal("99.9"))
        res_round = price_bond_full(bond, date(2026, 12, 7), market_dirty_price=res.dirty_price)
        self.assertLess(abs(res_round.ytm - Decimal("0.0850")), Decimal("1e-8"))

    def test_50_year_monthly_bond_600_periods_simd_parity(self) -> None:
        settlement = date(2026, 12, 7)
        bond = BondSpec(
            isin="EXTREME_50Y_MONTHLY",
            issue_date=date(2026, 1, 15),
            maturity_date=date(2076, 1, 15),
            coupon_rate=Decimal("0.0825"),
            frequency=Frequency.MONTHLY,
            day_count=DayCountConvention.ACT_ACT_ICMA,
        )
        sched = build_cash_flow_schedule(bond)
        self.assertEqual(len(sched), 600)

        ytm = Decimal("0.0790")
        exact = price_bond_full(bond, settlement, ytm=ytm)
        mat = compile_batch_matrix([bond], settlement)
        batch = price_batch_vectorized(mat, np.array([float(ytm)]))
        self.assertLess(abs(float(exact.dirty_price) - float(batch.dirty_prices[0])), 1e-8)

        solved = solve_ytm_batch_vectorized(mat, batch.dirty_prices)
        self.assertLess(abs(float(solved[0]) - float(ytm)), 1e-9)

    def test_century_non_leap_2100_act_act_isda(self) -> None:
        # 2099 (365) + 2100 (non-leap century: 365!) + 2101 -> exactly 2.0 years on same date
        dcf = year_fraction(date(2099, 6, 15), date(2101, 6, 15), DayCountConvention.ACT_ACT_ISDA)
        self.assertEqual(dcf, Decimal("2"))

        # 2023 (365) + 2024 (leap: 366) -> exactly 2.0 years on same date
        dcf_leap = year_fraction(date(2023, 6, 15), date(2025, 6, 15), DayCountConvention.ACT_ACT_ISDA)
        self.assertEqual(dcf_leap, Decimal("2"))

    def test_long_front_and_long_back_stubs_icma_rule_251(self) -> None:
        bond_front = BondSpec(
            isin="EXTREME_LONG_FRONT",
            issue_date=date(2025, 4, 1),
            maturity_date=date(2027, 12, 15),
            coupon_rate=Decimal("0.0800"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            stub_type=StubType.LONG_FRONT,
            bdc=BusinessDayConvention.UNADJUSTED,
            calendar_id="NONE",
        )
        sched_f = build_cash_flow_schedule(bond_front)
        self.assertTrue(sched_f[0].is_stub)
        # 8.5 months > 6 months -> DCF must exceed 0.5 and be < 1.0
        self.assertGreater(sched_f[0].day_count_fraction, Decimal("0.5"))
        self.assertLess(sched_f[0].day_count_fraction, Decimal("1.0"))

        bond_back = BondSpec(
            isin="EXTREME_LONG_BACK",
            issue_date=date(2025, 6, 15),
            maturity_date=date(2028, 2, 29),
            coupon_rate=Decimal("0.0800"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            stub_type=StubType.LONG_BACK,
            bdc=BusinessDayConvention.UNADJUSTED,
            calendar_id="NONE",
        )
        sched_b = build_cash_flow_schedule(bond_back)
        self.assertTrue(sched_b[-1].is_stub)
        self.assertGreater(sched_b[-1].day_count_fraction, Decimal("0.5"))
        self.assertLess(sched_b[-1].day_count_fraction, Decimal("1.0"))

    def test_matured_and_when_issued_settlement_no_warnings(self) -> None:
        bond = BondSpec(
            isin="EXTREME_LIFECYCLE",
            issue_date=date(2026, 6, 15),
            maturity_date=date(2028, 6, 15),
            coupon_rate=Decimal("0.0750"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
        )
        # When-issued (before issue_date)
        res_wi = price_bond_full(bond, date(2026, 1, 10), ytm=Decimal("0.0750"))
        self.assertEqual(res_wi.accrued_interest, Decimal("0"))
        self.assertGreater(res_wi.dirty_price, Decimal("0"))

        # Matured bond (on and after maturity_date) -> zero price, zero warnings in batch solver
        res_mat = price_bond_full(bond, date(2028, 6, 15), ytm=Decimal("0.0750"))
        self.assertEqual(res_mat.dirty_price, Decimal("0"))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mat = compile_batch_matrix([bond], date(2029, 1, 1))
            out = price_batch_vectorized(mat, np.array([0.075]))
            solved = solve_ytm_batch_vectorized(mat, out.dirty_prices)
            self.assertEqual(float(out.dirty_prices[0]), 0.0)
            self.assertEqual(float(solved[0]), 0.0)
            self.assertEqual(len(caught), 0, f"Unexpected warnings: {[str(w.message) for w in caught]}")

    def test_extreme_yield_boundaries_and_distressed_z_spread(self) -> None:
        settlement = date(2026, 12, 7)
        curve = default_indian_gsec_curve(settlement)
        bond = BondSpec(
            isin="EXTREME_YIELDS",
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            coupon_rate=Decimal("0.1000"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
        )
        # Near -freq boundary (-1.95 for semi-annual) and extreme distressed (+1.50 = 150%)
        for extreme_y in [Decimal("-1.95"), Decimal("1.50")]:
            res = price_bond_full(bond, settlement, ytm=extreme_y)
            self.assertGreater(res.dirty_price, Decimal("0"))
            self.assertGreater(res.dv01, Decimal("0"))
            round_trip = price_bond_full(bond, settlement, market_dirty_price=res.dirty_price)
            self.assertLess(abs(round_trip.ytm - extreme_y), Decimal("1e-7"))

        # Distressed Z-spread (+12,000 bps = +120%)
        target_z = Decimal("12000")
        p_distressed, _, _, _ = price_from_curve_exact(bond, settlement, curve, z_spread_bps=target_z)
        solved_z = solve_z_spread_exact(bond, settlement, curve, p_distressed)
        self.assertLess(abs(solved_z - target_z), Decimal("1e-4"))

    def test_face_value_linear_scaling_and_frn_historical_resets(self) -> None:
        settlement = date(2026, 12, 7)
        curve = default_indian_gsec_curve(settlement)
        small = BondSpec(
            isin="SCALE_MICRO",
            issue_date=date(2025, 1, 15),
            maturity_date=date(2030, 1, 15),
            face_value=Decimal("0.01"),
            coupon_rate=Decimal("0.0700"),
            coupon_type=CouponType.FLOATING,
            spread_bps=Decimal("125"),
            frequency=Frequency.QUARTERLY,
            day_count=DayCountConvention.ACT_360,
        )
        large = BondSpec(
            isin="SCALE_INST",
            issue_date=small.issue_date,
            maturity_date=small.maturity_date,
            face_value=Decimal("1000000.00"),
            coupon_rate=small.coupon_rate,
            coupon_type=small.coupon_type,
            spread_bps=small.spread_bps,
            frequency=small.frequency,
            day_count=small.day_count,
        )
        r_small = price_bond_full(small, settlement, curve=curve)
        r_large = price_bond_full(large, settlement, curve=curve)
        self.assertLess(abs(r_large.dirty_price - (r_small.dirty_price * Decimal("100000000"))), Decimal("1e-10"))

    def test_collar_option_ordering_invariant(self) -> None:
        settlement = date(2026, 12, 7)
        base = dict(
            issue_date=date(2024, 6, 15),
            maturity_date=date(2032, 6, 15),
            coupon_rate=Decimal("0.0850"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            bdc=BusinessDayConvention.UNADJUSTED,
            calendar_id="NONE",
        )
        put_only = BondSpec(
            isin="PUT_ONLY",
            embedded_options=(EmbeddedOption("PUT", date(2028, 6, 15), Decimal("98.00")),),
            **base,
        )
        collar = BondSpec(
            isin="COLLAR",
            embedded_options=(
                EmbeddedOption("PUT", date(2028, 6, 15), Decimal("98.00")),
                EmbeddedOption("CALL", date(2029, 6, 15), Decimal("101.00")),
            ),
            **base,
        )
        r_put = price_bond_full(put_only, settlement, ytm=Decimal("0.0700"))
        r_collar = price_bond_full(collar, settlement, ytm=Decimal("0.0700"))
        self.assertLessEqual(r_collar.option_adjusted_price, r_put.option_adjusted_price)

    def test_api_rejects_nan_and_negative_demand_stress(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), BondPricingHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for bad_payload in [
                b'{"settlement_date":"2026-12-07","demand_stress_multiplier":NaN,"bond":{"isin":"X","issue_date":"2024-01-01","maturity_date":"2028-01-01"}}',
                json.dumps(
                    {
                        "settlement_date": "2026-12-07",
                        "demand_stress_multiplier": -0.5,
                        "bond": {"isin": "X", "issue_date": "2024-01-01", "maturity_date": "2028-01-01"},
                    }
                ).encode("utf-8"),
            ]:
                req = Request(
                    f"http://127.0.0.1:{port}/api/price",
                    data=bad_payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(req, timeout=5)
                self.assertEqual(ctx.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_unseen_custom_curve_and_string_frequency_parsing(self) -> None:
        settlement = date(2026, 12, 7)
        payload = {
            "settlement_date": "2026-12-07",
            "curve_name": "UNSEEN_STRESS_CURVE",
            "yield_curve": [
                {"tenor_years": "0.5", "zero_rate": "0.0950"},
                {"tenor_years": "5.0", "zero_rate": "0.1050"},
                {"tenor_years": "10.0", "zero_rate": "0.1120"},
            ],
            "bonds": [
                {
                    "isin": "UNSEEN_STR_FREQ",
                    "issue_date": "2026-01-15",
                    "maturity_date": "2031-01-15",
                    "coupon_rate": "0.1000",
                    "frequency": "QUARTERLY",
                    "day_count": "ACT/365F",
                }
            ],
        }
        curve = yield_curve_from_payload(payload, settlement)
        spec = bond_spec_from_dict(payload["bonds"][0])
        self.assertEqual(spec.frequency, Frequency.QUARTERLY)
        res = price_bond_full(spec, settlement, curve=curve)
        self.assertGreater(res.dirty_price, Decimal("95"))
        self.assertLess(abs(res.z_spread_bps), Decimal("1e-4"))


if __name__ == "__main__":
    unittest.main()
