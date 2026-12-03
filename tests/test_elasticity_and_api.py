"""Price elasticity of demand invariants and live HTTP REST API integration tests."""

from __future__ import annotations

import json
import threading
import unittest
from datetime import date
from decimal import Decimal
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.engine.pricer import solve_ytm_exact
from src.engine.schedule import build_cash_flow_schedule
from src.engine.types import BondSpec, DayCountConvention, Frequency
from src.market.elasticity import DemandElasticityModel
from src.server import BondPricingHandler


class TestElasticityAndAPI(unittest.TestCase):
    def test_elasticity_monotonicity_and_clearing_bounds(self) -> None:
        settlement = date(2026, 12, 7)
        bond = BondSpec(
            isin="ELAST_001",
            issue_date=date(2024, 1, 15),
            maturity_date=date(2031, 1, 15),
            coupon_rate=Decimal("0.0825"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            issue_size_units=1_000_000,
        )
        sched = build_cash_flow_schedule(bond)
        model = DemandElasticityModel.default_indian_institutional(reference_price=100.0, issue_size_units=1_000_000)

        report = model.analyze_market_clearing(
            issue_size_units=bond.issue_size_units,
            price_to_yield_fn=lambda p: solve_ytm_exact(bond, settlement, Decimal(f"{p:.8f}"), schedule=sched),
            reference_price=100.0,
        )

        # Law of demand: strictly decreasing demand as price rises; strictly negative elasticity
        samples = report.curve_samples
        for i in range(len(samples) - 1):
            self.assertGreater(samples[i].total_demand_units, samples[i + 1].total_demand_units)
            self.assertGreater(samples[i].yield_pct, samples[i + 1].yield_pct)
            self.assertLess(samples[i].point_price_elasticity, 0.0)
            self.assertGreater(samples[i].yield_elasticity, 0.0)

        # Allocation ceiling invariant
        self.assertGreaterEqual(report.allocated_units, 0.0)
        self.assertLessEqual(report.allocated_units, float(bond.issue_size_units))
        self.assertLess(report.point_price_elasticity_at_clearing, 0.0)

        # Adverse demand shock (0.7x) must lower clearing price
        stressed = model.analyze_market_clearing(
            issue_size_units=bond.issue_size_units,
            price_to_yield_fn=lambda p: solve_ytm_exact(bond, settlement, Decimal(f"{p:.8f}"), schedule=sched),
            reference_price=100.0,
            stress_multiplier=0.70,
        )
        self.assertLess(stressed.clearing_price, report.clearing_price)
        self.assertGreater(stressed.clearing_yield_pct, report.clearing_yield_pct)

    def test_http_api_end_to_end(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), BondPricingHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            with urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "healthy")

            with urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("Yubi 3D Fixed-Income Pricing", html)
                self.assertIn("surface3d", html)

            req = Request(
                f"http://127.0.0.1:{port}/api/price",
                data=json.dumps(
                    {
                        "settlement_date": "2026-12-07",
                        "market_ytm": "0.0750",
                        "bond": {
                            "isin": "API_TEST_01",
                            "issue_date": "2024-06-15",
                            "maturity_date": "2030-06-15",
                            "coupon_rate": "0.0800",
                            "frequency": 2,
                            "day_count": "ACT/365F",
                        },
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertGreater(body["pricing"]["dirty_price"], 100.0)
                self.assertLess(body["market_clearing"]["point_price_elasticity_at_clearing"], 0.0)
                self.assertEqual(len(body["shock_ladder"]), 9)
                self.assertEqual(len(body["yield_curve"]), 11)
                self.assertEqual(len(body["cohorts"]), 4)
                self.assertAlmostEqual(sum(c["share_pct"] for c in body["cohorts"]), 100.0, delta=0.2)
                self.assertTrue(all(inv["passed"] for inv in body["invariants"]))
                pv_sum = sum(cf["pv"] for cf in body["pricing"]["cash_flows"])
                self.assertAlmostEqual(pv_sum, body["pricing"]["dirty_price"], delta=1e-3)

            with urlopen(f"http://127.0.0.1:{port}/api/portfolio", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                pf = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(pf["portfolio"]), 6)

            # Invalid maturity <= issue_date must cleanly return HTTP 400
            bad_req = Request(
                f"http://127.0.0.1:{port}/api/price",
                data=json.dumps(
                    {
                        "settlement_date": "2026-12-07",
                        "bond": {
                            "isin": "BAD_BOND",
                            "issue_date": "2030-06-15",
                            "maturity_date": "2024-06-15",
                        },
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx:
                urlopen(bad_req, timeout=5)
            self.assertEqual(ctx.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
