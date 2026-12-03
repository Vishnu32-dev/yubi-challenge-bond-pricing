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
from src.engine.pricer import price_bond_full, solve_ytm_exact
from src.engine.serializer import (
    bond_spec_from_dict,
    clearing_report_to_dict,
    pricing_result_to_dict,
)
from src.market.elasticity import DemandElasticityModel
from src.market.yield_curve import default_indian_gsec_curve

ROOT_DIR = Path(__file__).resolve().parent.parent
UI_HTML_PATH = Path(__file__).resolve().parent / "ui" / "index.html"
SAMPLE_DATA_PATH = ROOT_DIR / "data" / "sample_bonds.json"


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

                result = price_bond_full(
                    spec,
                    settlement,
                    ytm=mkt_ytm,
                    curve=curve,
                    market_dirty_price=mkt_price,
                )
                res_dict = pricing_result_to_dict(result)

                elasticity_model = DemandElasticityModel.default_indian_institutional(
                    reference_price=float(result.dirty_price),
                    issue_size_units=spec.issue_size_units,
                )
                clearing = elasticity_model.analyze_market_clearing(
                    issue_size_units=spec.issue_size_units,
                    price_to_yield_fn=lambda p: solve_ytm_exact(
                        spec, settlement, Decimal(f"{p:.8f}"), schedule=result.cash_flows
                    ),
                    reference_price=float(result.dirty_price),
                    stress_multiplier=stress_mult,
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "pricing": res_dict,
                        "market_clearing": clearing_report_to_dict(clearing),
                    },
                )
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
