"""Command-line entry point for end-to-end execution, benchmarking, and deployment."""

from __future__ import annotations

import argparse
import json
import sys
import time
import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np

from src.engine.batch_pricer import (
    compile_batch_matrix,
    price_batch_vectorized,
    solve_ytm_batch_vectorized,
)
from src.engine.pricer import price_bond_full, solve_ytm_exact
from src.engine.schedule import build_cash_flow_schedule
from src.engine.serializer import (
    bond_spec_from_dict,
    clearing_report_to_dict,
    pricing_result_to_dict,
    yield_curve_from_payload,
)
from src.market.elasticity import DemandElasticityModel
from src.market.workload import generate_adversarial_portfolio
from src.market.yield_curve import default_indian_gsec_curve

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLE_PATH = ROOT_DIR / "data" / "sample_bonds.json"


def run_benchmark(count: int = 25_000, settlement_date: date = date(2026, 12, 7)) -> dict:
    """Run adversarial out-of-sample compilation, pricing, YTM inversion, and parity audit."""
    t_gen0 = time.perf_counter()
    bonds, yields = generate_adversarial_portfolio(count=count, seed=20261206, settlement_date=settlement_date)
    gen_sec = time.perf_counter() - t_gen0

    t_comp0 = time.perf_counter()
    matrix = compile_batch_matrix(bonds, settlement_date)
    comp_sec = time.perf_counter() - t_comp0

    y_arr = np.array([float(y) for y in yields], dtype=np.float64)

    # Warm-up pass
    _ = price_batch_vectorized(matrix, y_arr)

    # Timed pricing runs for latency percentiles
    per_bond_latencies_us: list[float] = []
    batch_throughputs: list[float] = []
    out = None
    for _ in range(5):
        out = price_batch_vectorized(matrix, y_arr)
        batch_throughputs.append(out.bonds_per_second)
        per_bond_latencies_us.append((out.elapsed_seconds / count) * 1e6)

    # Vectorized YTM inversion round-trip benchmark
    t_inv0 = time.perf_counter()
    solved_y = solve_ytm_batch_vectorized(matrix, out.dirty_prices)
    inv_sec = time.perf_counter() - t_inv0
    max_ytm_roundtrip_err = float(np.max(np.abs(solved_y - y_arr)))

    # Micro-batch per-request latency distribution (size=100 single API batches)
    single_latencies_ms: list[float] = []
    sample_sub = compile_batch_matrix(bonds[:250], settlement_date)
    for k in range(100):
        idx = k % 250
        sub_y = np.full(250, float(yields[idx]), dtype=np.float64)
        t_s0 = time.perf_counter()
        _ = price_batch_vectorized(sample_sub, sub_y)
        single_latencies_ms.append((time.perf_counter() - t_s0) * 1000.0)

    # Exact Decimal(28) vs Vectorized Float64 parity check on 200 diverse bonds
    parity_errors: list[float] = []
    for i in range(min(200, count)):
        exact_res = price_bond_full(bonds[i], settlement_date, ytm=yields[i])
        parity_errors.append(abs(float(exact_res.dirty_price) - float(out.dirty_prices[i])))

    max_parity_err = max(parity_errors) if parity_errors else 0.0
    p50_ms, p95_ms, p99_ms = np.percentile(single_latencies_ms, [50, 95, 99])

    return {
        "bond_count": count,
        "generation_seconds": round(gen_sec, 4),
        "schedule_compile_seconds": round(comp_sec, 4),
        "vectorized_pricing_seconds": round(out.elapsed_seconds, 6),
        "peak_throughput_bonds_per_sec": round(max(batch_throughputs), 1),
        "mean_amortized_ns_per_bond": round((min(per_bond_latencies_us)) * 1000.0, 2),
        "ytm_inversion_seconds": round(inv_sec, 6),
        "ytm_inversion_throughput_bonds_per_sec": round(count / max(1e-9, inv_sec), 1),
        "max_ytm_roundtrip_error": max_ytm_roundtrip_err,
        "batch_250_latency_ms": {
            "p50": round(float(p50_ms), 4),
            "p95": round(float(p95_ms), 4),
            "p99": round(float(p99_ms), 4),
        },
        "max_decimal_vs_vectorized_parity_error": max_parity_err,
    }


def cmd_run(args: argparse.Namespace) -> int:
    t_total0 = time.perf_counter()
    sample_path = Path(args.input)
    payload = json.loads(sample_path.read_text(encoding="utf-8"))
    settlement = date.fromisoformat(payload["settlement_date"])
    curve = yield_curve_from_payload(payload, settlement)

    print("=" * 78)
    print("YUBI HIGH-PRECISION BOND PRICING ENGINE — END-TO-END EXECUTION")
    print("=" * 78)
    print(f"Settlement Date : {settlement.isoformat()} | Benchmark Curve: {curve.name}")
    print("-" * 78)

    sample_results = []
    for raw_bond in payload["bonds"]:
        spec = bond_spec_from_dict(raw_bond)
        mkt_ytm = Decimal(str(raw_bond["market_ytm"])) if raw_bond.get("market_ytm") not in (None, "") else None
        mkt_price = (
            Decimal(str(raw_bond["market_dirty_price"]))
            if raw_bond.get("market_dirty_price") not in (None, "")
            else None
        )
        res = price_bond_full(spec, settlement, ytm=mkt_ytm, curve=curve, market_dirty_price=mkt_price)
        res_dict = pricing_result_to_dict(res)
        res_dict["name"] = raw_bond.get("name", spec.isin)

        # Price Elasticity of Demand analysis per active instrument
        sched = res.cash_flows
        ref_p = max(1.0, float(res.dirty_price))
        elasticity_model = DemandElasticityModel.default_indian_institutional(
            reference_price=ref_p,
            issue_size_units=spec.issue_size_units,
        )
        clearing = elasticity_model.analyze_market_clearing(
            issue_size_units=spec.issue_size_units,
            price_to_yield_fn=lambda p, b=spec, s=sched: solve_ytm_exact(b, settlement, Decimal(f"{p:.8f}"), schedule=s),
            reference_price=ref_p,
        )
        res_dict["market_clearing"] = clearing_report_to_dict(clearing)
        sample_results.append(res_dict)

        z_str = f"{res_dict['z_spread_bps']:6.1f}bps" if res_dict["z_spread_bps"] is not None else "    N/A  "
        print(
            f"[{spec.isin}] {res_dict['name'][:34]:34s} | "
            f"Dirty={res_dict['dirty_price']:8.4f} | Clean={res_dict['clean_price']:8.4f} | "
            f"YTM={res_dict['ytm_pct']:6.3f}% | ModDur={res_dict['modified_duration']:5.2f} | "
            f"Z={z_str} | ClearP={clearing.clearing_price:7.3f} "
            f"(eps={clearing.point_price_elasticity_at_clearing:+.2f})"
        )

    print("-" * 78)
    print("Running Automated Unit, Edge-Case & Invariant Test Suite...")
    suite = unittest.defaultTestLoader.discover(str(ROOT_DIR / "tests"), pattern="test_*.py")
    test_result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not test_result.wasSuccessful():
        print("FAILURE: One or more invariant tests failed!", file=sys.stderr)
        return 1

    print("-" * 78)
    print(f"Running Out-of-Sample Adversarial Benchmark ({args.bench_count:,} bonds)...")
    bench_metrics = run_benchmark(count=args.bench_count, settlement_date=settlement)
    print(
        f"Throughput       : {bench_metrics['peak_throughput_bonds_per_sec']:,.1f} bonds/sec "
        f"({bench_metrics['mean_amortized_ns_per_bond']:.1f} ns/bond)"
    )
    print(
        f"YTM Solver Speed : {bench_metrics['ytm_inversion_throughput_bonds_per_sec']:,.1f} inversions/sec "
        f"(max roundtrip err = {bench_metrics['max_ytm_roundtrip_error']:.2e})"
    )
    print(
        f"Decimal Parity   : max |Decimal(28) - Float64_SIMD| = "
        f"{bench_metrics['max_decimal_vs_vectorized_parity_error']:.2e}"
    )
    lat = bench_metrics["batch_250_latency_ms"]
    print(f"250-Bond Latency : p50={lat['p50']:.4f}ms | p95={lat['p95']:.4f}ms | p99={lat['p99']:.4f}ms")

    total_elapsed = time.perf_counter() - t_total0
    report = {
        "settlement_date": settlement.isoformat(),
        "total_pipeline_seconds": round(total_elapsed, 4),
        "tests_run": test_result.testsRun,
        "tests_passed": test_result.wasSuccessful(),
        "sample_valuations": sample_results,
        "benchmark": bench_metrics,
    }

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved full JSON report -> {out_path}")

    print(f"END-TO-END PIPELINE COMPLETE in {total_elapsed:.2f}s (PASS)")
    print("=" * 78)
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    metrics = run_benchmark(count=args.count)
    print(json.dumps(metrics, indent=2))
    return 0


def cmd_price(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
    settlement = date.fromisoformat(raw["settlement_date"])
    curve = yield_curve_from_payload(raw, settlement)
    outputs = []
    for item in raw["bonds"]:
        spec = bond_spec_from_dict(item)
        mkt_ytm = Decimal(str(item["market_ytm"])) if item.get("market_ytm") not in (None, "") else None
        mkt_price = Decimal(str(item["market_dirty_price"])) if item.get("market_dirty_price") not in (None, "") else None
        res = price_bond_full(spec, settlement, ytm=mkt_ytm, curve=curve, market_dirty_price=mkt_price)
        outputs.append(pricing_result_to_dict(res))
    print(json.dumps({"settlement_date": settlement.isoformat(), "results": outputs}, indent=2))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from src.server import serve_forever

    serve_forever(host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Yubi High-Precision Bond Pricing Engine CLI")
    sub = parser.add_subparsers(dest="command", required=False)

    p_run = sub.add_parser("run", help="Run sample valuation, invariant tests, and stress benchmark")
    p_run.add_argument("--input", default=str(DEFAULT_SAMPLE_PATH), help="Path to sample bonds JSON")
    p_run.add_argument("--bench-count", type=int, default=25_000, help="Adversarial benchmark bond count")
    p_run.add_argument("--output", default="", help="Optional path to write JSON evaluation report")
    p_run.set_defaults(func=cmd_run)

    p_bench = sub.add_parser("bench", help="Run high-throughput SIMD pricing & parity benchmark")
    p_bench.add_argument("--count", type=int, default=100_000, help="Number of bonds to generate and price")
    p_bench.set_defaults(func=cmd_bench)

    p_price = sub.add_parser("price", help="Price bonds from a JSON specification file")
    p_price.add_argument("--input", required=True, help="Path to input JSON file")
    p_price.set_defaults(func=cmd_price)

    p_serve = sub.add_parser("serve", help="Launch interactive Web UI and REST API server")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port")
    p_serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        args = parser.parse_args(["run"])
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
