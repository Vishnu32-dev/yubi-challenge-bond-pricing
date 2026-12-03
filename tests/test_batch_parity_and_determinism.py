"""Dual-engine Decimal(28) vs SIMD Float64 parity, permutation, and concurrency determinism tests."""

from __future__ import annotations

import random
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np

from src.engine.batch_pricer import (
    compile_batch_matrix,
    price_batch_vectorized,
    solve_ytm_batch_vectorized,
)
from src.engine.pricer import price_bond_full
from src.market.workload import generate_adversarial_portfolio


class TestBatchParityAndDeterminism(unittest.TestCase):
    def setUp(self) -> None:
        self.settlement = date(2026, 12, 7)

    def test_decimal_vs_vectorized_simd_numerical_parity(self) -> None:
        bonds, yields = generate_adversarial_portfolio(count=300, seed=4242)
        matrix = compile_batch_matrix(bonds, self.settlement)
        y_arr = np.array([float(y) for y in yields], dtype=np.float64)
        out = price_batch_vectorized(matrix, y_arr)

        for i, (bond, ytm) in enumerate(zip(bonds, yields)):
            exact = price_bond_full(bond, self.settlement, ytm=ytm)
            self.assertLess(abs(float(exact.dirty_price) - float(out.dirty_prices[i])), 1e-8)
            self.assertLess(abs(float(exact.clean_price) - float(out.clean_prices[i])), 1e-8)
            self.assertLess(abs(float(exact.modified_duration) - float(out.mod_durations[i])), 1e-8)
            self.assertLess(abs(float(exact.convexity) - float(out.convexities[i])), 1e-7)
            self.assertLess(abs(float(exact.dv01) - float(out.dv01s[i])), 1e-9)

    def test_vectorized_ytm_inversion_accuracy(self) -> None:
        bonds, yields = generate_adversarial_portfolio(count=400, seed=777)
        matrix = compile_batch_matrix(bonds, self.settlement)
        y_arr = np.array([float(y) for y in yields], dtype=np.float64)
        out = price_batch_vectorized(matrix, y_arr)
        solved = solve_ytm_batch_vectorized(matrix, out.dirty_prices)
        max_err = float(np.max(np.abs(solved - y_arr)))
        self.assertLess(max_err, 1e-8)

    def test_permutation_and_multithreaded_determinism(self) -> None:
        bonds, yields = generate_adversarial_portfolio(count=150, seed=31415)
        pairs = list(zip(bonds, yields))
        mat_orig = compile_batch_matrix([b for b, _ in pairs], self.settlement)
        out_orig = price_batch_vectorized(mat_orig, np.array([float(y) for _, y in pairs]))
        orig_map = {isin: float(p) for isin, p in zip(mat_orig.isins, out_orig.dirty_prices)}

        rng = random.Random(2026)
        shuffled = pairs.copy()
        rng.shuffle(shuffled)
        mat_shuf = compile_batch_matrix([b for b, _ in shuffled], self.settlement)
        out_shuf = price_batch_vectorized(mat_shuf, np.array([float(y) for _, y in shuffled]))

        for isin, price in zip(mat_shuf.isins, out_shuf.dirty_prices):
            self.assertEqual(float(price), orig_map[isin])

        def worker(chunk_idx: int) -> dict[str, float]:
            m = compile_batch_matrix(bonds, self.settlement)
            o = price_batch_vectorized(m, np.array([float(y) for y in yields]))
            return {isin: float(p) for isin, p in zip(m.isins, o.dirty_prices)}

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(worker, range(4)))
        for res in results:
            self.assertEqual(res, orig_map)


if __name__ == "__main__":
    unittest.main()
