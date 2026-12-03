"""High-throughput NumPy vectorized batch pricing & Newton-Raphson YTM solver."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Sequence

import numpy as np

from src.engine.pricer import _buyer_cash_flows
from src.engine.schedule import build_cash_flow_schedule, compute_accrued_interest
from src.engine.types import BondSpec, Frequency


@dataclass(frozen=True, slots=True)
class VectorizedBatchMatrix:
    """Contiguous SIMD-aligned tensor representation for N bonds and up to M cash flows."""

    isins: tuple[str, ...]
    cash_flows: np.ndarray     # shape (N, M), float64
    times: np.ndarray          # shape (N, M), float64 (years from settlement)
    mask: np.ndarray           # shape (N, M), bool
    freqs: np.ndarray          # shape (N,), float64
    accrued: np.ndarray        # shape (N,), float64
    coupon_rates: np.ndarray   # shape (N,), float64


@dataclass(frozen=True, slots=True)
class BatchPricingOutput:
    dirty_prices: np.ndarray
    clean_prices: np.ndarray
    accrued: np.ndarray
    mac_durations: np.ndarray
    mod_durations: np.ndarray
    convexities: np.ndarray
    dv01s: np.ndarray
    elapsed_seconds: float
    bonds_per_second: float


def compile_batch_matrix(bonds: Sequence[BondSpec], settlement_date: date) -> VectorizedBatchMatrix:
    """Compile heterogeneous BondSpecs into a padded contiguous float64 tensor."""
    n = len(bonds)
    if n == 0:
        raise ValueError("Cannot compile empty bond batch")

    per_bond_flows: list[list[tuple[float, float]]] = []
    accrued_arr = np.empty(n, dtype=np.float64)
    freq_arr = np.empty(n, dtype=np.float64)
    coupon_arr = np.empty(n, dtype=np.float64)
    isins: list[str] = []
    max_len = 1

    for i, bond in enumerate(bonds):
        sched = build_cash_flow_schedule(bond)
        flows = _buyer_cash_flows(bond, settlement_date, sched)
        pairs = [(float(t), float(amt)) for t, amt, _ in flows]
        per_bond_flows.append(pairs)
        if len(pairs) > max_len:
            max_len = len(pairs)
        accrued_arr[i] = float(compute_accrued_interest(bond, settlement_date, sched))
        freq_arr[i] = float(max(1, bond.frequency.value if bond.frequency != Frequency.ZERO else 2))
        coupon_arr[i] = float(bond.coupon_rate)
        isins.append(bond.isin)

    cf_mat = np.zeros((n, max_len), dtype=np.float64)
    t_mat = np.zeros((n, max_len), dtype=np.float64)
    mask = np.zeros((n, max_len), dtype=bool)

    for i, pairs in enumerate(per_bond_flows):
        for j, (t_val, amt_val) in enumerate(pairs):
            t_mat[i, j] = t_val
            cf_mat[i, j] = amt_val
            mask[i, j] = True

    return VectorizedBatchMatrix(
        isins=tuple(isins),
        cash_flows=cf_mat,
        times=t_mat,
        mask=mask,
        freqs=freq_arr,
        accrued=accrued_arr,
        coupon_rates=coupon_arr,
    )


def price_batch_vectorized(
    matrix: VectorizedBatchMatrix,
    ytms: np.ndarray,
) -> BatchPricingOutput:
    """Price N bonds simultaneously with analytical duration, convexity, and DV01."""
    t0 = time.perf_counter()

    y = np.asarray(ytms, dtype=np.float64)
    if y.shape != (len(matrix.isins),):
        raise ValueError(f"ytms shape {y.shape} does not match bond count {len(matrix.isins)}")

    freqs_col = matrix.freqs[:, None]
    bases = 1.0 + (y[:, None] / freqs_col)
    if np.any(bases <= 0.0):
        raise ValueError("Vectorized pricing requires (1 + y/freq) > 0 for all bonds")

    periods = freqs_col * matrix.times
    log_dfs = np.clip(-periods * np.log(bases), -700.0, 700.0)
    dfs = np.where(matrix.mask, np.exp(log_dfs), 0.0)
    pvs = matrix.cash_flows * dfs

    dirty = np.sum(pvs, axis=1)
    clean = dirty - matrix.accrued

    weighted_t = np.sum(matrix.times * pvs, axis=1)
    weighted_conv = np.sum(matrix.times * (matrix.times + (1.0 / freqs_col)) * pvs, axis=1)

    safe_dirty = np.where(dirty > 0.0, dirty, 1.0)
    mac_dur = np.where(dirty > 0.0, weighted_t / safe_dirty, 0.0)
    base_1d = 1.0 + (y / matrix.freqs)
    mod_dur = mac_dur / base_1d
    convexity = np.where(dirty > 0.0, weighted_conv / (safe_dirty * (base_1d ** 2)), 0.0)

    # Central 1bp DV01 with safe boundary clamp near y == -freq
    bp = 0.0001
    bases_up = 1.0 + ((y + bp)[:, None] / freqs_col)
    y_dn = np.maximum(y - bp, -matrix.freqs * 0.999999)
    bases_dn = 1.0 + (y_dn[:, None] / freqs_col)
    p_up = np.sum(matrix.cash_flows * np.where(matrix.mask, np.exp(np.clip(-periods * np.log(bases_up), -700.0, 700.0)), 0.0), axis=1)
    p_dn = np.sum(matrix.cash_flows * np.where(matrix.mask, np.exp(np.clip(-periods * np.log(bases_dn), -700.0, 700.0)), 0.0), axis=1)
    denom_bp = np.where(y - bp > -matrix.freqs * 0.999999, 2.0, 1.0 + (y - y_dn) / bp)
    dv01 = (p_dn - p_up) / denom_bp

    elapsed = max(1e-9, time.perf_counter() - t0)
    return BatchPricingOutput(
        dirty_prices=dirty,
        clean_prices=clean,
        accrued=matrix.accrued.copy(),
        mac_durations=mac_dur,
        mod_durations=mod_dur,
        convexities=convexity,
        dv01s=dv01,
        elapsed_seconds=elapsed,
        bonds_per_second=len(matrix.isins) / elapsed,
    )


def solve_ytm_batch_vectorized(
    matrix: VectorizedBatchMatrix,
    target_dirty_prices: np.ndarray,
    tol: float = 1e-11,
    max_iter: int = 40,
) -> np.ndarray:
    """Vectorized safeguarded Newton-Raphson YTM solver for N bonds simultaneously."""
    targets = np.asarray(target_dirty_prices, dtype=np.float64)
    freqs_col = matrix.freqs[:, None]

    low = -matrix.freqs + 1e-4
    high = np.full(len(matrix.isins), 50.0, dtype=np.float64)
    y = np.clip(np.where(matrix.coupon_rates > 0.0, matrix.coupon_rates, 0.07), np.maximum(low + 1e-3, -0.5), 2.0)

    has_flows = np.any(matrix.mask, axis=1) & (targets > 0.0)
    y = np.where(has_flows, y, 0.0)
    for _ in range(max_iter):
        bases = 1.0 + (y[:, None] / freqs_col)
        periods = freqs_col * matrix.times
        log_dfs = np.clip(-periods * np.log(bases), -700.0, 700.0)
        dfs = np.where(matrix.mask, np.exp(log_dfs), 0.0)
        pvs = matrix.cash_flows * dfs
        val = np.sum(pvs, axis=1) - targets
        if np.all(np.where(has_flows, np.abs(val) <= tol, True)):
            break

        deriv = np.sum(-matrix.times * pvs / bases, axis=1)
        low = np.where(val > 0.0, np.maximum(low, y), low)
        high = np.where(val < 0.0, np.minimum(high, y), high)

        safe_deriv = np.where((deriv != 0.0) & np.isfinite(deriv), deriv, 1.0)
        newton_cand = y - (val / safe_deriv)
        valid_newton = (deriv != 0.0) & np.isfinite(newton_cand) & (newton_cand > low) & (newton_cand < high)
        y = np.where(has_flows, np.where(valid_newton, newton_cand, (low + high) * 0.5), 0.0)

    return y
