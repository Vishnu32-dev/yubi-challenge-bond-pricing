**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Vishnu Prakash Singh  
**Institution & Roll Identifier:** VIT Chennai | 23BAI1358  
**GitHub Repository Link:** https://github.com/Vishnu32-dev/yubi-challenge-bond-pricing  
**Target Commit Hash:** 6c3fdc4c31f0b6903e34a2fbcfe90bd7a2d5ccc3 (code freeze base; verify `git rev-parse HEAD` at submission)  

## 1. Problem Definition
Institutional fixed-income platforms require deterministic pricing across heterogeneous term sheets without floating-point rounding drift or latency bottlenecks. Beyond standard clean/dirty pricing, production desks must handle day-count fractions (`ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, `ACT/ACT_ICMA`, `30/360_US`, `30E/360`), stub periods, business-day holidays, amortization, step-up/floating coupons, embedded call/put options, and primary-market price elasticity of demand.

## 2. Solution Approach with Usecase
From a trader or debt-capital-markets user perspective:
1. **Ingest Term Sheet & Market Curve:** Submit JSON bond specs (`sample_bonds.json` or live Web UI) alongside settlement date and benchmark zero curve.
2. **Schedule & Convention Resolution:** System adjusts dates using regional calendars (`IN_MUMBAI`, `US_NY`, `TARGET`), computes stub-aware day-count fractions, and handles ex-dividend cutoffs.
3. **Dual-Engine Valuation:** Exact `Decimal(28)` oracle computes Dirty/Clean price, Accrued Interest, Duration, Convexity, DV01, Z-Spread, and binomial OAS; the SIMD batch engine prices large portfolios simultaneously.
4. **Market-Clearing Elasticity:** Models multi-cohort institutional demand ($Q(P)$) to solve optimal clearing price $P^*$, clearing yield $y^*$, and bid-to-cover ratio.

**Decision Trade-off:** Chose a dual-precision architecture (`Decimal(28)` reference oracle + contiguous `Float64` NumPy SIMD kernel) rather than pure Python `Decimal` everywhere, preserving exact penny-level auditability while achieving 90k+ bonds/sec throughput.

## 3. User Interface Design
Built a zero-dependency multi-tab 3D Workstation UI (`src/ui/index.html` served via `ThreadingHTTPServer`) with dynamic color themes (`Obsidian Gold`, `Terminal Emerald`, `Crimson Copper`, `Paper Daylight`), a **draggable 3D Price–Yield–Duration Surface**, clickable **3D Cash-Flow Waterfall pillars** opening period PV drawers, **Term Structure & Shock Ladder**, **Cohort Demand Breakdown**, **Portfolio Matrix**, live **Invariant Proof Console**, and KPI formula modals.

## 4. System Architecture & Technical Approach
* **Domain & Math Formulation:** Periodic yield discounting $P = \sum_i CF_i (1 + y/f)^{-f t_i}$ with exact `Decimal(28)` power/root-finding (safeguarded Newton-Raphson + bisection for YTM and Z-Spread). Embedded calls/puts use a 64-step basis-adjusted short-rate binomial lattice enforcing exercise boundaries. Institutional demand aggregates power-law cohorts with reservation-price tapering, solved monotonically for $Q(P^*) = \text{IssueSize}$.
* **Data Structures & Runtime:** Immutable `@dataclass(frozen=True, slots=True)` term-sheet models prevent mutation bugs; `VectorizedBatchMatrix` packs irregular schedules into contiguous `(N, M)` `float64` tensors with boolean masks, eliminating Python loop overhead during pricing and vectorized Newton-Raphson inversion.

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed invariants verified across out-of-sample adversarial tests (`tests/`):
* **Accounting & Parity:** $|\text{Clean} + \text{Accrued} - \text{Dirty}| < 10^{-18}$; $|\text{Decimal(28)} - \text{SIMD Float64}| < 10^{-8}$.
* **Yield & Option Calculus:** Strict $dP/dy < 0$ and convexity $> 0$ from $-2\%$ to $+25\%$ yield; $P_{\text{callable}} \le P_{\text{straight}}$ and $P_{\text{puttable}} \ge P_{\text{straight}}$.
* **Schedules & Demand:** Adjusted dates are always business days; amortizing principal sums strictly to `face_value`; $Q(P)$ is strictly decreasing ($\varepsilon_P < 0$) and allocation $\le \text{IssueSize}$.
* **Edge Cases & Concurrency:** 1-day overnight bonds, 50-year 600-period monthly bonds, century non-leap `2100` `ACT/ACT_ISDA`, ICMA Rule 251 long/short stubs, ex-dividend continuity, `-1.95` to `+1.50` extreme yields, matured/when-issued lifecycles, `NaN` JSON rejection, and bit-for-bit permutation/4-thread determinism.

## 6. Empirical Benchmarks & Performance Metrics
Measured on Windows 11 / Python 3.13.15 / NumPy 2.5.4 (`python -m src.cli run`, 25,000 out-of-sample adversarial bonds, seed `20261206`, settlement `2026-12-07`):
* **Peak Vectorized Pricing Throughput:** `78,039.6 bonds/sec` (`12.81 µs/bond` amortized).
* **YTM Inversion Throughput:** `21,671.6 inversions/sec` (max round-trip error `2.63e-15`).
* **250-Bond Batch Latency:** `p50 = 1.69 ms`, `p95 = 1.88 ms`, `p99 = 2.04 ms`.
* **Exact vs. SIMD Parity Error:** Max `|Decimal(28) - Float64_SIMD| = 2.19e-12` across 200 diverse bonds.
* **Total End-to-End Pipeline (sample + 25 tests + 25k benchmark):** `27.51s`.

## 7. Trade-Off Analysis & Scalability Limits
* **Trade-offs:** Padded `(N, M)` dense tensors enable pure SIMD matrix reductions at the cost of extra memory when mixing monthly 20-year bonds ($M=240$) with zero-coupon notes ($M=1$).
* **10× Scale Bottlenecks (250,000+ bonds):** Pure-Python `Decimal` schedule compilation (`compile_batch_matrix`) consumes >90% of wall-clock time (~180s at 250k bonds), and dense padding wastes RAM. **Remediation:** Pre-compile static schedules into a Compressed Sparse Row (CSR) buffer in a Rust (`PyO3`) extension at bond onboarding, keeping `Decimal(28)` strictly for settlement reconciliation, and shard stateless pricing workers by ISIN.

## 8. AI Assistance Audit Log (Mandatory)
* **Tools Used:** Gemini (Antigravity coding assistant).
* **Flawed Logic Diagnosed & Fixed:**
  1. In `batch_pricer.py`, the vectorized Newton-Raphson solver used `np.where(deriv != 0.0, y - (val / deriv), ...)`, which eagerly evaluates `val / deriv` before masking—producing `NaN` propagation on zero-cash-flow rows. Fixed by substituting a safe non-zero denominator prior to division and gating convergence on active cash-flow masks.
  2. In `schedule.py` / `yield_curve.py`, floating-rate coupon projection initially called `forward_rate()` on historical accrual periods preceding `curve.reference_date`, causing date-inversion errors; fixed by preserving contractual reset rates for past/current periods.
