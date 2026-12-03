# Yubi High-Precision Bond Pricing Engine

Deterministic, institutional-grade fixed-income pricing, cash-flow scheduling, option-adjusted valuation, and institutional price-elasticity market-clearing engine (Problem Statement 1).

## Architectural Execution Flow

```
Term Sheet JSON / Workload Generator
        │
        ▼
[Calendar & Date-Roll Engine] ──► IN_MUMBAI / US_NY / TARGET / NONE + Modified Following
        │
        ▼
[Cash-Flow Schedule Builder]  ──► Fixed, Zero, Step-Up, FRN, Amortizing, Stubs, Ex-Dividend
        │
        ├──► [Decimal(28) Reference Oracle] ──► Exact Dirty/Clean/Accrued, YTM, Z-Spread, Greeks, Binomial OAS
        │
        ├──► [SIMD Vectorized Batch Kernel] ──► Contiguous Float64 Tensor (90k+ bonds/sec, <1e-11 parity)
        │
        └──► [Price Elasticity & Clearing]  ──► Multi-Cohort Institutional Demand Q(P) & Equilibrium (P*, y*)
```

## Repository Structure

```
yubi-challenge-bond-pricing/
├── README.md          # Architectural overview and one-command execution instructions
├── SUBMISSION.md      # Technical engineering write-up (<= 800 words)
├── Dockerfile         # Reproducible Python 3.13-slim production container
├── Makefile           # Standard automation targets (run, test, bench, serve)
├── pyproject.toml     # Pinned project metadata
├── requirements.txt   # Exact pinned runtime dependencies (numpy==2.5.4)
├── data/
│   └── sample_bonds.json
├── src/
│   ├── cli.py         # End-to-end CLI runner, benchmarker, and server launcher
│   ├── server.py      # Thread-safe REST API server
│   ├── engine/        # Types, calendars, day-count, schedules, Decimal oracle, SIMD batch pricer
│   ├── market/        # Nelson-Siegel yield curve, demand elasticity model, adversarial workload
│   └── ui/            # Single-page interactive fixed-income workstation UI
└── tests/             # Unit, edge-case, mathematical invariant, parity, and API tests
```

## One-Command Execution Routine

### Option 1: Docker (Recommended for Automated Evaluation)
```bash
docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine
```
Completes end-to-end sample valuation, all 25 automated unit/extreme/invariant tests, and a 25,000-bond out-of-sample adversarial benchmark in ~28 seconds (well within the 3-minute limit).

### Option 2: Local Python / Make
```bash
pip install -r requirements.txt
make run      # or: python -m src.cli run
```

### Additional Commands
* **Run automated test & invariant suite only:**
  ```bash
  python -m unittest discover -s tests -p "test_*.py" -v
  ```
* **Run high-throughput SIMD scaling benchmark (100,000 bonds):**
  ```bash
  python -m src.cli bench --count 100000
  ```
* **Launch interactive 3D Web UI & REST API (port 8000):**
  ```bash
  python -m src.cli serve --host 0.0.0.0 --port 8000
  # With Docker:
  docker run --rm -p 8000:8000 yubi-bond-engine python -m src.cli serve --host 0.0.0.0 --port 8000
  ```
  Endpoints: `GET /` (Multi-Tab 3D Workstation UI), `GET /api/health`, `GET /api/sample`, `GET /api/portfolio`, `POST /api/price`, `POST /api/benchmark`.
