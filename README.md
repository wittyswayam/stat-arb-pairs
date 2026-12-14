# Statistical Arbitrage: ETF and Equity Pairs Trading

A Python research project that tests whether cointegration-based pair selection improves a cost-aware mean-reversion strategy over matched alternatives.

**Main result:** the frozen strategy did not demonstrate a robust validation edge. It beat 479 of 1,000 matched random controls in the primary universe and 574 of 1,000 in the expanded universe on validation net trade P&L. Moving execution to the next open put both validation results below zero. Each universe had only one active baseline validation window. The 2021–2025 holdout was not traded for Phase 6.

## Research design

- Walk-forward testing across a 59-instrument primary and a 73-instrument expanded universe. Pair selection uses formation data only.
- Engle–Granger tests, Benjamini–Hochberg correction across within-group candidates, economic filters, and ticker-exclusive selection.
- A continuous-account backtester with whole-share sizing, commissions, slippage, short borrow, dividend cash flows, exposure limits and forced exits.
- Robustness checks for costs, execution timing, hedge estimation, selection rules and concentration. Results are reported without choosing the best-performing settings.

Start with the [Phase 6 findings](reports/phase6_results.md), then the [matched-control report](reports/phase6_stage_b_controls.md) and [research design](docs/phase1_research_design.md). The accompanying CSVs contain aggregate metrics and descriptive control distributions, not price histories.

## Run the portable tests

Use Python 3.12. The portable suite needs no market-data downloads. On Windows, run from the project root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,data]"
.\.venv\Scripts\python.exe scripts/test_portable.py
```

On macOS or Linux:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,data]'
.venv/bin/python scripts/test_portable.py
```

## Reproduce the archived research

This repository contains source, configs, tests and summary results. It does **not** redistribute vendor market data, independent dividend inputs, frozen intermediate artifacts, or per-run ledgers. The complete private research archive is needed to reproduce the exact historical outputs and run the entire 833-test Linux regression. A fresh download can differ in vintage and is not an exact substitute. Exact library versions used in the archived run are listed in [requirements-reproduction.txt](requirements-reproduction.txt).

`src/statarb/` holds data preparation, selection, the backtest engine and metrics. `scripts/` holds the pipeline commands. `experiments/` contains the isolated Stage C and next-open variants.

Research only. The results are not a live strategy recommendation.
