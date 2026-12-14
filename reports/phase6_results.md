# Pairs trading: Phase 6 Stage C

Training and validation only. The holdout was not traded, and this analysis does not select a parameter or establish an edge.

The Stage C account reproduced both frozen baselines before running the variants. Stage B, the original project and its publication history were not modified. Both the two-session close lag and next-session open variants were run. The opening-price data came from the archived raw vendor files, with no price refresh.

## Bottom line

Across Phase 6, the strategy was more convincing in training than in validation. Stage B ranked the baseline above 479/1,000 (primary) and 574/1,000 (expanded) matched random controls on validation net trade P&L. In Stage C, the next-open fill turned the expanded universe's validation profit into a loss and deepened the primary loss. The two-session close lag improved both in the same single window; that opposite result shows execution sensitivity, not a basis for choosing that lag.

The primary validation slippage break-even bracket was only 0–2.5 bp per side against the assumed 5 bp baseline slippage. Neither universe established a robust validation edge. Keep the strategy labelled exploratory and the holdout sealed.

For context, Stage A's 28 fixed-pool arms per universe spanned -$4,646 to +$1,951 in primary validation and -$4,108 to +$6,201 in expanded validation. These are sensitivity ranges from a common sample, not investable forecasts or a search for the best parameter.

## One-change robustness checks

| Universe | Arm | Net trade P&L, train | Trades, train | Net trade P&L, validation | Trades, validation |
|---|---|---:|---:|---:|---:|
| Primary | Frozen baseline | $2,456 | 12 | -$146 | 2 |
| Primary | Two-session close lag | $3,438 | 12 | $682 | 2 |
| Primary | Next-session open | $1,995 | 12 | -$1,927 | 2 |
| Primary | 126-session rolling OLS at entry | $350 | 11 | $1,214 | 3 |
| Primary | Close when deselected | $1,505 | 12 | -$142 | 2 |
| Primary | Add Johansen gate | $2,456 | 12 | -$146 | 2 |
| Primary | Add Johansen and KPSS gates | $600 | 9 | -$147 | 2 |
| Expanded | Frozen baseline | $6,326 | 25 | $1,050 | 5 |
| Expanded | Two-session close lag | $8,075 | 24 | $4,331 | 5 |
| Expanded | Next-session open | $5,618 | 25 | -$849 | 5 |
| Expanded | 126-session rolling OLS at entry | $4,677 | 23 | -$2,054 | 4 |
| Expanded | Close when deselected | $6,471 | 25 | $1,047 | 5 |
| Expanded | Add Johansen gate | $4,124 | 22 | $1,049 | 5 |
| Expanded | Add Johansen and KPSS gates | -$155 | 16 | $1,039 | 5 |

Primary: 61 completed (including the parity run).

Expanded: 67 completed (including the parity run).

## Break-even slippage grid

Slippage varied from 0 to 30 bp per side in 2.5 bp steps. Commission and borrow stayed fixed. These are realised P&L sign-change brackets between evaluated points, not interpolated estimates. A period that is already negative at zero slippage has no break-even in this tested range unless its observed P&L later changes sign.

| Universe | Period | P&L at 0 bp | P&L at 30 bp | Sign-change brackets (bp) | Zero points (bp; trades) | Upward steps |
|---|---|---:|---:|---|---|---:|
| Primary | Train | $3,653 | -$3,536 | 15 to 17.5 | None | 0 |
| Primary | Validation | $61 | -$1,151 | 0 to 2.5 | None | 0 |
| Expanded | Train | $8,846 | -$6,158 | 17.5 to 20 | None | 0 |
| Expanded | Validation | $1,551 | -$1,462 | 15 to 17.5 | None | 0 |

## Concentration and random entry timing

Leave-outs restart the whole account. They do not subtract a historical trade's P&L. Random entries match baseline pair-window opportunity counts and directions before checking feasible fills; shortfalls are retained. The control deliberately conditions on realised baseline entry counts. It is not a significance test.

- **Primary, train:** leave-out P&L ranged from -$1,800 (omit BAC\|JPM) to $5,228 (omit XLI\|XLP). Random timing median P&L was -$1,542; the baseline beat 28/32 comparable completed draws. Random timing realised 7–12 entries versus 12 baseline entries.
- **Primary, validation:** leave-out P&L ranged from -$152 (omit XLI\|XLP) to $0 (omit COP\|CVX). Random timing median P&L was $325; the baseline beat 13/32 comparable completed draws. Random timing realised 1–2 entries versus 2 baseline entries.
- **Expanded, train:** leave-out P&L ranged from -$194 (omit train-02) to $9,864 (omit XLI\|XLY). Random timing median P&L was $930; the baseline beat 29/32 comparable completed draws. Random timing realised 17–24 entries versus 25 baseline entries.
- **Expanded, validation:** leave-out P&L ranged from -$147 (omit XLU\|XLV) to $1,196 (omit COP\|CVX). Random timing median P&L was $859; the baseline beat 18/32 comparable completed draws. Random timing realised 3–5 entries versus 5 baseline entries.

The complete CSV reports both periods separately, charges and dividends, exposure, concentration, all random timing seed identities and fill counts. Ledgers, scheduled dates, metric reliability flags and input/output checksums are in the checkpoint.

## Interpretation limits

Each universe has only one active baseline validation window. Leave-outs, alternative gates and random timing reuse the same dependent market history. Missing prices and forced-liquidation failures are not comparable to completed paths. The 30-trade and 10-cluster evidence threshold was not met by either frozen baseline. Daily OHLC opens are not evidence of executable auction depth or quotes. Close was not substituted for Open. No results justify changing the baseline, trading the holdout, or claiming out-of-sample profitability.

## Opening-data and accounting audit

- **Primary:** 36,252 valid opens across 12 required tickers; no rejected or missing opens on matched dates. Maximum raw-versus-processed close difference 5.7e-14. Daily P&L identity residual below $0.000001.
- **Expanded:** 66,462 valid opens across 22 required tickers; no rejected or missing opens on matched dates. Maximum raw-versus-processed close difference 5.7e-14. Daily P&L identity residual below $0.000001.

This validates timestamp, source-vintage, unit and ledger consistency, not independent vendor correctness or fillability.

## Verification

128 completed arms (126 variants and 2 baseline parity checks). All 833 tests passed in Linux, including 18 new Stage C tests. Native Windows execution was not tested. No earlier package files were overwritten.
