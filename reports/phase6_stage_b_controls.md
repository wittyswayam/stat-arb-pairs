# Phase 6: Stage B control results

Scope: training and validation only. The holdout was not traded. Stages A and B use the frozen Phase 4 engine and account rules. Stage C is not included.

Each universe has 1,000 seeded matched-random draws and one unfiltered FDR-passing control. Random controls preserve the target number of pairs where the greedy match can fill it; FDR controls use a cap of 20 rather than matching pool size. See the audit counts below. Mean trade return is the arithmetic mean of closed-trade net P&L divided by original gross exposure. Net P&L is realised and includes commission, slippage, borrow and dividends.

The baseline rank counts random draws strictly below the baseline, and ties separately, using unrounded values. For maximum drawdown, less negative is better. Ranks are descriptive, not p-values: the draws reuse the same windows and market outcomes.

## What changed from training to validation

- **Primary:** the baseline beat 789/1,000 random controls in training and 479/1,000 in validation on net trade P&L. Validation net P&L was $-146 for the baseline, $0 for the median random draw, and $-142 for the unfiltered FDR control.
- **Expanded:** the baseline beat 871/1,000 random controls in training and 574/1,000 in validation on net trade P&L. Validation net P&L was $1,050 for the baseline, $162 for the median random draw, and $1,033 for the unfiltered FDR control.

## Primary universe

### Train

Baseline: 12 closed trades across 2 trading windows. FDR control: 15 closed trades across 2 trading windows.

| Metric | Baseline | FDR control | Random min | Q1 | Median | Q3 | Max | Baseline above | Ties |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Net trade P&L | $2,456 | $1,875 | $-46,510 | $-11,934 | $-5,562 | $1,091 | $18,572 | 789/1000 | 0 |
| Mean trade return | 0.21% | 0.13% | -9.46% | -1.09% | -0.50% | 0.10% | 1.85% | 791/1000 | 0 |
| Win rate | 58.33% | 46.67% | 0.00% | 50.00% | 58.33% | 66.67% | 92.31% | 460/1000 | 68 |
| Max drawdown | -0.50% | -0.54% | -4.79% | -2.01% | -1.42% | -0.93% | -0.26% | 965/1000 | 0 |

### Validation

Baseline: 2 closed trades across 1 trading windows. FDR control: 2 closed trades across 1 trading windows.

| Metric | Baseline | FDR control | Random min | Q1 | Median | Q3 | Max | Baseline above | Ties |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Net trade P&L | $-146 | $-142 | $-11,762 | $-1,772 | $0 | $2,389 | $11,176 | 479/1000 | 0 |
| Mean trade return | -0.01% | -0.01% | -5.66% | -0.68% | 0.03% | 0.99% | 10.10% | 481/987 | 0 |
| Win rate | 50.00% | 50.00% | 0.00% | 33.33% | 50.00% | 66.67% | 100.00% | 293/987 | 272 |
| Max drawdown | -0.61% | -0.60% | -1.62% | -0.64% | -0.46% | -0.26% | 0.00% | 305/1000 | 0 |

### Combined (supplemental)

Baseline: 14 closed trades across 3 trading windows. FDR control: 17 closed trades across 3 trading windows.

| Metric | Baseline | FDR control | Random min | Q1 | Median | Q3 | Max | Baseline above | Ties |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Net trade P&L | $2,310 | $1,734 | $-44,650 | $-13,012 | $-5,409 | $1,298 | $26,513 | 785/1000 | 0 |
| Mean trade return | 0.18% | 0.11% | -7.56% | -0.94% | -0.40% | 0.09% | 1.60% | 785/1000 | 0 |
| Win rate | 57.14% | 47.06% | 0.00% | 50.00% | 58.33% | 66.67% | 93.75% | 454/1000 | 37 |
| Max drawdown | -0.61% | -0.60% | -5.05% | -2.13% | -1.53% | -1.04% | -0.26% | 951/1000 | 0 |

## Expanded universe

### Train

Baseline: 25 closed trades across 3 trading windows. FDR control: 34 closed trades across 3 trading windows.

| Metric | Baseline | FDR control | Random min | Q1 | Median | Q3 | Max | Baseline above | Ties |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Net trade P&L | $6,326 | $-3,163 | $-55,148 | $-14,885 | $-6,672 | $1,475 | $27,720 | 871/1000 | 0 |
| Mean trade return | 0.26% | -0.09% | -2.46% | -0.65% | -0.29% | 0.06% | 1.25% | 868/1000 | 0 |
| Win rate | 68.00% | 47.06% | 31.82% | 54.55% | 60.87% | 66.67% | 90.91% | 776/1000 | 25 |
| Max drawdown | -0.83% | -1.50% | -6.35% | -2.59% | -1.93% | -1.37% | -0.56% | 955/1000 | 0 |

### Validation

Baseline: 5 closed trades across 1 trading windows. FDR control: 5 closed trades across 1 trading windows.

| Metric | Baseline | FDR control | Random min | Q1 | Median | Q3 | Max | Baseline above | Ties |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Net trade P&L | $1,050 | $1,033 | $-20,888 | $-3,487 | $162 | $3,697 | $20,599 | 574/1000 | 0 |
| Mean trade return | 0.23% | 0.23% | -4.20% | -0.69% | 0.03% | 0.72% | 7.06% | 579/1000 | 0 |
| Win rate | 60.00% | 60.00% | 0.00% | 40.00% | 60.00% | 71.43% | 100.00% | 486/1000 | 137 |
| Max drawdown | -0.56% | -0.56% | -3.06% | -0.89% | -0.64% | -0.45% | -0.04% | 606/1000 | 0 |

### Combined (supplemental)

Baseline: 30 closed trades across 4 trading windows. FDR control: 39 closed trades across 4 trading windows.

| Metric | Baseline | FDR control | Random min | Q1 | Median | Q3 | Max | Baseline above | Ties |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Net trade P&L | $7,376 | $-2,129 | $-56,373 | $-15,404 | $-7,005 | $1,913 | $30,993 | 864/1000 | 0 |
| Mean trade return | 0.25% | -0.05% | -2.08% | -0.55% | -0.25% | 0.07% | 1.10% | 863/1000 | 0 |
| Win rate | 66.67% | 48.72% | 29.17% | 53.78% | 60.71% | 65.62% | 88.89% | 755/1000 | 44 |
| Max drawdown | -0.90% | -1.61% | -6.35% | -2.68% | -2.03% | -1.46% | -0.62% | 956/1000 | 0 |

## How much weight to put on this

The baseline does not meet the predeclared minimum of 30 trades and 10 active window clusters in either universe. The training sample was used to develop the strategy; validation covers only one baseline trading window per universe. The fixed, survivorship-conditioned universe and shared windows limit generalisation. The FDR control also carries a different opportunity count when its pool differs. These results do not establish an out-of-sample edge or support tuning to the best arm.

All arms, including any incomplete or zero-trade runs, are listed in the companion CSV. Control distribution cells exclude incomplete, unreliable or undefined observations for the displayed metric; denominators are shown. Concentration in the CSV is the largest window’s share of absolute closed-trade P&L, measured by summing absolute trade P&Ls within each window. Gross trade P&L is price P&L plus dividend cash, before charges.

## Integrity checks

All 56 Stage A and 2,002 Stage B terminal manifests and every referenced output checksum were verified. Each control identity was checked; all ledgers were verified to contain only training or validation sessions through 2020. Phase 4 inputs and publication files were not changed. The 402 original checkpoints were retained byte for byte.

- primary/stage_a: 28 completed.
- primary/stage_b: 1,001 completed.
- expanded/stage_a: 28 completed.
- expanded/stage_b: 1,001 completed.

## Remaining work

Stage C requires distinct designs for execution timing, next-open prices, rolling hedges, alternate selections, deselection handling, random entry timing, leave-out reruns and break-even cost. None was run. Native Windows execution was not verified.

## Linux verification

The exact batch-runner build passed all 815 Linux regression tests (40 warnings).
