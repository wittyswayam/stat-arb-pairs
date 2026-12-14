# Proposed r2 methodology decisions (NOT implemented, NOT approved)

Nothing below is applied by the code. r1 (`dividend_units.py`) remains the frozen default; r2 only excludes same-day
dividends from evidence and adds audit records. Each item needs an explicit decision before any code change, and adopting any
of them means a Phase 2 rebuild into a new directory, a new frozen record and hash, and new Phase 3A/3B/OOS runs and approvals.

## 1. Same-day split/dividend dividends
Current r2: exclude from evidence and list (date, amount, ratio). Alternatives: (a) keep excluded (current); (b) assign the
post-split factor (consistent with `cumulative_factor`) and keep the observation; (c) treat the ticker as unverified when any
same-day dividend exists. Data check: the stored processed data contains zero such observations, so (a)-(c) do not change any
historical class.

## 2. Insufficient segments
Current (r1 and r2): segments below `min_dividends` produce no row and cannot support a call, but a ticker whose other
segments are verified is classed verified; r2 reports this as `verified_with_insufficient_segments`. Alternatives: (a) keep;
(b) downgrade such tickers to `unverified_insufficient_evidence`; (c) require every segment with F != 1 to be testable.

## 3. Fractional ratios (e.g. 3:2 = 1.5)
Current: any non-integer or sub-2 ratio is `spinoff_like`; r2 lists each as `fractional_ratio_event_unresolved`. The
`known_splits` override exists in `classify_events` (now requires date AND ratio) but nothing wires it. Alternatives:
(a) keep conservative; (b) a config table of confirmed genuine fractional splits (date, ratio, source) that classifies them as
genuine and enables the M2 continuity test for them; (c) an evidence rule (e.g. Close continuity across the entry versus
Close drop equal to the distributed value). Evidence required for any override should be an independent source, recorded with
the entry.

## 4. r2 as default
Needs items 1-3 decided, a Phase 2 rebuild and new downstream runs. Until then r1 stays the default everywhere, including
`scripts/run_phase2.py` (no r2 switch exists in the scripts).
