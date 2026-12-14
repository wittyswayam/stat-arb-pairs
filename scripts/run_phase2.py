"""Phase 2: verify raw data, clean and align it, write processed data, EDA and quality report.

    python scripts/run_phase2.py

Requires data/raw/yahoo/*.csv and manifest.json (from scripts/download_data.py).
Without real raw data it stops with an explanatory message and writes NOTHING.

Outputs
    data/processed/*.csv, processed_manifest.json
    results/tables/{quality_by_ticker,flagged_events,exclusions,context_quality,...}.csv
    results/figures/eda_*.png
    reports/data_quality_report.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from statarb.config import ConfigError, get_universe_tickers, load_config  # noqa: E402
import pandas as pd  # noqa: E402
from statarb.data import clean, eda  # noqa: E402
from statarb.data import corporate_actions as ca  # noqa: E402
from statarb.logging_utils import get_logger, setup_logging  # noqa: E402
from statarb.selection import sensitivity as sens_mod  # noqa: E402
from statarb.selection import windows as wf  # noqa: E402
from statarb.data import dividend_units as du  # noqa: E402
from statarb.data import independent_check as ic  # noqa: E402
from statarb import universes as uni  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    ap.add_argument("--allow-hash-mismatch", action="store_true",
                    help="continue even if a raw file differs from the manifest (not recommended)")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    setup_logging(cfg, project_root=ROOT)
    log = get_logger("run_phase2")

    raw_dir = clean.raw_dir_for(cfg, ROOT)
    try:
        manifest = clean.load_raw_manifest(raw_dir)
    except clean.DataError as exc:
        print(f"\nNo raw data available: {exc}\nNothing was written.", file=sys.stderr)
        return 1

    integrity = clean.verify_raw_integrity(raw_dir)
    if not integrity["hash_ok"].all():
        print("Raw files that failed the integrity check or download:\n", integrity[~integrity["hash_ok"]].to_string(index=False))
        if not args.allow_hash_mismatch:
            print("\nStopping. Re-run the download for those tickers (or pass --allow-hash-mismatch).", file=sys.stderr)
            return 1

    tickers = get_universe_tickers(cfg) + [cfg["benchmarks"]["volatility"]]
    raw, missing = clean.load_raw_panel(raw_dir, list(dict.fromkeys(tickers)))
    log.info("Loaded %d raw files; %d missing: %s", len(raw), len(missing), missing)

    result = clean.clean_panel(raw, missing, cfg)
    clean.save_processed(result, cfg, ROOT, raw_manifest=manifest)

    figs = eda.make_figures(result, cfg, ROOT / cfg["paths"]["figures_dir"])
    tables = ROOT / cfg["paths"]["tables_dir"]
    eda.return_summary(result, cfg["evaluation"]["trading_days_per_year"]).to_csv(tables / "eda_return_summary.csv")
    eda.group_correlation_table(result, cfg["universe"]["groups"]).to_csv(tables / "eda_group_correlations.csv", index=False)
    eda.coverage_table(result).to_csv(tables / "eda_coverage_by_year.csv")
    eda.period_coverage(result, cfg).to_csv(tables / "eda_period_coverage.csv", index=False)

    universe = get_universe_tickers(cfg)
    extras = {
        "corporate_actions": eda.corporate_actions_table(raw, result.calendar, cfg, universe),
        "dividend_scale": result.dividend_scale,
        "dividend_impact": eda.dividend_inconsistency_impact(result),
        "ledger_windows": eda.ledger_reconciliation_table(result, cfg),
        "ledger_holding": eda.holding_window_gaps(result, cfg),
        "largest_moves": eda.largest_moves_table(result),
        "counters": eda.quality_counters(result),
        "return_summary": eda.return_summary(result, cfg["evaluation"]["trading_days_per_year"]),
    }
    for name in ("corporate_actions", "dividend_impact", "ledger_windows", "ledger_holding", "largest_moves", "counters"):
        extras[name].to_csv(tables / f"phase2_{name}.csv", index=False, date_format="%Y-%m-%d")

    cmp_ = eda.rebuild_comparison_tables(result, cfg)
    extras["rebuild_validation"] = eda.rebuild_validation_table(result)
    extras["rebuild_summary"], extras["rebuild_rolling"] = cmp_["summary"], cmp_["rolling"]
    extras["rebuild_yearly"], extras["rebuild_yield"] = cmp_["yearly"], cmp_["yield"]
    for name in ("rebuild_validation", "rebuild_summary", "rebuild_rolling", "rebuild_yearly", "rebuild_yield"):
        extras[name].to_csv(tables / f"phase2_{name}.csv", index=False)

    # spin-off exclusion of pairs from formation windows (approved look-back convention only)
    pairs = wf.candidate_pairs(cfg, result.included)
    w = wf.walk_forward_windows(result.calendar, cfg, formation_within_period=False)
    el = wf.spinoff_eligibility(w, pairs, result.corporate_events,
                                cfg["corporate_actions"]["exclude_pairs_with_spinoff_in_formation"])
    sw = {"lookback": wf.summarise_exclusions(el, w)}
    w.to_csv(tables / "phase2_windows_lookback.csv", index=False, date_format="%Y-%m-%d")
    el[el["spinoff_in_formation"]].to_csv(tables / "phase2_spinoff_excluded_pairs_lookback.csv", index=False)
    sw["lookback"]["per_window"].to_csv(tables / "phase2_spinoff_exclusions_per_window_lookback.csv", index=False)
    extras["spinoff_windows"] = sw

    # sensitivity: verified-only universe vs all included tickers (eligibility and descriptive screen only)
    q_ = result.quality
    sens = {}
    for label, classes in (("strict", (du.UNVERIFIED, du.INCONSISTENT)),):
        unv = sens_mod.unverified_tickers(q_, classes)
        pt = sens_mod.pair_table(w, pairs, result.corporate_events, result.signal_adj_close,
                                 cfg["selection"]["min_abs_correlation"], unv)
        cmpd = sens_mod.compare_universes(pt)
        sens[label] = {"tickers": unv, **cmpd, "stability": sens_mod.stability_of_screened_set(pt)}
        for k_, v_ in cmpd.items():
            v_.to_csv(tables / f"phase2_sensitivity_{k_}.csv", index=False)
        sens[label]["stability"].to_csv(tables / "phase2_sensitivity_screened_pairs_with_unverified.csv", index=False)
        sens[label]["hypothetical"] = sens_mod.hypothetical_exposure(unv, result.close, result.dividends, result.splits)
        sens[label]["hypothetical"].to_csv(tables / "phase2_sensitivity_hypothetical_exposure.csv", index=False)
    extras["sensitivity"] = sens
    proc = ROOT / cfg["paths"]["processed_dir"]
    src = q_[q_["included"] == True][["ticker", "signal_source"]].assign(  # noqa: E712
        yahoo_series_file="prices_adj_close.csv (Yahoo as downloaded, never modified)",
        signal_series_file="prices_signal_adj_close.csv")
    src.to_csv(proc / "signal_series_source.csv", index=False)
    lab = []
    for t_ in src.loc[src["signal_source"] != "yahoo_adj_close", "ticker"]:
        lab.append(pd.DataFrame({"yahoo_adj_close": result.adj_close[t_], "rebuilt_signal_adj_close": result.signal_adj_close[t_]})
                   .assign(ticker=t_).rename_axis("date").reset_index())
    pd.concat(lab).to_csv(proc / "rebuilt_vs_yahoo_adj_close.csv", index=False, date_format="%Y-%m-%d") if lab else None
    extras["dividend_assessment"] = result.dividend_assessment
    extras["dividend_assessment_summary"] = (q_[q_["n_split_events"] > 0][["ticker", "included", "dividend_units_status",
                                             "dividend_units_assessment", "signal_source"]].sort_values(["dividend_units_assessment", "ticker"]))
    extras["dividend_assessment_summary"].to_csv(tables / "phase2_dividend_units_summary.csv", index=False)
    result.dividend_assessment.to_csv(tables / "phase2_dividend_units_assessment_segments.csv", index=False, date_format="%Y-%m-%d")
    q_[["ticker", "included", "n_split_events", "dividend_units_status", "dividend_units_assessment", "signal_source"]].to_csv(
        tables / "phase2_dividend_units_status.csv", index=False)

    # independent-source comparison (does NOT change the frozen classification)
    ext_path = ROOT / "data" / "external" / "independent_dividends.csv"
    ext = pd.read_csv(ext_path) if ext_path.exists() else pd.DataFrame(columns=["ticker"])
    ivp = cfg["corporate_actions"]["independent_validation"]
    check_list = [t for t in ("T", "XLB", "XLE", "XLF", "XLK", "XLU", "XLY", "EWJ", "EWU", "IJR", "CL", "DUK", "HON", "MA", "MRK", "C")
                  if t in result.dividends.columns]
    ind_det, ind_sum = ic.run_all(ext, check_list, result.dividends, result.splits, ivp, cfg["corporate_actions"]["integer_ratio_tolerance"])
    if ind_sum.empty:
        ind_sum = pd.DataFrame(columns=["ticker", "verdict"])
    ind_sum = ind_sum.merge(q_[["ticker", "dividend_units_assessment"]], on="ticker", how="left")
    ind_det.to_csv(tables / "phase2_independent_dividend_details.csv", index=False, date_format="%Y-%m-%d")
    ind_sum.to_csv(tables / "phase2_independent_dividend_summary.csv", index=False)
    extras["independent_summary"], extras["independent_details"] = ind_sum, ind_det

    # two-universe configuration (approved): membership and candidate-pair counts; selection itself is Phase 3
    mem = uni.build_membership(q_, result.flagged, cfg, ind_sum)
    pc = uni.pair_counts(mem, cfg)
    mem.to_csv(tables / "phase2_universes.csv", index=False)
    clean.record_supplementary_files(cfg, ROOT)      # future runs: hash signal_series_source.csv and phase2_universes.csv in the processed manifest
    pc.to_csv(tables / "phase2_universes_pair_counts.csv", index=False)
    uw = []
    for u in ("primary", "expanded"):
        ts = uni.tickers(mem, u)
        pu = wf.candidate_pairs(cfg, ts)
        eu = wf.spinoff_eligibility(w, pu, result.corporate_events, cfg["corporate_actions"]["exclude_pairs_with_spinoff_in_formation"])
        su = wf.summarise_exclusions(eu, w)["per_window"]
        uw.append(su.assign(universe=u))
    uwin = pd.concat(uw, ignore_index=True)
    uwin.to_csv(tables / "phase2_universes_window_eligibility.csv", index=False)
    extras["universes"] = {"membership": mem, "pair_counts": pc, "windows": uwin}
    forced = []
    cal_ = result.calendar
    ev = result.corporate_events
    for t, g in ev[(ev["kind"] == "spinoff_like") & ev["included"]].groupby("ticker"):
        fs = ca.forced_exit_schedule(cal_, pd.to_datetime(g["date"]), cfg["corporate_actions"]["flatten_lead_days"])
        forced.append(fs.assign(ticker=t))
    (pd.concat(forced, ignore_index=True) if forced else pd.DataFrame(columns=["ex_date", "flat_at_close", "exit_signal_date", "reason", "ticker"])).to_csv(tables / "phase2_forced_exit_schedule.csv", index=False, date_format="%Y-%m-%d")

    report = eda.build_quality_report(result, cfg, manifest, integrity, extras)
    rep_path = ROOT / cfg["paths"]["reports_dir"] / "data_quality_report.md"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(report, encoding="utf-8")

    print(f"\nIncluded {len(result.included)} tickers, excluded {len(result.exclusions)}.")
    print(f"Report : {rep_path}\nFigures: {len(figs)} written to {cfg['paths']['figures_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
