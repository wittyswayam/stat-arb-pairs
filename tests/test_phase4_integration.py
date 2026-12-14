"""T9: end-to-end integration on synthetic project roots: loading, engine, reports, reconciliation, publication."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from statarb.backtest.phase4_run import run_universe
from statarb.evaluation import metrics as M
from p4_project import make_project


def assert_suppressed_fields_absent(m):
    """Every family classified 'suppressed' is ABSENT from every published span (not merely labelled)."""
    sup = [k for k, v in m["reliability"].items() if v == "suppressed"]
    assert sup, "expected at least one suppressed family"
    for span_name, span in m["spans"].items():
        for fam in sup:
            for path in M.FAMILY_FIELDS[fam]:
                node = span
                for key in path[:-1]:
                    node = node.get(key, {}) if isinstance(node, dict) else {}
                assert not (isinstance(node, dict) and path[-1] in node), f"{span_name}.{'.'.join(path)} still published"
        perf = span["perf"]
        for k in ("volatility", "sharpe", "sortino", "max_drawdown", "calmar"):
            assert k not in perf
        assert not any(k.startswith("beta_to_spy") for k in span) and "hedged_returns" not in span
        assert set(span["capital_efficiency_diagnostics"]) <= {"note"}
    assert m["omitted_metric_fields"]["fields"]
    text = json.dumps(m["spans"])
    for forbidden in ("R_G_pnl", "max_gross_frac", "beta_full"):
        assert forbidden not in text


def test_end_to_end_completed_run_is_published_final_and_consistent(tmp_path):
    root = make_project(tmp_path / "proj")
    r = run_universe(root, "expanded", "synthetic-run-1")
    assert r["status"] == "completed", r["result"]["halt_detail"]
    out = Path(r["out"])
    assert out.parent.name == "phase4" and out.name == "expanded"
    man = json.loads((out / "run_manifest.json").read_text())
    assert man["published_as_final"] and man["inputs_unchanged"] and man["reconciliation_all_within_5bp"]
    for f in ("ledger_daily.csv", "trades.csv", "legs.csv", "events.csv", "metrics.json", "flagged_dividends_by_leg.csv", "STATUS.txt"):
        assert (out / f).is_file()
    L = pd.read_csv(out / "ledger_daily.csv")
    np.testing.assert_allclose(L["d_equity"], L["pnl_price"] + L["pnl_div"] + L["pnl_cost"] + L["pnl_borrow"], atol=1e-6)
    T = pd.read_csv(out / "trades.csv")
    assert len(T) > 0, "synthetic OU spread should produce trades"
    assert T["net_pnl"].sum() == pytest.approx(L["equity"].iloc[-1] - 1_000_000.0, abs=1e-5)
    assert set(T["period"]) <= {"train", "validation"}                     # test window has no pool: zero test trades
    m = json.loads((out / "metrics.json").read_text())
    assert m["spans"]["test"]["trade_stats"]["n_trades"] == 0
    assert set(m["reliability"].values()) == {"valid"}
    assert "omitted_metric_fields" not in m                                                        # clean run: nothing omitted
    ap = m["spans"]["all_periods"]
    assert {"volatility", "sharpe", "sortino", "max_drawdown", "calmar"} <= set(ap["perf"])
    assert "hedged_returns" in ap and "beta_to_spy_all_sessions" in ap and "R_G_pnl_per_gross_dollar_session" in ap["capital_efficiency_diagnostics"]
    # one-pair-at-a-time check, positions flat at every period end
    for last in ("2017-12-29", "2020-12-31"):
        assert L.loc[L["date"] == last, "n_pairs"].iloc[0] == 0
    # never overwrite a published run
    with pytest.raises(FileExistsError):
        run_universe(root, "expanded", "synthetic-run-2")


def test_flagged_dividend_ticker_reported_separately(tmp_path):
    root0 = make_project(tmp_path / "probe")
    L0 = run_universe(root0, "primary", "probe")
    first = pd.read_csv(Path(L0["out"]) / "trades.csv").iloc[0]
    cal = pd.bdate_range("2009-01-02", "2025-12-31")
    mid = int((cal.get_loc(pd.Timestamp(first["entry_date"])) + cal.get_loc(pd.Timestamp(first["exit_date"]))) // 2)
    root = make_project(tmp_path / "proj", divs={("XX", mid): 0.25})
    r = run_universe(root, "primary", "synthetic-div")
    fl = pd.read_csv(Path(r["out"]) / "flagged_dividends_by_leg.csv")
    assert (fl["ticker"] == "XX").any() and fl["dividend_cash"].abs().sum() > 0
    m = json.loads((Path(r["out"]) / "metrics.json").read_text())
    assert m["dividends_flagged_vs_other"]["flagged"] != 0 and "not independently verified" in m["dividends_flagged_vs_other"]["note"]


def test_missing_price_run_is_never_published_as_final(tmp_path):
    root0 = make_project(tmp_path / "probe")
    P = run_universe(root0, "expanded", "probe")
    tr = pd.read_csv(Path(P["out"]) / "trades.csv").iloc[0]
    cal = pd.bdate_range("2009-01-02", "2025-12-31")
    ex_idx = int(cal.get_loc(pd.Timestamp(tr["exit_date"])))
    root = make_project(tmp_path / "proj", missing_xx_at=[ex_idx, ex_idx + 1, ex_idx + 2])
    r = run_universe(root, "expanded", "synthetic-missing")
    assert r["status"] in ("incomplete_unresolved_orphan", "halted_incomplete")
    out = Path(r["out"])
    assert out.parent.name == "phase4_nonfinal" and not (root / "results/phase4").exists()
    assert "NOT FINAL" in (out / "STATUS.txt").read_text()
    m = json.loads((out / "metrics.json").read_text())
    assert {v for k, v in m["reliability"].items() if k not in M.PATH_DEPENDENT} == {"diagnostic_only"}
    assert {m["reliability"][k] for k in M.PATH_DEPENDENT} == {"suppressed"}        # stale-marked valuation: suppressed
    assert_suppressed_fields_absent(m)
    assert "total_return" in m["spans"]["all_periods"]["perf"] and "trade_stats" in m["spans"]["all_periods"]      # diagnostics preserved


def test_resolved_orphan_run_is_not_headline_final_and_metrics_suppressed(tmp_path):
    root0 = make_project(tmp_path / "probe")
    P = run_universe(root0, "expanded", "probe")
    tr = pd.read_csv(Path(P["out"]) / "trades.csv").iloc[0]
    cal = pd.bdate_range("2009-01-02", "2025-12-31")
    ex_idx = int(cal.get_loc(pd.Timestamp(tr["exit_date"])))
    root = make_project(tmp_path / "proj", missing_xx_at=[ex_idx, ex_idx + 1])
    r = run_universe(root, "expanded", "synthetic-resolved")
    assert r["status"] == "completed_with_resolved_orphan_events"
    out = Path(r["out"])
    assert out.parent.name == "phase4_nonfinal" and not (root / "results/phase4").exists()
    m = json.loads((out / "metrics.json").read_text())
    assert m["reliability"]["sharpe"] == "suppressed" and m["reliability"]["realised_trade_pnl"] == "valid"
    assert m["label"].startswith("Contains stale-marked")
    assert_suppressed_fields_absent(m)                                    # D15d: omitted, not merely labelled
    ap = m["spans"]["all_periods"]
    assert {"total_return", "annualised_return", "n_sessions"} <= set(ap["perf"])          # valid families remain
    assert ap["trade_stats"]["n_trades"] > 0 and "net_pnl" in ap["trade_stats"] and "turnover_annualised" in ap
    assert "benchmarks" in ap and "dividends_flagged_vs_other" in m


def test_tampered_phase4_config_blocks_run(tmp_path):
    root = make_project(tmp_path / "proj")
    p = root / "config/phase4.yaml"
    p.write_text(p.read_text().replace("slippage_bps_per_side: 5.0", "slippage_bps_per_side: 6.0"))
    with pytest.raises(Exception):
        run_universe(root, "expanded", "tamper")


def test_reconciliation_with_dividends_and_spinoff_schedule(tmp_path):
    root0 = make_project(tmp_path / "probe")
    P = run_universe(root0, "expanded", "probe")
    tr = pd.read_csv(Path(P["out"]) / "trades.csv").iloc[0]
    cal = pd.bdate_range("2009-01-02", "2025-12-31")
    e, x = cal.get_loc(pd.Timestamp(tr["entry_date"])), cal.get_loc(pd.Timestamp(tr["exit_date"]))
    divs = {("XX", int(e + 2)): 0.30, ("YY", int(e + 3)): 0.20}
    root = make_project(tmp_path / "proj", divs=divs)
    r = run_universe(root, "expanded", "synthetic-recon")
    rec = pd.read_csv(Path(r["out"]) / "reconciliation_5bp_by_leg.csv")
    assert len(rec) > 0 and rec["within_tolerance"].all() and rec["reinvested_vs_tr_bps"].abs().max() < 5.0
    assert (rec["cash_vs_tr_bps"].abs() >= 0).all()                     # convention gap reported, not an error
    legs = pd.read_csv(Path(r["out"]) / "legs.csv")
    assert legs["dividend_cash"].abs().sum() > 0
    # a scheduled spin-off ex-date inside the first trade forces the exit at ex-1 with reason forced_spinoff
    ex = int(e + 10)
    root2 = make_project(tmp_path / "proj2", spinoff_xx_ex=ex)
    r2 = run_universe(root2, "expanded", "synthetic-spin")
    t2 = pd.read_csv(Path(r2["out"]) / "trades.csv").iloc[0]
    assert t2["exit_reason"] == "forced_spinoff" and pd.Timestamp(t2["exit_date"]) == cal[ex - 1]
    assert r2["status"] == "completed"


def test_reports_carry_diagnostics_registry_and_per_pair_tables(tmp_path):
    root = make_project(tmp_path / "proj")
    r = run_universe(root, "expanded", "synthetic-diag")
    out = Path(r["out"])
    m = json.loads((out / "metrics.json").read_text())
    ce = m["spans"]["all_periods"]["capital_efficiency_diagnostics"]
    assert {"R_G_pnl_per_gross_dollar_session", "avg_gross_frac", "max_gross_frac", "max_abs_net_frac"} <= set(ce)
    assert m["spans"]["all_periods"]["turnover_annualised"] > 0 and m["windows"]["available"] == 3
    T = pd.read_csv(out / "trades.csv")
    assert {"realised_ratio_x_over_y", "ratio_deviation_from_beta", "max_leg_participation"} <= set(T.columns)
    assert (out / "by_pair.csv").is_file() and (out / "by_window.csv").is_file()
    reg = [json.loads(l) for l in (root / "results/phase4_registry.jsonl").read_text().splitlines()]
    assert [r["record_type"] for r in reg] == ["execution_reserved", "execution"]                  # D21 protocol: reserve, then complete
    assert reg[1]["configurations_examined"] == 1 and reg[1]["purpose"] == "baseline_only_phase4"
    assert reg[0]["reservation_id"] == reg[1]["reservation_id"] and reg[1]["recovered_completion"] is False


def test_registry_counts_execution_rounds_separately_from_configurations_examined(tmp_path):
    """Audit MJ-3: an unregistered earlier round counts as an execution; one configuration stays one configuration."""
    root = make_project(tmp_path / "proj")
    reg = root / "results/phase4_registry.jsonl"
    reg.parent.mkdir(exist_ok=True)
    reg.write_text(json.dumps({"record_type": "unregistered_execution_round", "execution_round": 1}) + "\n")
    run_universe(root, "primary", "run-A")
    run_universe(root, "expanded", "run-A")                                   # same round, second universe
    rows = [json.loads(l) for l in reg.read_text().splitlines()]
    ex = [r for r in rows if r.get("record_type") == "execution"]
    assert len(ex) == 2 and {r["universe"] for r in ex} == {"primary", "expanded"}
    assert len([r for r in rows if r.get("record_type") == "execution_reserved"]) == 2
    for r in ex:
        assert r["execution_round"] == 2 and r["unregistered_prior_rounds"] == 1
        assert r["execution_rounds_total_including_this"] == 2
        assert r["configurations_examined"] == 1 and "not the number of executions" in r["configurations_examined_semantics"]


def test_registry_context_second_registered_round_is_round_three_with_still_one_configuration(tmp_path):
    from statarb.backtest.phase4_run import registry_context
    reg = tmp_path / "r.jsonl"
    rows = [{"record_type": "unregistered_execution_round"},
            {"record_type": "execution", "run_id": "A", "config_phase4_sha256": "c1"},
            {"record_type": "execution", "run_id": "A", "config_phase4_sha256": "c1"}]
    reg.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    c = registry_context(reg, "B", "c1")
    assert c["execution_round"] == 3 and c["execution_rounds_total_including_this"] == 3 and c["configurations_examined"] == 1
    assert registry_context(reg, "B", "c2")["configurations_examined"] == 2                # a different config is a second configuration
    assert registry_context(reg, "A", "c1")["execution_round"] == 2                         # the second universe of round A


# ---- audit MJ-2: production execution path -------------------------------------------------------------------------------
import hashlib

from statarb.strategy.phase4_config import Phase4ConfigError


def _rewrite_sidecar(root):
    p = root / "config/phase4.yaml"
    (root / "config/phase4.yaml.sha256").write_text(hashlib.sha256(p.read_bytes()).hexdigest() + "  phase4.yaml\n")


def test_production_run_rejects_coordinated_edit_of_phase4_yaml_and_its_sha256_sidecar(tmp_path):
    root = make_project(tmp_path / "proj")
    p = root / "config/phase4.yaml"
    p.write_text(p.read_text().replace("slippage_bps_per_side: 5.0", "slippage_bps_per_side: 6.0"))
    _rewrite_sidecar(root)                                                   # attacker keeps the sidecar consistent
    with pytest.raises(Phase4ConfigError):
        run_universe(root, "expanded", "coordinated")
    assert not (root / "results/phase4").exists() and not (root / "results/phase4_nonfinal").exists()


def test_production_run_rejects_a_valid_but_unapproved_file_even_with_matching_sidecar(tmp_path):
    root = make_project(tmp_path / "proj")
    p = root / "config/phase4.yaml"
    p.write_text(p.read_text() + "\n# an extra comment: validates, but is not the approved file\n")
    _rewrite_sidecar(root)
    with pytest.raises(Phase4ConfigError, match="not the approved Revision 4"):
        run_universe(root, "expanded", "unapproved")


def test_production_run_rejects_phase6_keys_and_evaluation_changes_even_when_hashes_are_rewritten(tmp_path):
    for old, new in (("min_trades_meaningful: 30", "min_trades_meaningful: 1"),
                     ("newey_west_lag: 5", "newey_west_lag: 0"),
                     ("signal:\n", "experiments:\n  entry_z: [1.5, 2.0]\nsignal:\n")):
        root = make_project(tmp_path / f"p{abs(hash(old))}")
        p = root / "config/phase4.yaml"
        assert old in p.read_text()
        p.write_text(p.read_text().replace(old, new))
        _rewrite_sidecar(root)
        with pytest.raises(Phase4ConfigError):
            run_universe(root, "expanded", "edit")


def test_production_run_requires_the_preregistered_base_config_and_its_recorded_hash(tmp_path):
    root = make_project(tmp_path / "a")
    (root / "config/config.yaml").unlink()
    with pytest.raises(Exception):
        run_universe(root, "expanded", "no-base")
    root = make_project(tmp_path / "b")
    c = root / "config/config.yaml"
    c.write_text(c.read_text().replace("slippage_bps_per_side: 5.0", "slippage_bps_per_side: 6.0")) if "slippage_bps_per_side: 5.0" in c.read_text() else c.write_text(c.read_text() + "\n# edited\n")
    with pytest.raises(RuntimeError, match="differs from the hash recorded"):                # base edited, manifest not
        run_universe(root, "expanded", "edited-base")
    root = make_project(tmp_path / "c")
    man = root / "results/phase3b/run_manifest.json"
    d = json.loads(man.read_text())
    d.pop("inputs_sha256_after")
    man.write_text(json.dumps(d))
    with pytest.raises(RuntimeError, match="differs from the hash recorded"):                # no recorded base hash at all
        run_universe(root, "expanded", "no-record")


def test_published_manifest_records_the_effective_evaluation_parameters_and_the_anchor(tmp_path):
    from statarb.strategy.phase4_config import APPROVED_PHASE4_CONFIG_SHA256
    root = make_project(tmp_path / "proj")
    r = run_universe(root, "expanded", "manifest")
    man = json.loads((Path(r["out"]) / "run_manifest.json").read_text())
    assert man["config_phase4_anchor_sha256"] == APPROVED_PHASE4_CONFIG_SHA256 == man["config_phase4_sha256"]
    assert man["evaluation_parameters"]["min_trades_meaningful"] == 30 and man["evaluation_parameters"]["newey_west_lag"] == 5
    assert man["evaluation_parameters"]["causal_beta_lookback_sessions"] == 252 and man["missing_data"]["max_consecutive_missing_sessions"] == 3


# ---- N4 (closure pass): exposure-family suppression, tested directly on the published metrics.json ----
EXPOSURE_KEYS = ("avg_gross_frac", "avg_gross_frac_invested_sessions", "fraction_invested", "R_G_pnl_per_gross_dollar_session",
                 "R_G_annualised_x252", "max_gross_frac", "max_abs_net_frac", "max_open_pairs")


def _all_keys(node):
    if isinstance(node, dict):
        for k, v in node.items():
            yield k
            yield from _all_keys(v)
    elif isinstance(node, list):
        for v in node:
            yield from _all_keys(v)


def _missing_runs(tmp_path, n_missing):
    root0 = make_project(tmp_path / "probe")
    P = run_universe(root0, "expanded", "probe")
    tr = pd.read_csv(Path(P["out"]) / "trades.csv").iloc[0]
    ex_idx = int(pd.bdate_range("2009-01-02", "2025-12-31").get_loc(pd.Timestamp(tr["exit_date"])))
    clean = json.loads((Path(P["out"]) / "metrics.json").read_text())
    root = make_project(tmp_path / "proj", missing_xx_at=[ex_idx + i for i in range(n_missing)])
    r = run_universe(root, "expanded", "synthetic-missing")
    return clean, json.loads((Path(r["out"]) / "metrics.json").read_text()), r


@pytest.mark.parametrize("n_missing, expected_status", [
    (2, {"completed_with_resolved_orphan_events"}),                                   # resolved orphan
    (3, {"incomplete_unresolved_orphan", "halted_incomplete"}),                       # incomplete
])
def test_exposure_family_suppressed_fields_are_absent_from_the_published_metrics_file(tmp_path, n_missing, expected_status):
    clean, m, r = _missing_runs(tmp_path, n_missing)
    assert r["status"] in expected_status
    # positive control: the same eight exposure fields ARE published (with values) when the family is valid
    for span in ("all_periods",):
        diag = clean["spans"][span]["capital_efficiency_diagnostics"]
        assert all(k in diag for k in EXPOSURE_KEYS), "control run must publish every exposure field"
    assert clean["reliability"]["exposure_statistics"] == "valid"
    # the family is classified suppressed ...
    assert m["reliability"]["exposure_statistics"] == "suppressed"
    # ... and every one of its fields is gone from every span of the published file (not merely labelled)
    for span_name, span in m["spans"].items():
        diag = span.get("capital_efficiency_diagnostics", {})
        for k in EXPOSURE_KEYS:
            assert k not in diag, f"{span_name}: exposure field {k} still published"
    published_keys = set(_all_keys(m["spans"]))
    assert not published_keys & set(EXPOSURE_KEYS)
    text = json.dumps(m["spans"])
    for k in EXPOSURE_KEYS:
        assert k not in text
    removed = m["omitted_metric_fields"]["fields"]
    for k in EXPOSURE_KEYS:
        assert any(f.endswith(f"capital_efficiency_diagnostics.{k}") for f in removed)         # and the omission is itemised
    # unaffected diagnostics are preserved
    assert "n_trades" in m["spans"]["all_periods"]["trade_stats"] and "total_return" in m["spans"]["all_periods"]["perf"]
