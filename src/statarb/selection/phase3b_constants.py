"""Named constants for Phase 3B (approved specification, revision 6, section 9).

These are algorithmic clarifications and deliberately NOT config keys (config.yaml is unchanged). The thresholds
3, 60, 12, 0.30 and 20 are read from config.yaml (selection.half_life_min_days, half_life_max_days, min_zero_crossings,
max_hedge_ratio_drift, max_pairs).
"""
RTOL = 1e-8                    # alpha/beta refit comparison (numpy.isclose semantics)
ATOL = 1e-10
MIN_FORMATION_OBS = 504        # valid formation observations required
MIN_HALF_OBS = 252             # valid observations required in each half
HL_REGRESSION_OBS = 503        # observations of  ds_t = a + b*s_(t-1)
BETA_NEAR_ZERO = 1e-8          # abs(beta_half1) <= this is invalid
OOS_REQUIRED_OBS = 126         # trading-window observations required for OOS persistence
EG_P_RTOL = 1e-12              # eg_p_adjusted must equal p_adj_bonferroni2

# Audited Phase 3A content (documentation of the reviewed run; compared with, never forced onto, the recomputed counts).
AUDITED_FDR_CANDIDATES = {"primary": 23, "expanded": 30}

UNIVERSES = ("primary", "expanded")
PERIODS = ("train", "validation", "test")
SCOPES = PERIODS + ("all_periods",)
IVV_SPY_PAIR = "IVV|SPY"       # the single pair removed in the descriptive sensitivity (section 6.2)
COUNT_UNIT = "pair_window_observation"

NOT_EVALUATED = "not_evaluated_obs_invalid"   # status of a metric that cannot be computed because S1 failed (not a filter failure)
