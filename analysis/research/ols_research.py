"""Search for a better OLS forecasting model of the monthly Greek 10Y yield change.

Run from the repo root (after `python analysis/research/get_data.py` once):
    python analysis/research/ols_research.py

Same rules as analysis/ols_selection.py:
- only the estimation window is used (targets up to 2020-04, before main's
  78-month evaluation window); an assert checks this
- every regressor is known at the end of month t (the forecast origin)
- validation: expanding window, refit at each origin, targets 2015-02..2020-04

Steps:
1. Load the data
2. Build the target and the candidate regressors
3. ADF test on every regressor
4. Evaluate a pre-specified list of candidate models
5. The averaging effect, shown on the Bund (where daily data exist)
6. Reference only: contemporaneous (conditional) regressors
7. Rolling-window check of the best in-sample model
8. The 2012 PSI bond exchange as a series break; recommended model
9. h = 3 check
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_breusch_godfrey
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.stattools import adfuller

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from horserace import DEFAULT_EVAL, load_data  # noqa: E402

OUT = ROOT / "analysis" / "research" / "output"
OUT.mkdir(parents=True, exist_ok=True)
FIRST_FIT_END = "2014-12-01"  # first validation origin is 2015-01

# Step 1: Load the data ----------------------------------------------------
y, _ = load_data()
raw = pd.read_csv(ROOT / "data" / "fred_raw.csv", parse_dates=["date"], index_col="date")
cand = pd.read_csv(ROOT / "data" / "ols_candidates.csv", parse_dates=["date"], index_col="date")
mon = pd.read_csv(ROOT / "data" / "research_monthly.csv", parse_dates=["date"], index_col="date")
day = pd.read_csv(ROOT / "data" / "research_daily.csv", parse_dates=["date"], index_col="date")

EST_END = y.index[-DEFAULT_EVAL - 1]  # 2020-04
LAST_ORIGIN = EST_END - pd.DateOffset(months=1)  # target y(t+1) must be <= EST_END
print(f"estimation window ends {EST_END:%Y-%m}, last origin {LAST_ORIGIN:%Y-%m}")

# Daily series -> monthly average and last trading day of the month
day_avg = day.resample("MS").mean()
day_last = day.resample("MS").last()

# Step 2: Target and regressors (row t = forecast origin) -------------------
X = pd.DataFrame(index=y.index)
X["target"] = y.shift(-1) - y  # dy(t+1)
X["dy_lag1"] = y.diff()  # dy(t)
X["dy_lag2"] = y.diff().shift(1)  # dy(t-1)
X["d_bund"] = raw["de10y_yield_pct"].diff()
X["d_ecb"] = cand["ecb_dfr_pct"].diff()
X["d_italy"] = mon["it10y"].diff()
X["d_spain"] = mon["es10y"].diff()
X["d_portugal"] = mon["pt10y"].diff()
X["d_ireland"] = mon["ie10y"].diff()
X["spread_bund"] = y - raw["de10y_yield_pct"]  # level
X["d_esi"] = mon["gr_esi"].diff().shift(1)  # sentiment, lagged one month to be safe
X["d_sovciss"] = day_avg["gr_sovciss_d"].diff()
# Averaging effect: end-of-month value minus the month's average, both known at t
X["gap_bund"] = day_last["bund10y_d"] - day_avg["bund10y_d"]
X["gap_sovciss"] = day_last["gr_sovciss_d"] - day_avg["gr_sovciss_d"]
X["gap_ea_all"] = day_last["ea_all10y_d"] - day_avg["ea_all10y_d"]  # from 2004-09

E = X.loc[:LAST_ORIGIN]

# Step 3: ADF on each regressor (estimation window) -------------------------
adf = pd.Series(
    {c: adfuller(E[c].dropna(), autolag="AIC")[1] for c in E.columns}, name="ADF p"
)
print("\nADF p-values (H0 unit root):\n", adf.round(4).to_string())
adf.to_csv(OUT / "adf.csv", float_format="%.4f")


# Step 4: Candidate models ---------------------------------------------------
def max_vif(exog):
    if exog.shape[1] < 3:
        return 1.0
    return max(variance_inflation_factor(exog.values, i) for i in range(1, exog.shape[1]))


def validate(d, cols, first_fit_end=FIRST_FIT_END, window=None):
    """Expanding (or rolling) one-step forecasts; returns model and naive errors."""
    preds = {}
    for t in d.loc[first_fit_end:].index:
        train = d.loc[: t - pd.DateOffset(months=1)]  # targets known at t
        if window:
            train = train.iloc[-window:]
        res = sm.OLS(train["target"], sm.add_constant(train[cols])).fit()
        preds[t] = res.predict(sm.add_constant(d.loc[[t], cols], has_constant="add"))[t]
    preds = pd.Series(preds)
    actual = d.loc[preds.index, "target"]
    return actual - preds, actual  # naive forecasts zero change, so its error = actual


def dm_test(e_model, e_naive):
    """Diebold-Mariano, squared loss, h = 1: t-test on the loss differential."""
    dl = e_model**2 - e_naive**2
    t = dl.mean() / (dl.std(ddof=1) / np.sqrt(len(dl)))
    return t, 2 * (1 - stats.norm.cdf(abs(t)))


def evaluate(name, cols, start=None, first_fit_end=FIRST_FIT_END, window=None, note=""):
    d = E[["target"] + cols].dropna()
    if start:
        d = d.loc[start:]
    exog = sm.add_constant(d[cols])
    res = sm.OLS(d["target"], exog).fit()
    e_m, e_n = validate(d, cols, first_fit_end, window)
    dm_t, dm_p = dm_test(e_m, e_n)
    return {
        "model": name,
        "regressors": " + ".join(cols),
        "sample": f"{d.index[0]:%Y-%m}..{d.index[-1]:%Y-%m}",
        "N": int(res.nobs),
        "R2": res.rsquared,
        "adj_R2": res.rsquared_adj,
        "BIC": res.bic,
        "BG4_p": acorr_breusch_godfrey(res, nlags=4)[1],
        "BG12_p": acorr_breusch_godfrey(res, nlags=12)[1],
        "max_VIF": max_vif(exog),
        "max_ADF_p": adf[cols].max(),
        "n_val": len(e_m),
        "val_RMSE_ratio": np.sqrt((e_m**2).mean() / (e_n**2).mean()),
        "DM_t": dm_t,
        "DM_p": dm_p,
        "note": note,
    }


AR = ["dy_lag1", "dy_lag2"]
MODELS = [
    ("A0 baseline (current)", AR + ["d_bund", "d_ecb"], {}),
    ("A1 averaging gaps: Bund + Greek SovCISS", AR + ["gap_bund", "gap_sovciss"], {}),
    ("A2 averaging gaps + d_bund", AR + ["d_bund", "gap_bund", "gap_sovciss"], {}),
    ("A3 averaging gap: EA all-bond curve (from 2004-09)", AR + ["d_bund", "gap_ea_all"], {}),
    ("B1 periphery: Bund + Portugal", AR + ["d_bund", "d_portugal"], {}),
    ("B2 periphery: Italy + Portugal + Ireland", AR + ["d_italy", "d_portugal", "d_ireland"], {}),
    ("B3 periphery: Bund + Italy + Portugal", AR + ["d_bund", "d_italy", "d_portugal"], {}),
    ("B4 baseline + Portugal", AR + ["d_bund", "d_ecb", "d_portugal"], {}),
    ("C1 baseline + spread level (ECM-type)", AR + ["d_bund", "d_ecb", "spread_bund"], {}),
    ("C2 sentiment + stress", AR + ["d_esi", "d_sovciss"], {}),
    ("C3 baseline + sentiment", AR + ["d_bund", "d_ecb", "d_esi"], {}),
    ("D1 baseline, post-2012 sample", AR + ["d_bund", "d_ecb"],
     {"start": "2013-01-01", "first_fit_end": "2016-12-01",
      "note": "validation 2017-01..2020-03"}),
    ("D2 Bund + Portugal, post-2012 sample", AR + ["d_bund", "d_portugal"],
     {"start": "2013-01-01", "first_fit_end": "2016-12-01",
      "note": "validation 2017-01..2020-03"}),
]
table = pd.DataFrame([evaluate(n, c, **kw) for n, c, kw in MODELS])
table.to_csv(OUT / "candidates.csv", index=False, float_format="%.4f")
show = ["model", "N", "R2", "adj_R2", "BIC", "BG4_p", "BG12_p", "max_VIF", "max_ADF_p",
        "val_RMSE_ratio", "DM_p"]
print("\n", table[show].round(3).to_string(index=False))

# Step 5: Averaging effect on the Bund --------------------------------------
# The OECD/ECB monthly yields are averages of daily yields. For the Bund we have
# daily data, so we can show how much of next month's change in the monthly
# average is already known at the end of month t: the gap between the last
# daily value and the month's average (Working 1960).
dB = (raw["de10y_yield_pct"].shift(-1) - raw["de10y_yield_pct"]).rename("target")
bund = pd.concat([dB, X["gap_bund"], raw["de10y_yield_pct"].diff().rename("d_bund")],
                 axis=1).loc[:LAST_ORIGIN].dropna()
r_gap = sm.OLS(bund["target"], sm.add_constant(bund[["gap_bund"]])).fit()
r_ar = sm.OLS(bund["target"], sm.add_constant(bund[["d_bund"]])).fit()
e_m, e_n = validate(bund, ["gap_bund"])
bund_demo = pd.Series({
    "R2, dBund(t+1) on gap_bund(t)": r_gap.rsquared,
    "gap coefficient (theory: about 1)": r_gap.params["gap_bund"],
    "R2, dBund(t+1) on dBund(t) only": r_ar.rsquared,
    "validation RMSE ratio vs naive": np.sqrt((e_m**2).mean() / (e_n**2).mean()),
    "DM p vs naive": dm_test(e_m, e_n)[1],
})
print("\nAveraging effect, Bund:\n", bund_demo.round(3).to_string())
bund_demo.to_csv(OUT / "bund_averaging_demo.csv", header=["value"], float_format="%.4f")

# Step 6: Reference only, contemporaneous regressors (conditional forecast) ---
# dy(t+1) explained by Bund, Italy, Portugal changes in month t+1 itself.
# NOT a forecast: these are unknown at t. Shown only to size the ceiling.
C = pd.DataFrame({
    "target": X["target"],
    "d_bund_next": X["d_bund"].shift(-1),
    "d_italy_next": X["d_italy"].shift(-1),
    "d_portugal_next": X["d_portugal"].shift(-1),
}).loc[:LAST_ORIGIN].dropna()
r_c = sm.OLS(C["target"], sm.add_constant(C.drop(columns="target"))).fit()
print(f"\nContemporaneous (conditional) R2 = {r_c.rsquared:.3f}, adj {r_c.rsquared_adj:.3f}")
pd.Series({"R2": r_c.rsquared, "adj_R2": r_c.rsquared_adj, "N": r_c.nobs}).to_csv(
    OUT / "contemporaneous_reference.csv", header=["value"], float_format="%.4f")

# Step 7: Rolling windows for the best in-sample model (B1) ------------------
roll = {}
for name, cols in [("A0 baseline", AR + ["d_bund", "d_ecb"]),
                   ("B1 Bund + Portugal", AR + ["d_bund", "d_portugal"])]:
    d = E[["target"] + cols].dropna()
    for w in (24, 36, 60, 120, None):
        e_m, e_n = validate(d, cols, window=w)
        roll[(name, w or "expanding")] = np.sqrt((e_m**2).mean() / (e_n**2).mean())
roll = pd.Series(roll).unstack()
print("\nValidation RMSE ratio by window length:\n", roll.round(3).to_string())
roll.to_csv(OUT / "rolling_windows.csv", float_format="%.4f")

# Step 8: The 2012 PSI bond exchange as a series break ------------------------
# On 9-12 March 2012 almost all Greek bonds were swapped for new ones (PSI). The
# March 2012 monthly average mixes the old and the new benchmark bond, so the
# change for March 2012 (-10.2 pp) is a break in the series, not a market move a
# forecaster could learn from. It has Cook's distance 3.7 in model B1 and alone
# creates the "Portugal effect" there. Treatment: set dy(2012-03) to missing, so
# every row that uses it (as target or as a lag) drops out. This is a data
# decision taken from the bond history, not from the fit, and it does not touch
# the validation or evaluation windows.
dy_clean = y.diff()
dy_clean.loc["2012-03-01"] = np.nan
Xc = X.copy()
Xc["target"] = dy_clean.shift(-1)
Xc["dy_lag1"] = dy_clean
Xc["dy_lag2"] = dy_clean.shift(1)
# Common sample for every model: drop the rows touched by the break up to 2 lags
E_full = E
E = Xc.loc[:LAST_ORIGIN].drop(pd.to_datetime(["2012-02-01", "2012-03-01", "2012-04-01"]))

PSI_MODELS = [
    ("P0 baseline regressors, PSI break removed", AR + ["d_bund", "d_ecb"], {}),
    ("P1 dy(t) only, PSI break removed (not allowed: no economic regressor)",
     ["dy_lag1"], {}),
    ("P2 dy(t) + ECB + Portugal, PSI break removed", ["dy_lag1", "d_ecb", "d_portugal"], {}),
    ("P3 dy lags + ECB + Portugal, PSI break removed", AR + ["d_ecb", "d_portugal"], {}),
    ("P4 dy lags + Bund + Portugal, PSI break removed", AR + ["d_bund", "d_portugal"], {}),
    ("P5 dy lags + Bund + Spain + Portugal, PSI break removed",
     AR + ["d_bund", "d_spain", "d_portugal"], {}),
    ("P6 dy(t) + averaging gaps, PSI break removed",
     ["dy_lag1", "gap_bund", "gap_sovciss"], {}),
]
# Stress-dependent momentum: dy(t) times the Greek sovereign stress index,
# centred at the index midpoint 0.5 (a fixed number, not estimated) to limit VIF.
# Rationale: in stress, forced selling and slow information flow make moves persist.
# The stress index is lagged one month (average of month t-1): the ECB's release
# timing for past daily SovCISS values is not documented, so we stay on the safe side.
# (With the month-t average instead: adj R2 0.239, validation ratio 1.050.)
Xc["dy_x_stress"] = Xc["dy_lag1"] * (day_avg["gr_sovciss_d"].shift(1) - 0.5)
E["dy_x_stress"] = Xc["dy_x_stress"]
adf["dy_x_stress"] = adfuller(E["dy_x_stress"].dropna(), autolag="AIC")[1]
PSI_MODELS.append(("P7 P2 + stress-dependent momentum, PSI break removed",
                   ["dy_lag1", "dy_x_stress", "d_ecb", "d_portugal"], {}))
psi_table = pd.DataFrame([evaluate(n, c, **kw) for n, c, kw in PSI_MODELS])
psi_table.to_csv(OUT / "candidates_psi_break.csv", index=False, float_format="%.4f")
print("\nPSI break removed:\n", psi_table[show].round(3).to_string(index=False))

# Recommended model: P2 (passes BG(4) both with the standard test and with
# residual lags aligned to the calendar across the removed months).
# Higher-R2 option: P7 (lowest BIC of the sets passing the standard BG(4), but it
# fails the calendar-aligned BG(4)). Full output with HAC standard errors for both.
best = ["dy_lag1", "d_ecb", "d_portugal"]
p7 = ["dy_lag1", "dy_x_stress", "d_ecb", "d_portugal"]


def bg_calendar(d, cols, p):
    """BG with residual lags matched by calendar month (missing lag = 0), HC1 Wald."""
    res = sm.OLS(d["target"], sm.add_constant(d[cols])).fit()
    u = res.resid.reindex(pd.date_range(d.index[0], d.index[-1], freq="MS"))
    lags = pd.concat([u.shift(k).rename(f"u{k}") for k in range(1, p + 1)], axis=1)
    aux_x = pd.concat([d[cols], lags.loc[d.index].fillna(0)], axis=1)
    aux = sm.OLS(res.resid, sm.add_constant(aux_x)).fit(cov_type="HC1")
    return float(aux.wald_test(", ".join(f"u{k} = 0" for k in range(1, p + 1)),
                               scalar=True).pvalue)


for name, cols in [("P2", best), ("P7", p7)]:
    d = E[["target"] + cols].dropna()
    res_hac = sm.OLS(d["target"], sm.add_constant(d[cols])).fit(
        cov_type="HAC", cov_kwds={"maxlags": 12})
    print(f"\n{name}:", res_hac.summary())
    print(f"{name} calendar-aligned BG(4) p = {bg_calendar(d, cols, 4):.3f},"
          f" BG(12) p = {bg_calendar(d, cols, 12):.3f}")
    pd.DataFrame({"coef": res_hac.params, "HAC_se": res_hac.bse, "HAC_p": res_hac.pvalues}
                 ).to_csv(OUT / f"{name}_coefficients.csv", float_format="%.4f")
d = E[["target"] + best].dropna()

# Where does the R2 come from? Same model by sub-period
sub = {}
for a, b in [("2001-01", "2009-12"), ("2010-01", "2012-12"), ("2013-01", "2020-03")]:
    s = d.loc[a:b]
    r = sm.OLS(s["target"], sm.add_constant(s[best])).fit()
    sub[f"{a}..{b}"] = {"N": r.nobs, "R2": r.rsquared, **r.params.add_prefix("b_")}
sub = pd.DataFrame(sub).T
print("\nRecommended model by sub-period:\n", sub.round(3).to_string())
sub.to_csv(OUT / "recommended_subperiods.csv", float_format="%.4f")

# Step 9: h = 3, direct forecasts (target y(t+3) - y(t), train on targets known at t)
h3 = {}
for name, cols, dyser in [("A0 baseline", AR + ["d_bund", "d_ecb"], y.diff()),
                          ("P2 recommended, PSI break removed", best, dy_clean),
                          ("P7, PSI break removed", p7, dy_clean)]:
    t3 = dyser.shift(-1) + dyser.shift(-2) + dyser.shift(-3)  # NaN if it spans the break
    base = Xc if dyser is dy_clean else X
    d3 = pd.concat([t3.rename("target"), base[cols]], axis=1).dropna()
    d3 = d3.loc[: EST_END - pd.DateOffset(months=3)]
    preds = {}
    for t in d3.loc[FIRST_FIT_END:].index:
        train = d3.loc[: t - pd.DateOffset(months=3)]
        r = sm.OLS(train["target"], sm.add_constant(train[cols])).fit()
        preds[t] = r.predict(sm.add_constant(d3.loc[[t], cols], has_constant="add"))[t]
    preds = pd.Series(preds)
    act = d3.loc[preds.index, "target"]
    full = sm.OLS(d3["target"], sm.add_constant(d3[cols])).fit()
    h3[name] = {"R2": full.rsquared,
                "val_RMSE_ratio": np.sqrt(((act - preds) ** 2).mean() / (act**2).mean())}
h3 = pd.DataFrame(h3).T
print("\nh = 3 (direct):\n", h3.round(3).to_string())
h3.to_csv(OUT / "h3.csv", float_format="%.4f")

# Self-check: no target month after the estimation window was used
assert E.index.max() + pd.DateOffset(months=1) <= EST_END
assert E_full.index.max() + pd.DateOffset(months=1) <= EST_END
print(f"\nOutputs in {OUT}")
