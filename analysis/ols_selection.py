"""OLS regressor selection for the monthly change in the Greek 10Y yield.

Run from the repo root: python analysis/ols_selection.py

Uses ONLY the estimation window (everything before main's default evaluation
window, horserace.DEFAULT_EVAL), so the choice does not look at evaluation data
(brief 2.3). Every regressor is known at the forecast origin (end of month t).

Steps:
1. Load the data (download the extra FRED series once, then use the CSV)
2. Build the target and the candidate regressors
3. ADF test on each candidate
4. Try every candidate set: in-sample diagnostics + validation forecasts
5. Keep the sets that pass BG, VIF and ADF, rank by validation RMSE vs naive
6. Full diagnostics of the winner
7. Robustness checks of the winner
"""

import sys
from datetime import date
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import (
    acorr_breusch_godfrey,
    het_white,
    linear_reset,
)
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.tsa.stattools import adfuller

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from horserace import DEFAULT_EVAL, load_data  # noqa: E402

OUT = ROOT / "analysis" / "output"
OUT.mkdir(parents=True, exist_ok=True)

# Validation slice inside the estimation window (forecast targets)
FIRST_FIT_END = "2014-12-01"  # first model is fitted on 2001-2014
ALT_FIRST_FIT_END = "2012-12-01"  # robustness: validation from 2013-01

# Step 1: Load the data -------------------------------------------------
# Extra FRED series (no API key). Daily series are averaged to monthly,
# like the OECD monthly-average yields.
EXTRA = {
    "it10y_yield_pct": "IRLTLT01ITM156N",  # Italy 10Y yield (contagion)
    "baa_spread_pct": "BAA10YM",  # Moody's Baa minus US 10Y (risk)
    "vix": "VIXCLS",  # VIX, daily (risk aversion)
    "ecb_dfr_pct": "ECBDFR",  # ECB deposit facility rate, daily
}
EXTRA_PATH = ROOT / "data" / "ols_candidates.csv"

if not EXTRA_PATH.exists():
    cols = []
    for name, sid in EXTRA.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        s = pd.read_csv(
            url,
            parse_dates=["observation_date"],
            index_col="observation_date",
            na_values=".",
        )[sid]
        cols.append(s.resample("MS").mean().rename(name))
    extra = pd.concat(cols, axis=1).loc["2000-01-01":]
    extra.index.name = "date"
    extra.to_csv(EXTRA_PATH, float_format="%.4f")
    print(f"downloaded {list(EXTRA.values())} on {date.today()}")

raw = pd.read_csv(
    ROOT / "data" / "fred_raw.csv", parse_dates=["date"], index_col="date"
).asfreq("MS")
extra = pd.read_csv(EXTRA_PATH, parse_dates=["date"], index_col="date")
y, _ = load_data()  # main's target: July 2015 interpolated
data = raw.join(extra)
data["y"] = y

# Last month of the estimation window = month before main's evaluation window
EST_END = y.index[-DEFAULT_EVAL - 1]
print(f"estimation window ends {EST_END:%Y-%m} (eval = last {DEFAULT_EVAL})")

# Step 2: Target and candidate regressors --------------------------------
# Row t = forecast origin (end of month t). Target = y(t+h) - y(t).
# Regressors use only what is published by the end of month t:
#   yields, VIX, Baa, ECB rate: month t (market data)
#   HICP inflation: month t-1 (published mid next month)
#   unemployment: month t-2 (published about 2 months late)
X = pd.DataFrame(index=data.index)
X["dy_lag1"] = data["y"].diff()  # change in month t
X["dy_lag2"] = data["y"].diff().shift(1)  # change in month t-1
X["d_bund"] = data["de10y_yield_pct"].diff()
X["d_italy"] = data["it10y_yield_pct"].diff()
X["d_baa"] = data["baa_spread_pct"].diff()
X["d_vix"] = data["vix"].diff()
X["d_ecb"] = data["ecb_dfr_pct"].diff()
X["d_infl"] = data["gr_hicp_annual_rate_pct"].diff().shift(1)
X["d_unemp"] = data["gr_unemployment_pct"].diff().shift(2)
X["spread"] = data["y"] - data["de10y_yield_pct"]  # level, GR minus Bund

AR_OPTIONS = [[], ["dy_lag1"], ["dy_lag1", "dy_lag2"]]
EXOG = ["d_bund", "d_italy", "d_baa", "d_vix", "d_ecb", "d_infl", "d_unemp", "spread"]


def target(h):
    return (data["y"].shift(-h) - data["y"]).rename("target")


def sample(cols, h, last_origin):
    """Rows with target and regressors, target month <= last_origin + h."""
    d = pd.concat([target(h), X[cols]], axis=1).dropna()
    return d.loc[:last_origin]


# Never use a target month after EST_END
last_origin = {h: EST_END - pd.DateOffset(months=h) for h in (1, 3)}

# Step 3: ADF test on each candidate (estimation window) -----------------
adf = pd.DataFrame(
    {
        c: {"ADF p-value": adfuller(X[c].loc[:EST_END].dropna(), autolag="AIC")[1]}
        for c in X.columns
    }
).T
adf.loc["target (dy)", "ADF p-value"] = adfuller(
    target(1).loc[: last_origin[1]].dropna(), autolag="AIC"
)[1]
print("\nADF p-values (H0 unit root):\n", adf.round(4))


# Step 4: Every candidate set --------------------------------------------
def validation_forecasts(
    cols, h=1, first_fit_end=FIRST_FIT_END, window=None, dummies=None
):
    """Expanding (or rolling) window, re-fitted at every origin."""
    d = sample(cols, h, last_origin[h])
    if dummies is not None:
        d = d.join(dummies)
    origins = d.loc[first_fit_end:].index
    preds = {}
    for t in origins:
        train = d.loc[: t - pd.DateOffset(months=h)]  # target known by t
        if window:
            train = train.iloc[-window:]
        xcols = [c for c in d.columns if c != "target"]
        res = sm.OLS(train["target"], sm.add_constant(train[xcols])).fit()
        x_now = d.loc[[t], xcols].copy()
        if dummies is not None:
            x_now[dummies.columns] = 0.0  # impulse dummies are zero ahead
        preds[t] = res.predict(sm.add_constant(x_now, has_constant="add"))[t]
    preds = pd.Series(preds)
    actual = d.loc[origins, "target"]
    return preds, actual


def max_vif(exog):
    if exog.shape[1] < 3:  # const + one regressor
        return 1.0
    return max(
        variance_inflation_factor(exog.values, i) for i in range(1, exog.shape[1])
    )


rows = []
for ar in AR_OPTIONS:
    for k in (2, 3, 4):
        for exo in combinations(EXOG, k):
            cols = ar + list(exo)
            d = sample(cols, 1, last_origin[1])
            exog = sm.add_constant(d[cols])
            res = sm.OLS(d["target"], exog).fit()
            preds, actual = validation_forecasts(cols)
            rmse = np.sqrt(((actual - preds) ** 2).mean())
            rmse_naive = np.sqrt((actual**2).mean())  # naive: no change
            rows.append(
                {
                    "regressors": " + ".join(cols),
                    "n_regressors": len(cols),
                    "N": int(res.nobs),
                    "R2": res.rsquared,
                    "adj_R2": res.rsquared_adj,
                    "BIC": res.bic,
                    "BG4_p": acorr_breusch_godfrey(res, nlags=4)[1],
                    "BG12_p": acorr_breusch_godfrey(res, nlags=12)[1],
                    "max_VIF": max_vif(exog),
                    "val_RMSE": rmse,
                    "val_RMSE_ratio": rmse / rmse_naive,
                }
            )

table = pd.DataFrame(rows)

# Step 5: Filter and rank ------------------------------------------------
# Every regressor must be stationary (ADF p < 0.05): L10, test before regressing
nonstationary = adf.index[adf["ADF p-value"] >= 0.05]
table["stationary"] = table["regressors"].apply(
    lambda s: not set(s.split(" + ")) & set(nonstationary)
)
table["passes"] = (table["BG4_p"] > 0.05) & (table["max_VIF"] < 5) & table["stationary"]
table = table.sort_values(
    ["passes", "val_RMSE_ratio", "BIC"], ascending=[False, True, True]
)
table.to_csv(OUT / "all_candidate_sets.csv", index=False, float_format="%.4f")
print(
    f"\n{len(table)} sets tried, {table['passes'].sum()} pass BG(4), VIF"
    f" and ADF (dropped as non-stationary: {list(nonstationary)})"
)
show = ["regressors", "adj_R2", "BIC", "BG4_p", "BG12_p", "max_VIF", "val_RMSE_ratio"]
print(table[table["passes"]][show].head(10).round(3).to_string(index=False))

best = table.iloc[0]
cols = best["regressors"].split(" + ")
print(f"\nWINNER: {best['regressors']}")

# Step 6: Full diagnostics of the winner (whole estimation window) --------
d = sample(cols, 1, last_origin[1])
exog = sm.add_constant(d[cols])
res = sm.OLS(d["target"], exog).fit()
res_hac = sm.OLS(d["target"], exog).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
print(res_hac.summary())

diag = pd.Series(
    {
        "N": res.nobs,
        "sample": f"{d.index[0]:%Y-%m} to {d.index[-1]:%Y-%m} (origins)",
        "R2": res.rsquared,
        "adj R2": res.rsquared_adj,
        "BIC": res.bic,
        "Durbin-Watson": durbin_watson(res.resid),
        "BG(4) p": acorr_breusch_godfrey(res, nlags=4)[1],
        "BG(12) p": acorr_breusch_godfrey(res, nlags=12)[1],
        "White p": het_white(res.resid, exog)[1],
        "Jarque-Bera p": jarque_bera(res.resid)[1],
        "RESET p": linear_reset(res, power=3, use_f=True).pvalue,
        "max VIF": max_vif(exog),
    }
)
print("\nDiagnostics:\n", diag.to_string())
diag.to_csv(OUT / "winner_diagnostics.csv", header=["value"])
pd.DataFrame(
    {"coef": res_hac.params, "HAC_se": res_hac.bse, "HAC_p": res_hac.pvalues}
).to_csv(OUT / "winner_coefficients.csv", float_format="%.4f")


# Step 7: Robustness of the winner ---------------------------------------
def ratio(preds, actual):
    return np.sqrt(((actual - preds) ** 2).mean() / (actual**2).mean())


psi = pd.DataFrame(index=data.index)  # 2012 PSI debt exchange
psi["psi_2012_02"] = (psi.index == "2012-02-01").astype(float)
psi["psi_2012_03"] = (psi.index == "2012-03-01").astype(float)

checks = {
    "baseline (expanding, val 2015-01..)": validation_forecasts(cols),
    "validation from 2013-01": validation_forecasts(
        cols, first_fit_end=ALT_FIRST_FIT_END
    ),
    "rolling 120 months": validation_forecasts(cols, window=120),
    "with 2012 PSI dummies": validation_forecasts(cols, dummies=psi),
    "h = 3 (direct)": validation_forecasts(cols, h=3),
}
robust = pd.Series(
    {k: ratio(*v) for k, v in checks.items()}, name="RMSE ratio vs naive"
)
print("\nRobustness (ratio < 1 beats naive):\n", robust.round(3).to_string())
robust.to_csv(OUT / "winner_robustness.csv", float_format="%.4f")
adf.to_csv(OUT / "adf_candidates.csv", float_format="%.4f")

# Plot: validation forecasts of the change vs actual
preds, actual = checks["baseline (expanding, val 2015-01..)"]
plt.figure(figsize=(12, 5))
plt.plot(actual.index + pd.DateOffset(months=1), actual, label="Actual change")
plt.plot(preds.index + pd.DateOffset(months=1), preds, label="OLS forecast")
plt.axhline(0, color="grey", lw=0.8, label="Naive (no change)")
plt.title(f"Validation forecasts of the monthly yield change: {best['regressors']}")
plt.ylabel("Change in yield (pp)")
plt.legend()
plt.savefig(OUT / "winner_validation.png", bbox_inches="tight", dpi=120)

# Self-check: nothing after the estimation window was used
assert sample(cols, 1, last_origin[1]).index.max() + pd.DateOffset(months=1) <= EST_END
print(f"\nOutputs in {OUT}")
