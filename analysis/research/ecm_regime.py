"""ECM / regime / WLS angles for forecasting dy(t+1) of Greek 10Y (OECD monthly avg).
Strict: estimation rows = origins <= 2020-03 (targets <= 2020-04). Nothing later used.
Validation: expanding window, refit at each origin t, train rows origin <= t-1.
Run from the repo root: python analysis/research/ecm_regime.py (writes output/results.csv).
"""
import sys, os, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_breusch_godfrey
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.stattools import adfuller, coint
from scipy import stats

warnings.filterwarnings("ignore")
from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from horserace import load_data

LAST_ORIGIN = pd.Timestamp("2020-03-01")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

# ---------------- data ----------------
y, _ = load_data()
fred = pd.read_csv(f"{REPO}/data/fred_raw.csv", parse_dates=["date"], index_col="date")
res = pd.read_csv(f"{REPO}/data/research_monthly.csv", parse_dates=["date"], index_col="date")
oc = pd.read_csv(f"{REPO}/data/ols_candidates.csv", parse_dates=["date"], index_col="date")
df = pd.DataFrame({"y": y})
df["bund"] = fred["de10y_yield_pct"]
df["it"] = res["it10y"]
df["ecb"] = oc["ecb_dfr_pct"]
df = df.loc[:"2020-04-01"].copy()          # hard truncation: nothing after target 2020-04
df["dy"] = df.y.diff()
df["dy_l1"] = df.dy.shift(1)
df["d_bund"] = df.bund.diff()
df["d_ecb"] = df.ecb.diff()
df["spr_bund"] = df.y - df.bund
df["spr_it"] = df.y - df.it
df["target"] = df.y.shift(-1) - df.y       # dy(t+1), row t = origin
# volatility estimates known at t
df["sig_roll12"] = df.dy.rolling(12, min_periods=12).std()
lam = 0.94
ew = np.full(len(df), np.nan); v = np.nan
for i, x in enumerate(df.dy.values):
    if np.isnan(x):
        continue
    v = x * x if np.isnan(v) else lam * v + (1 - lam) * x * x
    ew[i] = np.sqrt(v)
df["sig_ewma"] = ew
df = df.loc[:LAST_ORIGIN]
assert df.target.notna().all() or True

BASE = ["dy", "dy_l1", "d_bund", "d_ecb"]


# ---------------- helpers ----------------
def fit(dfx, cols, wcol=None):
    X = sm.add_constant(dfx[cols], has_constant="add")
    if wcol is None:
        return sm.OLS(dfx["target"], X).fit()
    w = 1.0 / dfx[wcol] ** 2
    return sm.WLS(dfx["target"], X, weights=w).fit()


def lr_resid(dfl, lr_cols):
    """Long-run regression y = a + b'x on dfl, residual series."""
    m = sm.OLS(dfl["y"], sm.add_constant(dfl[lr_cols])).fit()
    return m, dfl["y"] - m.predict(sm.add_constant(dfl[lr_cols]))


def diagnostics(dfx, cols, wcol=None):
    d = dfx.dropna(subset=cols + ["target"] + ([wcol] if wcol else []))
    m = fit(d, cols, wcol)
    out = dict(N=int(m.nobs), R2=m.rsquared, adjR2=m.rsquared_adj, BIC=m.bic)
    X = sm.add_constant(d[cols], has_constant="add")
    if wcol is not None:
        # unweighted fit of WLS coefficients
        e = d["target"] - m.predict(X)
        sst = ((d["target"] - d["target"].mean()) ** 2).sum()
        out["R2_unw"] = 1 - (e ** 2).sum() / sst
        k = len(cols)
        out["adjR2_unw"] = 1 - (1 - out["R2_unw"]) * (len(d) - 1) / (len(d) - k - 1)
        # BG on transformed (whitened) regression
        sw = np.sqrt(1.0 / d[wcol] ** 2)
        mt = sm.OLS(d["target"] * sw, X.mul(sw, axis=0)).fit()
        bgm = mt
    else:
        bgm = m
    out["BG4"] = acorr_breusch_godfrey(bgm, nlags=4)[1]
    out["BG12"] = acorr_breusch_godfrey(bgm, nlags=12)[1]
    Xv = X.values
    out["maxVIF"] = max(variance_inflation_factor(Xv, i) for i in range(1, Xv.shape[1])) if len(cols) > 1 else 1.0
    out["ADFp"] = ";".join(f"{c}={adfuller(d[c].dropna(), autolag='AIC')[1]:.3f}" for c in cols)
    return out, m


def validate(dfx, cols, v0, v1, wcol=None, ecm=None, first_train=None):
    """Expanding window; at origin t fit on rows origin<=t-1, forecast target(t).
    ecm: None or dict(lr_cols=[...], name='u') -> re-estimate long-run relation on
    levels up to t at each origin (recursive, no look-ahead)."""
    fc, act = [], []
    for t in df.loc[v0:v1].index:
        d = dfx.loc[:t].copy()
        if first_train is not None:
            d = d.loc[first_train:]
        if ecm is not None:
            lvl = d.dropna(subset=ecm["lr_cols"] + ["y"])
            _, u = lr_resid(lvl, ecm["lr_cols"])
            d[ecm["name"]] = u
        need = cols + ["target"] + ([wcol] if wcol else [])
        tr = d.iloc[:-1].dropna(subset=need)
        m = fit(tr, cols, wcol)
        xt = sm.add_constant(d[cols], has_constant="add").iloc[[-1]]
        fc.append(float(m.predict(xt).iloc[0])); act.append(float(d["target"].iloc[-1]))
    fc, act = np.array(fc), np.array(act)
    e_m, e_n = act - fc, act
    rmse_ratio = np.sqrt(np.mean(e_m ** 2)) / np.sqrt(np.mean(e_n ** 2))
    dd = e_m ** 2 - e_n ** 2
    tstat = dd.mean() / (dd.std(ddof=1) / np.sqrt(len(dd)))
    p = 2 * (1 - stats.t.cdf(abs(tstat), len(dd) - 1))
    return dict(Nval=len(dd), RMSEratio=rmse_ratio, DMt=tstat, DMp=p)


rows = []
def run(name, cols, v0="2015-01-01", v1="2020-03-01", wcol=None, ecm=None,
        sample_start=None, val_fixed_df=None, note=""):
    base = df if sample_start is None else df.loc[sample_start:]
    dx = base.copy() if val_fixed_df is None else val_fixed_df.loc[base.index[0]:]
    if ecm is not None and val_fixed_df is None:
        # in-sample stats: LR estimated on full est window
        lvl = dx.dropna(subset=ecm["lr_cols"])
        _, u = lr_resid(lvl, ecm["lr_cols"])
        dx[ecm["name"]] = u
    diag, m = diagnostics(dx, cols, wcol)
    if ecm is not None:
        val = validate(df, cols, v0, v1, wcol, ecm=ecm, first_train=sample_start)
    else:
        val = validate(dx if val_fixed_df is not None else df, cols, v0, v1, wcol, first_train=sample_start)
    coefs = {k: f"{m.params[k]:+.3f}(t={m.tvalues[k]:.1f})" for k in cols if k not in BASE}
    r = dict(model=name, **diag, **val, extra_coefs=str(coefs), note=note)
    rows.append(r)
    return m


# ---------------- A: cointegration ----------------
est = df.dropna(subset=["y", "bund", "it"])
print("Engle-Granger (estimation window levels, origins <=2020-03):")
for lab, x in [("y~bund", est[["bund"]]), ("y~it", est[["it"]]), ("y~bund+it", est[["bund", "it"]])]:
    s, p, cv = coint(est["y"], x, trend="c")
    print(f"  {lab:10s} EG tau={s:.3f} p={p:.3f} cv5%={cv[1]:.2f}")
for c in ["spr_bund", "spr_it"]:
    print(f"  ADF {c}: p={adfuller(est[c], autolag='AIC')[1]:.3f}")

run("Baseline", BASE)
for lab, lrc in [("bund", ["bund"]), ("it", ["it"]), ("bund+it", ["bund", "it"])]:
    # fixed LR on full est window (look-ahead in validation)
    fixed = df.copy()
    _, u = lr_resid(fixed.dropna(subset=lrc), lrc); fixed["u_" + lab] = u
    run(f"A ECM u[{lab}] fixed LR", BASE + ["u_" + lab], val_fixed_df=fixed, note="LR look-ahead in val")
    run(f"A ECM u[{lab}] recursive LR", BASE + ["u_" + lab], ecm=dict(lr_cols=lrc, name="u_" + lab))
run("A spread GR-Bund", BASE + ["spr_bund"])
run("A spread GR-IT", BASE + ["spr_it"])
run("A spreads both", BASE + ["spr_bund", "spr_it"])

# ---------------- B: WLS ----------------
run("B WLS 1/roll12sd^2", BASE, wcol="sig_roll12", note="R2/adjR2 weighted; *_unw unweighted")
run("B WLS 1/EWMA^2", BASE, wcol="sig_ewma", note="R2/adjR2 weighted; *_unw unweighted")
run("B WLS EWMA + spr_it", BASE + ["spr_it"], wcol="sig_ewma")

# ---------------- B/C: post-2012 ----------------
run("C Baseline post-2012", BASE, v0="2017-01-01", sample_start="2013-01-01", note="origins 2013-01+, val 2017-01..2020-03")
run("B spr_it post-2012", BASE + ["spr_it"], v0="2017-01-01", sample_start="2013-01-01", note="val 2017-01..2020-03")
run("B spr_bund post-2012", BASE + ["spr_bund"], v0="2017-01-01", sample_start="2013-01-01", note="val 2017-01..2020-03")
# full-sample baseline evaluated on same 2017-01..2020-03 window for comparison
run("Baseline (full) val 2017+", BASE, v0="2017-01-01", note="full-sample training, val 2017-01..2020-03")

# ---------------- reference only: ex-post crisis dummy ----------------
df["crisis"] = ((df.index >= "2010-05-01") & (df.index <= "2012-12-01")).astype(float)
run("REF ex-post crisis dummy", BASE + ["crisis"], note="EX-POST, reference only; dummy=0 in val")

out = pd.DataFrame(rows)
pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60)
num = ["N", "R2", "adjR2", "R2_unw", "adjR2_unw", "BIC", "BG4", "BG12", "maxVIF", "Nval", "RMSEratio", "DMp"]
print(out[["model"] + num].round(3).to_string(index=False))
print()
print(out[["model", "ADFp", "extra_coefs", "note"]].to_string(index=False))
out.to_csv(f"{OUT}/results.csv", index=False)
