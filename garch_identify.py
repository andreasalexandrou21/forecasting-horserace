"""Choosing the GARCH model for the ARIMA residuals, on the estimation window only.

Follows the Lecture 11 workflow (s.72) and TA 5 (GARCH.ipynb). Run: python garch_identify.py

Why GARCH: the mean model, ARIMA(0,1,1) on 100 x log(yield) with a March 2020 dummy
(arima_identify.py), leaves residuals that reject "no ARCH" (ARCH-LM p = 0.001).
`arch` cannot fit an MA term in the mean, so this is two-step: ARIMA residuals first,
then a zero-mean GARCH on them, as in G2 s.65 ("heteroskedasticity: consider GARCH").

Result: GARCH(1,1) with Student-t errors. Its alpha + beta comes out at 1 (IGARCH), which
Step 6 traces to a single break in the variance level in April 2010 (L11 s.42).
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from arch.univariate import EWMAVariance, ZeroMean
from scipy import optimize, stats
from scipy.special import gammaln
from scipy.stats import jarque_bera, kurtosis
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.arima.model import ARIMA

from horserace import DEFAULT_EVAL, load_data

warnings.filterwarnings("ignore")
OUT = Path(__file__).parent / "docs" / "garch"
OUT.mkdir(parents=True, exist_ok=True)
LAGS = 10  # TA 5 tests the standardised residuals at 10 lags


def arima_residuals(log_y):
    """ARIMA(0,1,1) with the D20M03 dummy, as chosen in arima_identify.py.

    The dummy is only added once March 2020 is inside the sample (otherwise it is all zeros).
    """
    exog = None
    if log_y.index[-1] >= pd.Timestamp("2020-03-01"):
        exog = pd.Series(0.0, index=log_y.index, name="D20M03")
        exog["2020-03"] = 1.0
    fit = ARIMA(log_y, order=(0, 1, 1), exog=exog).fit()
    return fit, fit.resid.iloc[1:]  # the first residual is just the first level


def diagnostics(z):
    """TA 5 checks on standardised residuals z = u / sigma (L11 s.56)."""
    return {
        "LB z": acorr_ljungbox(z, lags=[LAGS]).iloc[0, 1],
        "LB z^2": acorr_ljungbox(z**2, lags=[LAGS]).iloc[0, 1],
        "ARCH-LM z": het_arch(z, nlags=LAGS)[1],
        "JB": jarque_bera(z)[1],
        "kurt": kurtosis(z, fisher=False),
    }


def persistence(res):
    p = res.params
    return sum(v for k, v in p.items() if k.startswith(("alpha", "beta")))


# Estimation window: everything before the last DEFAULT_EVAL months.
y, _ = load_data()
log_y = 100 * np.log(y.iloc[:-DEFAULT_EVAL])
_, u = arima_residuals(log_y)
print(f"Residuals {u.index[0]:%b %Y} to {u.index[-1]:%b %Y}, T = {len(u)}")
print(f"Mean = {u.mean():.2f}, variance = {u.var():.2f} (% change squared)")

# Step 1 (s.72 step 1 and 4): residuals, squared residuals, and their ACF.
# Volatility clustering = large squared residuals follow large ones.
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
axes[0].plot(u)
axes[0].set_title("ARIMA(0,1,1) residuals u_t")
axes[1].plot(u**2)
axes[1].set_title("Squared residuals u_t^2")
plot_acf(u**2, lags=24, zero=False, ax=axes[2])
axes[2].set_title("ACF of u_t^2")
fig.savefig(OUT / "step1_clustering.png", dpi=120, bbox_inches="tight")

print("\nResidual variance by period (the level is not constant):")
for a, b in [
    ("2001", "2008"),
    ("2009", "2009"),
    ("2010", "2015"),
    ("2016", "2019"),
    ("2020", "2020"),
]:
    print(f"  {a}-{b}: {u[a:b].var():7.1f}")

# Step 2: test for ARCH effects. Autocorrelation was already removed (Ljung-Box passes on
# u in arima_identify.py), which L11 s.24 says must come first.
print("\nStep 2: ARCH-LM on u (H0: no ARCH effects)")
for q in (1, 4, 10, 12):
    lm, p, _, _ = het_arch(u, nlags=q)
    print(
        f"  {q:2d} lags: LM = {lm:6.2f}, p = {p:.4f}, 5% critical value = {stats.chi2.ppf(0.95, q):.2f}"
    )
print(
    "Ljung-Box on u^2:",
    acorr_ljungbox(u**2, lags=[6, 12, 24])["lb_pvalue"].round(4).tolist(),
)

# Step 3: ARCH(q). How many lags does ARCH need before the residuals are clean?
# L11 s.27: q has no clear guidance and may be very large, which is GARCH's motivation.
rows = []
for q in range(1, 7):
    res = arch_model(u, mean="Zero", vol="ARCH", p=q).fit(disp="off")
    d = diagnostics(res.std_resid)
    rows.append(
        {
            "model": f"ARCH({q})",
            "sum alpha": persistence(res),
            "BIC": res.bic,
            "LB z^2 p": d["LB z^2"],
            "ARCH-LM z p": d["ARCH-LM z"],
        }
    )
print("\nStep 3: ARCH(q), normal errors")
print(pd.DataFrame(rows).round(3).to_string(index=False))

# Step 4: GARCH(1,1) and the extensions of s.51-64, all on the same residuals so the
# information criteria are comparable. Ranked by BIC, AIC shown too (TA 5 sorts by AIC).
SPECS = {
    "Constant variance": dict(vol="Constant"),
    "ARCH(1)": dict(vol="ARCH", p=1),
    "GARCH(1,1)": dict(vol="GARCH", p=1, q=1),
    "GARCH(1,1)-t": dict(vol="GARCH", p=1, q=1, dist="t"),
    "GARCH(1,1)-GED": dict(vol="GARCH", p=1, q=1, dist="ged"),
    "GARCH(1,2)-t": dict(vol="GARCH", p=1, q=2, dist="t"),
    "GARCH(2,1)-t": dict(vol="GARCH", p=2, q=1, dist="t"),
    "GJR-GARCH(1,1)-t": dict(vol="GARCH", p=1, o=1, q=1, dist="t"),
    "EGARCH(1,1)-t": dict(vol="EGARCH", p=1, o=1, q=1, dist="t"),
}
fits, rows = {}, []
for name, kw in SPECS.items():
    res = arch_model(u, mean="Zero", **kw).fit(disp="off")
    fits[name] = res
    d = diagnostics(res.std_resid)
    gamma = res.pvalues.get("gamma[1]", np.nan)
    rows.append(
        {
            "model": name,
            "k": res.num_params,
            "LL": res.loglikelihood,
            "AIC": res.aic,
            "BIC": res.bic,
            "alpha+beta": persistence(res),
            "gamma p": gamma,
            "LB z^2 p": d["LB z^2"],
            "ARCH-LM p": d["ARCH-LM z"],
            "JB p": d["JB"],
            "converged": res.convergence_flag == 0,
        }
    )
table = pd.DataFrame(rows).sort_values("BIC").reset_index(drop=True)
print("\nStep 4: candidates, ranked by BIC")
print(table.round(3).to_string(index=False))

# Choice: GARCH(1,1)-t. Lowest BIC and AIC among GARCH models; JB rejects with normal
# errors and nu is significant (s.51-54); gamma is insignificant, so no asymmetry (s.64);
# extra lags add nothing (s.30: GARCH(1,1) is usually sufficient).
best = fits["GARCH(1,1)-t"]
print(best.summary())

# Step 5: diagnostics on the standardised residuals (s.56, TA 5 cells 17 and 25-27).
z = best.std_resid
print("\nStep 5: standardised residuals of GARCH(1,1)-t")
print(f"  Ljung-Box z    ({LAGS}): p = {diagnostics(z)['LB z']:.3f}")
print(f"  Ljung-Box z^2  ({LAGS}): p = {diagnostics(z)['LB z^2']:.3f}")
print(f"  ARCH-LM z      ({LAGS}): p = {diagnostics(z)['ARCH-LM z']:.3f}")
print(
    "  Ljung-Box z^2 (6, 12, 24):",
    acorr_ljungbox(z**2, lags=[6, 12, 24])["lb_pvalue"].round(3).tolist(),
)
print(
    f"  Jarque-Bera: p = {diagnostics(z)['JB']:.4f}, kurtosis {kurtosis(u, fisher=False):.2f} -> "
    f"{diagnostics(z)['kurt']:.2f} (a t with nu = {best.params['nu']:.1f} has "
    f"{3 + 6 / (best.params['nu'] - 4):.2f})"
)

fig, axes = plt.subplots(1, 3, figsize=(18, 4))
axes[0].plot(u.abs(), color="lightgrey", label="|u_t|")
axes[0].plot(best.conditional_volatility, color="red", label="GARCH(1,1)-t sigma_t")
axes[0].set_title("Conditional volatility")
axes[0].legend()
plot_acf(z**2, lags=24, zero=False, ax=axes[1])
axes[1].set_title("ACF of z_t^2")
stats.probplot(
    z / np.sqrt(best.params["nu"] / (best.params["nu"] - 2)),
    dist=stats.t,
    sparams=(best.params["nu"],),
    plot=axes[2],
)
axes[2].set_title("QQ plot of z_t against the fitted t")
fig.savefig(OUT / "step5_diagnostics.png", dpi=120, bbox_inches="tight")


# Step 6: alpha + beta = 1. L11 s.42: IGARCH is appropriate if alpha + beta is very close
# to 1 and a formal test does not reject alpha + beta = 1, but it "may be driven by
# structural breaks". The course gives no test, so we use a likelihood-ratio test against
# a constrained fit. `arch` cannot impose alpha + beta = 1 or a break, so we write the
# GARCH(1,1)-t likelihood ourselves (same start-up as arch) and check it matches arch.
def backcast(r):
    """arch's starting variance: exponentially weighted mean of the first 75 u^2."""
    w = 0.94 ** np.arange(min(75, len(r)))
    return np.sum(w / w.sum() * r[: len(w)] ** 2)


def garch_t(r, regime=None, igarch=False):
    """GARCH(1,1)-t by ML. regime: 0/1 array giving each month its own omega."""
    r = np.asarray(r, float)
    reg = np.zeros(len(r), int) if regime is None else np.asarray(regime)
    n_om = reg.max() + 1
    bc = backcast(r)

    def unpack(th):
        a = th[n_om]
        b = 1 - a if igarch else th[n_om + 1]
        return th[:n_om], a, b, th[-1]

    def sigma2(th):
        om, a, b, _ = unpack(th)
        s2 = np.empty(len(r))
        s2[0] = om[reg[0]] + (a + b) * bc
        for t in range(1, len(r)):
            s2[t] = om[reg[t]] + a * r[t - 1] ** 2 + b * s2[t - 1]
        return s2

    def loglik(th):
        nu = th[-1]
        s2 = sigma2(th)
        return (
            gammaln((nu + 1) / 2)
            - gammaln(nu / 2)
            - 0.5 * np.log(np.pi * (nu - 2))
            - 0.5 * np.log(s2)
            - (nu + 1) / 2 * np.log1p(r**2 / (s2 * (nu - 2)))
        )

    def nll(th):
        om, a, b, nu = unpack(th)
        if np.any(om <= 0) or a < 0 or b < 0 or a + b > 1 or nu <= 2.05:
            return 1e10
        return -loglik(th).sum()

    th = (
        [0.1 * r[reg == j].var() for j in range(n_om)]
        + [0.1]
        + ([] if igarch else [0.8])
        + [8.0]
    )
    # L11 s.46: "local optima, try different starting values!" The optimum sits on the
    # alpha + beta = 1 wall, where a single Nelder-Mead run stalls, so start from several
    # betas, polish each with Powell and a tight Nelder-Mead, and keep the best.
    best_th, best_f = None, np.inf
    for b0 in ([] if igarch else [0.5, 0.8, 0.9, 0.95]) or [None]:
        th0 = list(th)
        if b0 is not None:
            th0[n_om] = 0.98 - b0  # alpha
            th0[n_om + 1] = b0
        for method, opts in (
            ("Nelder-Mead", {"maxiter": 40000, "maxfev": 40000}),
            ("Powell", {"maxiter": 40000, "xtol": 1e-8, "ftol": 1e-10}),
            ("Nelder-Mead", {"maxiter": 40000, "xatol": 1e-10, "fatol": 1e-12}),
        ):
            th0 = optimize.minimize(nll, th0, method=method, options=opts).x
        if nll(th0) < best_f:
            best_th, best_f = th0, nll(th0)
    th = best_th
    om, a, b, nu = unpack(th)
    s2 = sigma2(th)
    return {
        "omega": om,
        "alpha": a,
        "beta": b,
        "nu": nu,
        "LL": -nll(th),
        "k": len(th),
        "next_var": om[reg[-1]] + a * r[-1] ** 2 + b * s2[-1],
    }


own = garch_t(u)
assert abs(own["LL"] - best.loglikelihood) < 0.05, "own likelihood does not match arch"
igarch = garch_t(u, igarch=True)
lr = 2 * (own["LL"] - igarch["LL"])
# alpha + beta = 1 is on the edge of the parameter space, so the LR statistic is a 50:50
# mix of chi2(0) and chi2(1): halve the chi2(1) p-value.
print("\nStep 6: is alpha + beta = 1?")
print(
    f"  GARCH(1,1)-t  LL = {own['LL']:.3f}, alpha + beta = {own['alpha'] + own['beta']:.4f}"
)
print(f"  IGARCH(1,1)-t LL = {igarch['LL']:.3f}, alpha = {igarch['alpha']:.4f}")
print(
    f"  LR = {lr:.3f}, p = {0.5 * stats.chi2.sf(max(lr, 0), 1):.3f}  -> IGARCH not rejected"
)


def inclan_tiao(x):
    """Inclan-Tiao (1994) test for one break in variance, robust version kappa_2 of
    Sanso et al. (2004), which stays valid with fat tails. 5% critical value 1.358."""
    a = np.asarray(x, float) ** 2
    T = len(a)
    c = np.cumsum(a)
    e = a - a.mean()
    m = int(4 * (T / 100) ** (2 / 9))  # Bartlett lags, as in Sanso et al.
    lrv = np.sum(e**2) / T + 2 * sum(
        (1 - j / (m + 1)) * np.sum(e[j:] * e[:-j]) / T for j in range(1, m + 1)
    )
    g = np.abs(c - np.arange(1, T + 1) / T * c[-1]) / np.sqrt(lrv * T)
    k = int(np.argmax(g[:-1]))
    return g[k], k  # break after position k


kappa, k = inclan_tiao(u)
print(
    f"\n  Inclan-Tiao kappa_2 = {kappa:.3f} (5% critical value 1.358): break after "
    f"{u.index[k]:%b %Y}"
)
print(
    f"  Variance before = {u.iloc[: k + 1].var():.1f}, after = {u.iloc[k + 1 :].var():.1f}"
)
regime = (np.arange(len(u)) > k).astype(int)
brk = garch_t(u, regime=regime)
brk_ig = garch_t(u, regime=regime, igarch=True)
lr_b = 2 * (brk["LL"] - brk_ig["LL"])
print(
    f"  GARCH(1,1)-t with a separate omega per regime: alpha = {brk['alpha']:.3f}, "
    f"beta = {brk['beta']:.3f}, LL = {brk['LL']:.2f}"
)
print(
    f"  ... AIC = {-2 * brk['LL'] + 2 * brk['k']:.2f}, BIC = "
    f"{-2 * brk['LL'] + np.log(len(u)) * brk['k']:.2f} (break date not counted)"
)
print(
    f"  ... IGARCH now: LR = {lr_b:.3f}, p = {0.5 * stats.chi2.sf(max(lr_b, 0), 1):.3f}"
)

print("\n  alpha + beta of GARCH(1,1)-t by start year (instability = a break):")
for start in ("2001", "2005", "2007", "2009", "2010", "2011", "2012", "2013"):
    r_ = arch_model(u[start:], mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(
        disp="off"
    )
    print(
        f"    from {start}: n = {len(u[start:])}, alpha + beta = {persistence(r_):.3f}"
    )

c = np.cumsum(u.values**2)
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(u.index, c / c[-1] - np.arange(1, len(u) + 1) / len(u))
ax.axvline(
    u.index[k], color="red", linestyle="--", label=f"break, {u.index[k + 1]:%b %Y}"
)
ax.set_title("Centred cumulative sum of u_t^2 (Inclan-Tiao)")
ax.legend()
fig.savefig(OUT / "step6_break.png", dpi=120, bbox_inches="tight")


# Step 7: out-of-sample check INSIDE the estimation window (L11 s.55 lists forecast accuracy
# as a comparison criterion). Origins Dec 2014 to Mar 2020: refit the ARIMA and every
# variance model on data up to the origin, forecast next month's variance, score it against
# the squared ARIMA forecast error with QLIKE (L12 s.19) and RMSE. Evaluation window untouched.
def qlike(f, proxy):
    return proxy / f - np.log(proxy / f) - 1


def dm_pvalue(loss_a, loss_b, lags=4):
    """Diebold-Mariano with a Newey-West variance (h = 1)."""
    d = loss_a - loss_b
    e = d - d.mean()
    v = np.sum(e**2) / len(d) + 2 * sum(
        (1 - j / (lags + 1)) * np.sum(e[j:] * e[:-j]) / len(d)
        for j in range(1, lags + 1)
    )
    return 2 * stats.norm.sf(abs(d.mean() / np.sqrt(v / len(d))))


targets = log_y.index[log_y.index >= "2015-01-01"]
OOS = [
    "GARCH(1,1)",
    "GARCH(1,1)-t",
    "GJR-GARCH(1,1)-t",
    "IGARCH(1,1)-t",
    "Break GARCH(1,1)-t",
    "EWMA 0.94",
    "EWMA 0.97",
    "Rolling 60m variance",
    "Expanding variance",
]
fc = {m: [] for m in OOS}
proxy = []
for tgt in targets:
    train = log_y.loc[: tgt - pd.DateOffset(months=1)]
    mean_fit, r = arima_residuals(train)
    exog = (
        np.zeros((1, 1)) if mean_fit.model.k_exog else None
    )  # dummy is 0 when forecasting
    proxy.append((log_y[tgt] - mean_fit.forecast(1, exog=exog).iloc[0]) ** 2)
    rv = r.values
    for m in ("GARCH(1,1)", "GARCH(1,1)-t", "GJR-GARCH(1,1)-t"):
        res = arch_model(r, mean="Zero", **SPECS[m]).fit(disp="off")
        fc[m].append(res.forecast(horizon=1).variance.iloc[-1, 0])
    fc["IGARCH(1,1)-t"].append(garch_t(rv, igarch=True)["next_var"])
    kap, kk = inclan_tiao(rv)  # break dated with data up to the origin only
    reg = (np.arange(len(rv)) > kk).astype(int) if kap > 1.358 else None
    fc["Break GARCH(1,1)-t"].append(garch_t(rv, regime=reg)["next_var"])
    for lam in (0.94, 0.97):
        res = ZeroMean(r, volatility=EWMAVariance(lam)).fit(disp="off")
        fc[f"EWMA {lam}"].append(res.forecast(horizon=1).variance.iloc[-1, 0])
    fc["Rolling 60m variance"].append(np.mean(rv[-60:] ** 2))
    fc["Expanding variance"].append(np.mean(rv**2))

proxy = np.array(proxy)
keep = targets != pd.Timestamp("2020-03-01")  # COVID month: the dummy is not yet known
print(
    f"\nStep 7: pseudo out-of-sample, {len(targets)} one-step variance forecasts "
    f"{targets[0]:%b %Y} to {targets[-1]:%b %Y}"
)
print(f"  proxy median {np.median(proxy):.1f}, March 2020 proxy {proxy[~keep][0]:.0f}")
ref = qlike(np.array(fc["GARCH(1,1)-t"]), proxy)
rows = []
for m in OOS:
    f = np.array(fc[m])
    ql = qlike(f, proxy)
    rows.append(
        {
            "model": m,
            "QLIKE": ql.mean(),
            "QLIKE ex Mar20": ql[keep].mean(),
            "RMSE var": np.sqrt(np.mean((f - proxy) ** 2)),
            "DM p vs GARCH-t": np.nan if m == "GARCH(1,1)-t" else dm_pvalue(ql, ref),
        }
    )
print(pd.DataFrame(rows).sort_values("QLIKE ex Mar20").round(3).to_string(index=False))
