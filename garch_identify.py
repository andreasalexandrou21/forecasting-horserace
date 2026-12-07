"""GARCH for the ARIMA residuals, on the estimation window only.

Follows the TA 5 notebook (GARCH.ipynb) section by section and the Lecture 11 workflow
(s.72). Run: python garch_identify.py

The mean model is ARIMA(0,1,1) on 100 x log(yield) with a March 2020 dummy
(arima_identify.py). TA 5 estimates the mean and the variance together in arch_model, but
`arch` cannot fit an MA term, so we work in two steps: ARIMA residuals u_t first, then a
zero-mean GARCH on them.

Result: GARCH(1,1) with Student-t errors.
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from scipy.stats import jarque_bera, kurtosis, skew
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.arima.model import ARIMA

from horserace import DEFAULT_EVAL, load_data

warnings.filterwarnings("ignore")
OUT = Path(__file__).parent / "docs" / "garch"
OUT.mkdir(parents=True, exist_ok=True)


def garch_diagnostics(result, lags=10):
    """TA 5 cell 17: Ljung-Box on z and z^2, ARCH-LM on z (L11 s.56)."""
    z = result.std_resid.dropna()
    lb_z = acorr_ljungbox(z, lags=[lags])
    lb_z2 = acorr_ljungbox(z**2, lags=[lags])
    lm, lm_p, _, _ = het_arch(z, nlags=lags)
    return pd.DataFrame(
        {
            "statistic": [lb_z.iloc[0, 0], lb_z2.iloc[0, 0], lm],
            "p-value": [lb_z.iloc[0, 1], lb_z2.iloc[0, 1], lm_p],
        },
        index=[
            f"Ljung-Box z ({lags})",
            f"Ljung-Box z^2 ({lags})",
            f"ARCH-LM z ({lags})",
        ],
    )


# 1. Data: the ARIMA(0,1,1) residuals on the estimation window (everything before the last
# DEFAULT_EVAL months), in % changes of the yield.
y, _ = load_data()
log_y = 100 * np.log(y.iloc[:-DEFAULT_EVAL])
exog = pd.Series(0.0, index=log_y.index, name="D20M03")
exog["2020-03"] = 1.0
arima = ARIMA(log_y, order=(0, 1, 1), exog=exog).fit()
u = arima.resid.iloc[1:].rename("u")  # the first residual is just the first level

jb_stat, jb_p = jarque_bera(u)
print(f"Residuals {u.index[0]:%b %Y} to {u.index[-1]:%b %Y}, T = {len(u)}")
print(f"Mean     : {u.mean():.2f}")
print(f"Std dev  : {u.std():.2f}")
print(f"Skewness : {skew(u):.3f}")
print(f"Kurtosis : {kurtosis(u, fisher=False):.2f}   (normal = 3)")
print(f"Jarque-Bera: JB = {jb_stat:.1f}, p-value = {jb_p:.4f}")
print("Variance of u by period (calm and turbulent periods come in blocks):")
for a, b in [
    ("2001", "2008"),
    ("2009", "2009"),
    ("2010", "2015"),
    ("2016", "2019"),
    ("2020", "2020"),
]:
    print(f"  {a}-{b}: {u[a:b].var():7.1f}")

# 2. Mean equation: TA 5 cell 8. The residuals should have no autocorrelation left
# (L11 s.24: test for autocorrelation before ARCH), while their squares may.
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
axes[0, 0].plot(u)
axes[0, 0].set_title("ARIMA(0,1,1) residuals u_t (% change)")
axes[0, 1].plot(u**2)
axes[0, 1].set_title("Squared residuals u_t^2")
plot_acf(u, lags=24, zero=False, ax=axes[1, 0])
axes[1, 0].set_title("ACF of u_t")
plot_acf(u**2, lags=24, zero=False, ax=axes[1, 1])
axes[1, 1].set_title("ACF of u_t^2")
fig.tight_layout()
fig.savefig(OUT / "step1_clustering.png", dpi=120, bbox_inches="tight")
print(f"\nLjung-Box on u (10): p = {acorr_ljungbox(u, lags=[10]).iloc[0, 1]:.3f}")
print(f"Ljung-Box on u^2 (10): p = {acorr_ljungbox(u**2, lags=[10]).iloc[0, 1]:.4f}")

# 3. ARCH-LM test, 10 lags (TA 5 cell 11, L11 s.23 to 26).
lm_stat, lm_p, _, _ = het_arch(u, nlags=10)
print(f"\nARCH-LM (10 lags): LM = {lm_stat:.2f}, p-value = {lm_p:.4f}")
print("5% critical value of chi2(10) = 18.31")

# 4. ARCH(1) (TA 5 cell 14).
arch1 = arch_model(u, mean="Zero", vol="GARCH", p=1, q=0).fit(disp="off")
print(arch1.summary())
a1 = arch1.params
print(
    f"Unconditional variance omega / (1 - alpha) = {a1['omega'] / (1 - a1['alpha[1]']):.1f}"
    f"  (sample variance {u.var():.1f})"
)
print(garch_diagnostics(arch1).round(4))

# 5. GARCH(1,1) (TA 5 cells 20 to 27).
garch11 = arch_model(u, mean="Zero", vol="GARCH", p=1, q=1).fit(disp="off")
print(garch11.summary())
omega, alpha, beta = (
    garch11.params["omega"],
    garch11.params["alpha[1]"],
    garch11.params["beta[1]"],
)
persistence = alpha + beta
print(f"Persistence alpha + beta : {persistence:.4f}")
if persistence < 0.999:
    print(f"Unconditional variance   : {omega / (1 - persistence):.1f}")
    print(f"Half-life of a vol. shock: {np.log(0.5) / np.log(persistence):.1f} months")
else:
    # L11 s.42: IGARCH, and persistence this high "may be driven by structural breaks".
    # The variance-by-period table in section 1 shows one: about 11 before 2009, 141 in 2010-15.
    print(
        "At the IGARCH boundary (L11 s.42): no finite unconditional variance or half-life"
    )
print(garch_diagnostics(garch11).round(4))
z = garch11.std_resid.dropna()
jb_z, jb_z_p = jarque_bera(z)
print(
    f"Standardized residuals: kurtosis = {kurtosis(z, fisher=False):.2f}, "
    f"JB = {jb_z:.1f}, p-value = {jb_z_p:.4f}"
)

# 6. Extensions: Student-t errors and asymmetry (TA 5 cells 30 to 32, L11 s.51 to 64).
garch11_t = arch_model(u, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
gjr = arch_model(u, mean="Zero", vol="GARCH", p=1, o=1, q=1).fit(disp="off")
egarch = arch_model(u, mean="Zero", vol="EGARCH", p=1, o=1, q=1).fit(disp="off")
gjr_t = arch_model(u, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="t").fit(disp="off")
for name, res in [
    ("GARCH(1,1)-t", garch11_t),
    ("GJR-GARCH(1,1)", gjr),
    ("EGARCH(1,1)", egarch),
]:
    print(f"\n{name} parameters:")
    print(pd.DataFrame({"coef": res.params, "p-value": res.pvalues}).round(4))

models = {
    "ARCH(1)": arch1,
    "GARCH(1,1)": garch11,
    "GARCH(1,1)-t": garch11_t,
    "GJR-GARCH(1,1)": gjr,
    "EGARCH(1,1)": egarch,
    "GJR-GARCH(1,1)-t": gjr_t,
}
comparison = pd.DataFrame(
    {
        "Log-likelihood": {k: m.loglikelihood for k, m in models.items()},
        "AIC": {k: m.aic for k, m in models.items()},
        "BIC": {k: m.bic for k, m in models.items()},
        "Parameters": {k: m.num_params for k, m in models.items()},
    }
)
print("\n" + comparison.sort_values("AIC").round(2).to_string())

# Choice: GARCH(1,1)-t, lowest AIC and BIC; nu is significant and gamma is not (no leverage).
best = garch11_t
print("\nGARCH(1,1)-t diagnostics:")
print(garch_diagnostics(best).round(4))
z = best.std_resid.dropna()
nu = best.params["nu"]
print(
    f"Standardized residuals: kurtosis = {kurtosis(z, fisher=False):.2f} "
    f"(a t with nu = {nu:.1f} has {3 + 6 / (nu - 4):.2f}), JB p-value = {jarque_bera(z)[1]:.4f}"
)

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].plot(u.abs(), color="lightgrey", label="|u_t|")
axes[0].plot(
    best.conditional_volatility,
    color="red",
    label="GARCH(1,1)-t conditional volatility",
)
axes[0].set_title("Conditional volatility (% change)")
axes[0].legend()
plot_acf(z**2, lags=24, zero=False, ax=axes[1])
axes[1].set_title("ACF of z_t^2, GARCH(1,1)-t")
fig.tight_layout()
fig.savefig(OUT / "step5_diagnostics.png", dpi=120, bbox_inches="tight")

# 7. Forecasting volatility from the end of the estimation window (TA 5 cell 35, L11 s.68).
# The out-of-sample variance race lives in the horserace, not here.
horizon = 12
var_path = best.forecast(horizon=horizon, reindex=False).variance.iloc[-1].values
print(f"\nVariance forecasts made in {u.index[-1]:%b %Y}:")
for h in (1, 3, 6, 12):
    print(f"  h = {h:2d} months: {var_path[h - 1]:.1f}")
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(
    range(1, horizon + 1), var_path, marker="o", label="GARCH(1,1)-t variance forecast"
)
ax.axhline(u.var(), color="red", linestyle="--", label="sample variance of u")
ax.set_xlabel("Forecast horizon (months)")
ax.set_ylabel("Variance (% change squared)")
ax.legend()
fig.savefig(OUT / "step7_forecast.png", dpi=120, bbox_inches="tight")
