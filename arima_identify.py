"""Box-Jenkins identification of the ARIMA order, on the estimation window only.

Follows TA 5 (ARIMA.ipynb). Run: python arima_identify.py

Why logs and a dummy: an ARIMA(4,1,0) on the level of the yield leaves residuals with
kurtosis 34 (Jarque-Bera p = 0.000) and ARCH effects (p = 0.001). Following L10 s.65
("check for outliers, consider transformations") and L11 s.10 (dummy for an outlier with
an economic reason), we model 100 x log(yield), like 100 x log price in TA 5, with a
dummy for March 2020 (COVID shock: the yield jumped from 1.07% to 1.97%).
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import jarque_bera, kurtosis, skew
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss

from horserace import DEFAULT_EVAL, load_data

warnings.filterwarnings("ignore")
OUT = Path(__file__).parent / "docs" / "arima"
OUT.mkdir(parents=True, exist_ok=True)


def adf_report(series, name, regression="c"):
    stat, pval, lags, nobs, crit, _ = adfuller(
        series, regression=regression, autolag="AIC"
    )
    print(f"ADF on {name} (regression='{regression}')")
    print(f"  ADF statistic = {stat:.3f},  p-value = {pval:.4f},  lags used = {lags}")
    print("  Critical values:", {k: round(v, 2) for k, v in crit.items()})


def kpss_report(series, name, regression="c"):
    stat, pval, lags, crit = kpss(series, regression=regression, nlags="auto")
    print(f"KPSS on {name} (regression='{regression}')")
    print(f"  KPSS statistic = {stat:.3f},  p-value = {pval:.3f}")
    print("  Critical values:", crit)


# Estimation window: everything before the last DEFAULT_EVAL months.
y, _ = load_data()
est = y.iloc[:-DEFAULT_EVAL]
log_y = 100 * np.log(est)  # differences are monthly % changes in the yield
print(
    f"Estimation window: {est.index[0]:%b %Y} to {est.index[-1]:%b %Y}, T = {len(est)}"
)

# Outlier dummy (L11 s.10): 1 in March 2020, 0 otherwise.
d20m03 = pd.Series(0.0, index=log_y.index, name="D20M03")
d20m03["2020-03"] = 1.0

# Step 1: the log yield and its ACF/PACF. A slowly decaying ACF suggests a unit root.
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
axes[0].plot(log_y)
axes[0].set_title("100 x log(Greek 10Y yield)")
plot_acf(log_y, lags=36, ax=axes[1])
axes[1].set_title("ACF of log y")
plot_pacf(log_y, lags=36, ax=axes[2], method="ywm")
axes[2].set_title("PACF of log y")
fig.savefig(OUT / "step1_levels.png", dpi=120, bbox_inches="tight")

# Step 2: unit-root tests on log y, then on its first difference.
# Constant only: a yield cannot trend forever.
print()
adf_report(log_y, "log yield")
print()
kpss_report(log_y, "log yield")

d_log_y = log_y.diff().dropna()  # monthly % change in the yield
print()
adf_report(d_log_y, "Delta log yield")
print()
kpss_report(d_log_y, "Delta log yield")

# Step 3: the differenced series and its ACF/PACF, to shortlist p and q.
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
axes[0].plot(d_log_y)
axes[0].axhline(d_log_y.mean(), color="red", linestyle="--", label="mean")
axes[0].set_title("Monthly % change in the yield")
axes[0].legend()
plot_acf(d_log_y, lags=24, ax=axes[1])
plot_pacf(d_log_y, lags=24, ax=axes[2], method="ywm")
fig.savefig(OUT / "step3_acf_pacf.png", dpi=120, bbox_inches="tight")

print("\nLjung-Box on Delta log yield (H0: white noise)")
print(acorr_ljungbox(d_log_y, lags=[6, 12, 24]))

# Step 4: fit every ARIMA(p,1,q) with p, q <= 4 (with the dummy) and compare AIC/BIC.
# No trend: the mean change is about zero, so no drift.
# LB p = Ljung-Box on the residuals at lag 20: the model must leave white noise.
results = []
for p in range(5):
    for q in range(5):
        fit = ARIMA(log_y, order=(p, 1, q), exog=d20m03).fit()
        lb_p = acorr_ljungbox(fit.resid.iloc[1:], lags=[20], model_df=p + q)
        results.append(
            {
                "model": f"ARIMA({p},1,{q})",
                "AIC": fit.aic,
                "BIC": fit.bic,
                "LB p": lb_p["lb_pvalue"].iloc[0],
            }
        )

ic_table = pd.DataFrame(results).sort_values("BIC").reset_index(drop=True)
print("\n", ic_table.head(8).round(3))

# Choice: (0,1,1) has the lowest BIC and passes Ljung-Box. (1,1,0) is almost tied.
arima_011 = ARIMA(log_y, order=(0, 1, 1), exog=d20m03).fit()
print(arima_011.summary())

# Step 5: residual diagnostics.
resid = arima_011.resid.iloc[1:]  # first residual is just the first level

fig, axes = plt.subplots(1, 3, figsize=(18, 4))
axes[0].plot(resid)
axes[0].axhline(0, color="red", linestyle="--")
axes[0].set_title("Residuals of ARIMA(0,1,1), log y + D20M03")
plot_acf(resid, lags=24, ax=axes[1])
axes[1].set_title("ACF of residuals")
plot_acf(resid**2, lags=24, ax=axes[2])
axes[2].set_title("ACF of squared residuals")
fig.savefig(OUT / "step5_residuals.png", dpi=120, bbox_inches="tight")

# 1. Ljung-Box: no autocorrelation left (model_df = p + q = 1)
print("Ljung-Box test")
print(acorr_ljungbox(resid, lags=[6, 12, 24], model_df=1))

# 2. Jarque-Bera: normality (kurtosis was 34 in levels without the dummy)
jb_stat, jb_p = jarque_bera(resid)
print(f"\nJarque-Bera: JB = {jb_stat:.1f}, p-value = {jb_p:.4f}")
print(f"Kurtosis = {kurtosis(resid, fisher=False):.2f}  (normal = 3)")
print(f"Skewness = {skew(resid):.2f}  (normal = 0)")

# 3. ARCH-LM: constant variance (if rejected, GARCH)
lm_stat, lm_p, f_stat, f_p = het_arch(resid, nlags=12)
print(f"ARCH-LM (12 lags): LM = {lm_stat:.2f}, p-value = {lm_p:.4f}")
