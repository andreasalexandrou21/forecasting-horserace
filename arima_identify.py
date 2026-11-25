"""Box-Jenkins identification of the ARIMA order, on the estimation window only.

Built one step at a time while learning the method (L9, L10). Run: python arima_identify.py
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss

from horserace import DEFAULT_EVAL, load_data

OUT = Path(__file__).parent / "docs" / "arima"


def split(y, n_eval=DEFAULT_EVAL):
    """Step 0: estimation window = everything before the last n_eval months."""
    return y.iloc[:-n_eval], y.iloc[-n_eval:]


def step1_plot(y, est, filled):
    """Step 1: look at the series in levels before any test."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(y.index, y, lw=1.2, color="black")
    ax.axvspan(
        est.index[0],
        est.index[-1],
        color="tab:blue",
        alpha=0.08,
        label=f"estimation window ({len(est)} months)",
    )
    ax.scatter(
        filled,
        y[filled],
        color="tab:red",
        zorder=3,
        s=20,
        label="interpolated (Jul 2015)",
    )
    ax.set(title="Greek 10Y government bond yield, monthly", ylabel="% per annum")
    ax.legend(loc="upper left")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "step1_levels.png", dpi=120)

    # Mean and spread by sub-period: if the series were stationary these would be similar.
    periods = {
        "2001-2007": ("2001", "2007"),
        "2008-2014": ("2008", "2014"),
        "2015-Apr 2020": ("2015", est.index[-1]),
    }
    print(
        f"Estimation window: {est.index[0]:%b %Y} to {est.index[-1]:%b %Y}, T = {len(est)}"
    )
    print(f"{'period':<15}{'mean':>7}{'std':>7}{'min':>7}{'max':>7}")
    for name, (a, b) in periods.items():
        s = est[a:b]
        print(f"{name:<15}{s.mean():7.2f}{s.std():7.2f}{s.min():7.2f}{s.max():7.2f}")


def unit_root_tests(s):
    """ADF (H0: unit root) and KPSS (H0: stationary), constant only (G2 s.22, s.29).

    Constant, no trend: a yield cannot trend forever. ADF lags chosen by AIC up to 12
    (monthly rule of thumb, G2 s.25).
    """
    (
        adf_stat,
        adf_p,
        adf_lags,
        *_,
    ) = adfuller(s, regression="c", maxlag=12, autolag="AIC")
    with warnings.catch_warnings():
        # KPSS p-values are read off a table bounded at 0.01 and 0.10.
        warnings.simplefilter("ignore", InterpolationWarning)
        kpss_stat, kpss_p, *_ = kpss(s, regression="c", nlags="auto")
    return adf_stat, adf_p, adf_lags, kpss_stat, kpss_p


def step2_choose_d(est):
    """Step 2: test levels, then first differences, until both tests agree on stationarity."""
    print("\nStep 2: unit-root tests (5% critical values: ADF -2.86, KPSS 0.463)")
    print(f"{'series':<20}{'ADF':>8}{'p':>8}{'lags':>6}{'KPSS':>8}{'p':>8}  verdict")
    for name, s in {"levels y": est, "changes dy": est.diff().dropna()}.items():
        adf, adf_p, lags, kp, kp_p = unit_root_tests(s)
        # Combined reading, G2 s.34: only "ADF rejects, KPSS does not" is clear stationarity.
        adf_says = "ADF rejects" if adf_p < 0.05 else "ADF can't reject unit root"
        kpss_says = "KPSS rejects stationarity" if kp_p < 0.05 else "KPSS can't reject"
        verdict = f"{adf_says}; {kpss_says}"
        print(
            f"{name:<20}{adf:8.2f}{adf_p:8.3f}{lags:6d}{kp:8.3f}{kp_p:8.3f}  {verdict}"
        )
    # Over-differencing signature (G2 s.20, NS s.22): strongly negative lag-1 autocorrelation.
    print(f"lag-1 autocorrelation of dy: {est.diff().autocorr():.3f}")


if __name__ == "__main__":
    y, filled = load_data()
    est, _ = split(y)
    step1_plot(y, est, filled)
    step2_choose_d(est)
