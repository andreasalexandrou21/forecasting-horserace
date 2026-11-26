"""Box-Jenkins identification of the ARIMA order, on the estimation window only.

Built one step at a time while learning the method (L9, L10). Run: python arima_identify.py
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
from statsmodels.graphics.gofplots import qqplot
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tools.sm_exceptions import ConvergenceWarning, InterpolationWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from horserace import BOX_JENKINS_ORDER, DEFAULT_EVAL, load_data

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


def step3_acf_pacf(est, nlags=24):
    """Step 3: ACF and PACF of dy to read off candidate p and q (A-32).

    AR(p): PACF cuts off after p. MA(q): ACF cuts off after q. Bands +-1.96/sqrt(T).
    """
    dy = est.diff().dropna()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    plot_acf(dy, lags=nlags, zero=False, ax=axes[0], title="ACF of dy")
    plot_pacf(dy, lags=nlags, zero=False, ax=axes[1], method="ywm", title="PACF of dy")
    fig.tight_layout()
    fig.savefig(OUT / "step3_acf_pacf.png", dpi=120)

    r = acf(dy, nlags=nlags)
    p = pacf(dy, nlags=nlags, method="ywm")
    band = 1.96 / len(dy) ** 0.5
    print(f"\nStep 3: ACF/PACF of dy, T = {len(dy)}, band +-{band:.3f} (* = outside)")
    print(f"{'lag':>4}{'ACF':>8}{'PACF':>8}")
    for k in range(1, nlags + 1):
        a = "*" if abs(r[k]) > band else " "
        b = "*" if abs(p[k]) > band else " "
        print(f"{k:4d}{r[k]:7.3f}{a}{p[k]:7.3f}{b}")

    # Is there anything to model at all? H0: dy is white noise (B-69, m about 20 monthly).
    lb = acorr_ljungbox(dy, lags=[6, 12, 24])
    print("Ljung-Box on dy (H0: no autocorrelation up to lag m):")
    for m, row in lb.iterrows():
        print(f"  m = {m:2d}: Q = {row.lb_stat:6.2f}, p = {row.lb_pvalue:.3f}")


def step4_select(est, max_order=4, m=20, top=8):
    """Step 4: fit every ARIMA(p,1,q) with p, q <= max_order by ML, rank by AIC and BIC.

    No constant: with d = 1 it would be a drift, and a yield cannot drift forever.
    Ljung-Box on residuals with m - p - q degrees of freedom (B-69, m about 20 monthly).
    """
    rows = []
    for p in range(max_order + 1):
        for q in range(max_order + 1):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = ARIMA(est, order=(p, 1, q)).fit()
            converged = not any(
                issubclass(w.category, ConvergenceWarning) for w in caught
            )
            lb_p = acorr_ljungbox(res.resid.iloc[1:], lags=[m], model_df=p + q)[
                "lb_pvalue"
            ].iloc[0]
            rows.append((p, q, res.aic, res.bic, lb_p, converged))

    converged_rows = [r for r in rows if r[5]]
    best_aic = min(r[2] for r in converged_rows)
    best_bic = min(r[3] for r in converged_rows)
    print(f"\nStep 4: ARIMA(p,1,q), p, q <= {max_order}, ranked by BIC (top {top})")
    print(f"{'order':<12}{'AIC':>9}{'dAIC':>7}{'BIC':>9}{'dBIC':>7}{'LB p':>8}  note")
    for p, q, aic, bic, lb_p, ok in sorted(
        converged_rows, key=lambda r: r[3]
    )[:top]:
        note = "" if ok else "did not converge"
        print(
            f"({p},1,{q}){'':<5}{aic:9.2f}{aic - best_aic:7.2f}{bic:9.2f}"
            f"{bic - best_bic:7.2f}{lb_p:8.3f}  {note}"
        )
    best = min(converged_rows, key=lambda r: r[2])
    print(
        f"Best by AIC: ({best[0]},1,{best[1]}), LB p {best[4]:.3f}"
        f"{'' if best[5] else ', did not converge'}"
    )
    rw = next(r for r in rows if r[:2] == (0, 0))
    print(f"Random walk (0,1,0): BIC {rw[3]:.2f}, residual LB p {rw[4]:.3f}")


def step5_diagnose(
    est, orders=(BOX_JENKINS_ORDER, (2, 1, 0)), plot_order=BOX_JENKINS_ORDER
):
    """Step 5: residual checks on the chosen model and its runner-up (B-69 to B-77).

    Ljung-Box (no autocorrelation left), Jarque-Bera (normal errors), ARCH-LM
    (constant variance; if rejected, GARCH). First residual dropped: with d = 1 it is
    just the first level.
    """
    print("\nStep 5: residual diagnostics (p-values; small = problem)")
    print(
        f"{'order':<10}{'AR roots':>10}{'LB 6':>8}{'LB 12':>8}{'LB 24':>8}"
        f"{'JB':>8}{'skew':>7}{'kurt':>7}{'ARCH 1':>8}{'ARCH 12':>9}"
    )
    for order in orders:
        res = ARIMA(est, order=order).fit()
        e = res.resid.iloc[1:]
        k = order[0] + order[2]
        lb = acorr_ljungbox(e, lags=[6, 12, 24], model_df=k)["lb_pvalue"]
        _, jb_p, skew, kurt = jarque_bera(e)
        arch1 = het_arch(e, nlags=1)[1]
        arch12 = het_arch(e, nlags=12)[1]
        # Stationary AR part: all roots outside the unit circle.
        min_root = min(abs(res.arroots)) if order[0] else float("nan")
        print(
            f"{str(order):<10}{min_root:10.2f}"
            + "".join(f"{v:8.3f}" for v in lb)
            + f"{jb_p:8.3f}{skew:7.2f}{kurt:7.2f}{arch1:8.3f}{arch12:9.3f}"
        )
        if order == plot_order:
            plot_e, plot_k = e, k

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes[0, 0].plot(plot_e.index, plot_e, lw=0.9, color="black")
    axes[0, 0].axhline(0, color="grey", lw=0.6)
    axes[0, 0].set(title=f"Residuals, ARIMA{plot_order}", ylabel="pp")
    plot_acf(plot_e, lags=24, zero=False, ax=axes[0, 1], title="ACF of residuals")
    plot_acf(
        plot_e**2, lags=24, zero=False, ax=axes[1, 0], title="ACF of squared residuals"
    )
    qqplot(plot_e, line="s", ax=axes[1, 1])
    axes[1, 1].set_title("Normal QQ plot")
    fig.tight_layout()
    fig.savefig(OUT / "step5_residuals.png", dpi=120)
    print(f"(plot: ARIMA{plot_order}, {plot_k} ARMA parameters)")


if __name__ == "__main__":
    y, filled = load_data()
    est, _ = split(y)
    step1_plot(y, est, filled)
    step2_choose_d(est)
    step3_acf_pacf(est)
    step4_select(est)
    step5_diagnose(est)
