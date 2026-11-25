"""Box-Jenkins identification of the ARIMA order, on the estimation window only.

Built one step at a time while learning the method (L9, L10). Run: python arima_identify.py
"""

from pathlib import Path

import matplotlib.pyplot as plt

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


if __name__ == "__main__":
    y, filled = load_data()
    est, _ = split(y)
    step1_plot(y, est, filled)
