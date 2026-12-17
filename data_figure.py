"""Time series of the yield and the regressors of the final OLS model (report, Figure 1).

Run: python data_figure.py
"""

from pathlib import Path

import matplotlib.pyplot as plt

from horserace import DEFAULT_EVAL, describe_data, load_data

OUT = Path(__file__).parent / "docs" / "data"
OUT.mkdir(parents=True, exist_ok=True)

TITLES = {
    "Greek 10Y yield": "Greek 10-year bond yield",
    "German 10Y yield": "German 10-year bond yield",
    "Greek interbank rate": "Greek 3-month interbank rate",
    "Inflation": "Greek HICP inflation, annual rate",
}

data, _ = describe_data(load_data()[0])

plt.rcParams.update({"font.family": "serif", "font.size": 10})
fig, axes = plt.subplots(2, 2, figsize=(10, 4.8), sharex=True)
for ax, (column, title) in zip(axes.flat, TITLES.items()):
    s = data[column]
    ax.plot(s.index, s, color="#004377", lw=1.3)
    # Shaded area: the evaluation window.
    ax.axvspan(s.index[-DEFAULT_EVAL], s.index[-1], color="#FAD239", alpha=0.25, lw=0)
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_title(title, fontsize=10.5)
    ax.set_ylabel("%")
    ax.margins(x=0)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "data_series.png", dpi=200)
print(f"Saved {OUT / 'data_series.png'}")
