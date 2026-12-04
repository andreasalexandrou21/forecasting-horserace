from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

import ols_helper as ols


TRAIN_START = pd.Period("2001-01", freq="M")
FIRST_TARGET = pd.Period("2015-02", freq="M")
LAST_TARGET = pd.Period("2025-11", freq="M")

LAG_INF = 1
LAG_GER = 1
LAG_INTERBANK = 1
UNEMP_LAGS = (1, 2, 3, 4, 5 ,6)

Y = "gr10y_yield_pct"

# Load the CSV relative to this script, not the terminal's current folder.
repo_root = Path(__file__).resolve().parents[2]
csv_path = repo_root / "data" / "fred_raw.csv"
raw = ols.load_data(str(csv_path))

# Keep missing calendar months explicit before differencing and lagging.
calendar = pd.period_range(TRAIN_START, LAST_TARGET, freq="M")
df = raw.sort_index().reindex(calendar).copy()

df["dy"] = df[Y].diff()
df["y_prev"] = df[Y].shift(1)

df["d_inf"] = df["gr_hicp_annual_rate_pct"].diff().shift(LAG_INF)
df["d_ger"] = df["de10y_yield_pct"].diff().shift(LAG_GER)
df["d_interbank"] = df["gr3m_interbank_pct"].diff().shift(LAG_INTERBANK)

d2_unemp = df["gr_unemployment_pct"].diff().diff()
unemp_features = []

for lag in UNEMP_LAGS:
    feature = f"d2_unemp_lag{lag}"
    df[feature] = d2_unemp.shift(lag)
    unemp_features.append(feature)

base_features = ["d_inf", "d_ger", "d_interbank"]
full_features = [*base_features, *unemp_features]

formula_a = "dy ~ " + " + ".join(base_features)
formula_b = "dy ~ " + " + ".join(full_features)

targets = pd.period_range(FIRST_TARGET, LAST_TARGET, freq="M")
results = []
skipped = []

for month in targets:
    origin = month - 1

    # Fit both models on exactly the same rows.
    train = df.loc[TRAIN_START:origin].dropna(subset=["dy", *full_features])
    next_row = df.loc[[month]]

    # Score a month only if both models can forecast it and Y is observed.
    required = [Y, "y_prev", *full_features]
    missing = next_row[required].isna().iloc[0]

    if missing.any():
        skipped.append((str(month), ", ".join(missing[missing].index)))
        continue

    if len(train) <= len(full_features) + 1:
        skipped.append((str(month), "Too few complete training observations"))
        continue

    model_a = smf.ols(formula_a, data=train).fit()
    model_b = smf.ols(formula_b, data=train).fit()

    actual = next_row[Y].iloc[0]
    previous_yield = next_row["y_prev"].iloc[0]

    change_a = model_a.predict(next_row[base_features]).iloc[0]
    change_b = model_b.predict(next_row[full_features]).iloc[0]

    # Convert predicted changes back to yield levels.
    forecast_a = previous_yield + change_a
    forecast_b = previous_yield + change_b

    results.append({
        "month": str(month),
        "training_n": len(train),
        "actual_yield": actual,
        "forecast_ols_a": forecast_a,
        "forecast_ols_b": forecast_b,
        "forecast_naive": previous_yield,
        "error_ols_a": actual - forecast_a,
        "error_ols_b": actual - forecast_b,
        "error_naive": actual - previous_yield,
    })

if not results:
    raise ValueError("No common forecast months. Check the data and date range.")

errors = pd.DataFrame(results).set_index("month")

rmse_a = errors["error_ols_a"].pow(2).mean() ** 0.5
rmse_b = errors["error_ols_b"].pow(2).mean() ** 0.5
rmse_naive = errors["error_naive"].pow(2).mean() ** 0.5

print(f"\nInitial estimation window: {TRAIN_START} to {FIRST_TARGET - 1}")
print(f"Requested forecast window: {FIRST_TARGET} to {LAST_TARGET}")
print(f"Common months scored: {len(errors)} / {len(targets)}")

print("\nMODEL A — OLS without unemployment")
print(
    f"ΔY_t = β0 + β1 ΔINF_(t-{LAG_INF}) + β2 ΔGER_(t-{LAG_GER})"
    f" + β3 ΔINTERBANK_(t-{LAG_INTERBANK}) + ε_A,t"
)
print(f"RMSE= {rmse_a:.4f} pp")

print("\nMODEL B — OLS with unemployment lags 1–4")
print(
    f"ΔY_t = γ0 + γ1 ΔINF_(t-{LAG_INF}) + γ2 ΔGER_(t-{LAG_GER})"
    f" + γ3 ΔINTERBANK_(t-{LAG_INTERBANK})"
)
unemp_terms = " + ".join(
    f"γ{i} Δ²UNEMP_(t-{lag})"
    for i, lag in enumerate(UNEMP_LAGS, start=4)
)
print(f"       + {unemp_terms} + ε_B,t")
print(f"RMSE= {rmse_b:.4f} pp")

print(f"\nNaïve benchmark RMSE= {rmse_naive:.4f} pp")
print(f"RMSE difference (B minus A): {rmse_b - rmse_a:+.4f} pp")

if skipped:
    print("\nMonths skipped for both models:")
    for month, reason in skipped:
        print(f"  {month}: {reason}")
