import pandas as pd
import statsmodels.formula.api as smf

def read_monthly(path, date_col):
    df = pd.read_csv(path)
    df["month"] = pd.to_datetime(df[date_col]).dt.to_period("M")
    return df.drop(columns=date_col).set_index("month").sort_index()
def walk_forward_ols(
    df, train_start, first_target, last_target,
    rolling_months=None, min_train_obs=60,
):
    train_start = pd.Period(train_start, freq="M")
    formula = f"{target_col} ~ " + " + ".join(features)
    rows = []

    for target in pd.period_range(first_target, last_target, freq="M"):
        origin = target - 1

        start = train_start
        if rolling_months is not None:
            start = max(train_start, target - rolling_months)

        train = df.loc[start:origin].dropna(subset=[target_col, *features])
        next_x = df.reindex([target])[features]

        if len(train) < min_train_obs or next_x.isna().any().any():
            continue

        model = smf.ols(formula, data=train).fit()
        prediction = model.predict(next_x).iloc[0]

        rows.append({
            "forecast_origin": origin,
            "target_month": target,
            "train_start": start,
            "n_train": len(train),
            "ols_forecast": prediction,
        })

    results = pd.DataFrame(
        rows,
        columns=["forecast_origin", "target_month", "train_start",
                 "n_train", "ols_forecast"],
    )
    # Attach actuals for scoring only; never pass them to predict().
    results["actual_yield"] = results["target_month"].map(df[target_col])
    return results
df = read_monthly("data/fred_raw.csv", "date")

print(df.columns.tolist())  # Check the exact header of the Greek yield column
target_col = "gr10y_yield_pct"  # Change this if the header is different

predictor_lags = {
    "de10y_yield_pct": 1,
    "gr_unemployment_pct": 3,
    "gr_hicp_annual_rate_pct": 2,
}

df = df[[target_col, *predictor_lags]]

# Keep missing calendar months explicit before shifting.
df = df.reindex(pd.period_range(df.index.min(), df.index.max(), freq="M"))

features = []
for col, lag in predictor_lags.items():
    name = f"{col}_lag{lag}"
    df[name] = df[col].shift(lag)
    features.append(name)

forecasts = walk_forward_ols(
    df,
    train_start="2001-01",
    first_target="2020-02",
    last_target="2026-11",
)
scored = forecasts.dropna(subset=["actual_yield"]).copy()
print(scored.head())
print("Number of scored forecasts:", len(scored))