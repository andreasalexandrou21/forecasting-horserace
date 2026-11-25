import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import acorr_breusch_godfrey
import ols_helper as ols    
# Change these two dates to try a different forecast month.
estimation_window_start = "2001-01"
target_month = pd.Period("2015-01", freq="M")
forecast_origin = target_month - 1
Y = "gr10y_yield_pct"  # Target variable
# 1. Load the data 
df = ols.load_data("data/fred_raw.csv")
# 2. Create lags 
max_lag = 4
df = ols.create_lags(df, max_lag=max_lag)
# 3. Create crisis dummy
# Candidate crisis periods for the Greek bond-yield model
crisis_periods = [
    ("2008-09", "2009-09"),  # Global financial crisis
    ("2009-10", "2012-12"),  # Greek sovereign debt crisis
    ("2015-01", "2015-08"),  # Greek banking and bailout crisis
    ("2020-03", "2020-12"),  # COVID-19 shock
    ("2022-02", "2023-12"),  # Energy and inflation shock
]
df = ols.create_crisis_dummy(df, crisis_periods)

# Check the resulting data
# print(df[[
#     "gr10y_yield_pct",
#     "inflation_lag1",
#     "german_yield_lag1",
#     "unemployment_lag1",
#     "interbank_lag1"
# ]].head(10))
# 4. Define explanatory variables
variables = [
    "inflation",
    "german_yield",
    "unemployment",
    "interbank"
]
best_orders, best_bic = ols.select_lags(
    df=df,
    target=Y,
    variables=variables,
    max_lag=max_lag,
    start=estimation_window_start,
    end=target_month
)

print("\nSelected lag orders:")
print(best_orders)
print(f"Best BIC: {best_bic:.3f}")
# 5. Automatically include all lags
features = [
    f"{variable}_lag{lag}"
    for variable, order in best_orders.items()
    for lag in range(1, order + 1)
]
# 6. Include crisis dummy
features.append("crisis_dummy")
# 7. Check the resulting data
print(df[[Y, *features]].head(10))

print("\nVariables included in OLS:")
print(features)
# 3. Estimate the OLS using only months before January 2015.
train_start = pd.Period(estimation_window_start, freq="M")
train = df.loc[train_start:forecast_origin].dropna(
    subset=[Y, *features]
)

formula = f"{Y} ~ " + " + ".join(features)
model = smf.ols(formula, data=train).fit()

# 4. Print the regression summary.
print(f"Estimation window: {train_start} to {forecast_origin}")
print(model.summary())

# 4. Print the equation above the OLS summary.
print(f"Estimation window: {train_start} to {forecast_origin}")
print("\nOLS model specification:")
equation = "Yₜ = β₀"
for i, feature in enumerate(features, start=1):
    equation += f" + β{i}({feature})"
equation += " + εₜ"

print(equation)
print()
print(model.summary())

# 5. Predict January 2015 using the four lagged inputs.
next_x = df.reindex([target_month])[features]

if next_x.isna().any().any():
    missing = next_x.columns[next_x.isna().any()].tolist()
    print(f"\nCannot forecast {target_month}. Missing inputs: {missing}")
else:
    prediction = model.predict(next_x).iloc[0]
    print(f"\nForecast for {target_month}: {prediction:.3f}%")
    actual = df["gr10y_yield_pct"].reindex([target_month]).iloc[0]
    if pd.notna(actual):
        print(f"Actual yield: {actual:.3f}%")
        print(f"Forecast error (actual minus forecast): {actual - prediction:.3f} pp")
# Breusch-Godfrey test for serial correlation
bg_test = acorr_breusch_godfrey(model, nlags=4)

print("\nBreusch-Godfrey Test")
print(f"LM Statistic: {bg_test[0]:.4f}")
print(f"LM p-value: {bg_test[1]:.6f}")
print(f"F Statistic: {bg_test[2]:.4f}")
print(f"F p-value: {bg_test[3]:.6f}")

## Checking for stationarity of the target variable 
train_start = pd.Period(estimation_window_start, freq="M")

adf_sample = df.loc[train_start:forecast_origin]

ols.adf_test(
    adf_sample,
    variable="gr10y_yield_pct"
)

# Checking for stationarity of the first difference of the target variable
train_start = pd.Period(estimation_window_start, freq="M")
adf_sample = df.loc[train_start:forecast_origin].copy()
# Create monthly changes in Greek bond yields
adf_sample["gr10y_yield_change"] = (
    adf_sample["gr10y_yield_pct"].diff()
)
# Test stationarity of the first difference
ols.adf_test(
    adf_sample,
    variable="gr10y_yield_change"
)
