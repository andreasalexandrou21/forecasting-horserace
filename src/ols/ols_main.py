import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import acorr_breusch_godfrey
import ols_helper as ols    
# Change these two dates to try a different forecast month.
estimation_window_start = "2001-01"
target_month = pd.Period("2015-01", freq="M")
forecast_origin = target_month - 1
# 1. Load the data 
df = ols.load_data("data/fred_raw.csv")
# Create the first difference of Greek 10-year yields
df["gr10y_yield_change"] = df["gr10y_yield_pct"].diff()
# Define the dependent variable as a column name
Y = "gr10y_yield_pct"
difference_orders = {
    "inflation": 1,
    "german_yield": 1,
    "unemployment": 1,
    "interbank": 1
}
# 2. Create lags 
max_lag = 6
df = ols.create_lags(
    df,
    max_lag=max_lag,
    difference_orders=difference_orders
)
# 3. Create crisis dummy
# Candidate crisis periods for the Greek bond-yield model
include_crisis = False
if include_crisis:
    crisis_periods = [
        ("2008-09", "2009-09"),  # Global financial crisis
        ("2009-10", "2012-12"),  # Greek sovereign debt crisis
        ("2015-01", "2015-08"),  # Greek banking and bailout crisis
        ("2020-03", "2020-12"),  # COVID-19 shock
        ("2022-02", "2023-12"),  # Energy and inflation shock
    ]
    df = ols.create_crisis_dummy(df, crisis_periods)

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
    end=forecast_origin,
    include_crisis=include_crisis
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
if include_crisis:
    features.append("crisis_dummy")
# 7. Check the resulting data
print(df[[Y, *features]].head(10))

# 3. Estimate the OLS using only months before January 2015.
train_start = pd.Period(estimation_window_start, freq="M")
train = df.loc[train_start:forecast_origin].dropna(
    subset=[Y, *features]
)

formula = f"{Y} ~ " + " + ".join(features)
model = smf.ols(formula, data=train).fit()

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
    # Predict the monthly change in Greek yields
    predicted_change = model.predict(next_x).iloc[0]
    # Get the previous month's actual yield
    previous_yield = df.loc[
        forecast_origin, "gr10y_yield_pct"
    ]
    # Convert the predicted change into a yield level
    predicted_yield = previous_yield + predicted_change
    # Get the actual yield for the target month
    actual_yield = df.loc[
        target_month, "gr10y_yield_pct"
    ]
    # Display the results
    print(f"\nForecast month: {target_month}")
    print(f"Previous month's yield: {previous_yield:.3f}%")
    print(f"Predicted yield change: {predicted_change:.3f} pp")
    print(f"Forecasted yield: {predicted_yield:.3f}%")
    if pd.notna(actual_yield):
        forecast_error = actual_yield - predicted_yield
        print(f"Actual yield: {actual_yield:.3f}%")
        print(
            f"Forecast error (actual minus forecast): "
            f"{forecast_error:.3f} pp"
        )
# # Breusch-Godfrey test for serial correlation
# bg_test = acorr_breusch_godfrey(model, nlags=4)

# print("\nBreusch-Godfrey Test")
# print(f"LM Statistic: {bg_test[0]:.4f}")
# print(f"LM p-value: {bg_test[1]:.6f}")
# print(f"F Statistic: {bg_test[2]:.4f}")
# print(f"F p-value: {bg_test[3]:.6f}")

## Checking for stationarity of the target variable 
train_start = pd.Period(estimation_window_start, freq="M")

adf_sample = df.loc[train_start:forecast_origin]

ols.adf_test(
    adf_sample,
    variable=Y
)

# Checking for stationarity of the first difference of the target variable
train_start = pd.Period(estimation_window_start, freq="M")
adf_sample = df.loc[train_start:forecast_origin].copy()
stationarity_variables = [
    "gr10y_yield_pct",
    "gr_hicp_annual_rate_pct",
    "de10y_yield_pct",
    "gr_unemployment_pct",
    "gr3m_interbank_pct"
]

# Use only the estimation window
adf_sample = df.loc[
    pd.Period(estimation_window_start, freq="M"):forecast_origin
].copy()

adf_results = []
for variable in stationarity_variables:
    # ADF test in levels
    level_result = ols.adf_test(
        adf_sample,
        variable
    )
    # Create first differences
    diff_variable = f"{variable}_diff"
    adf_sample[diff_variable] = (
        adf_sample[variable].diff()
    )
    # ADF test in first differences
    diff_result = ols.adf_test(
        adf_sample,
        diff_variable
    )
    # Store results
    adf_results.append({
        "Variable": variable,
        "Level p-value": level_result[1],
        "Difference p-value": diff_result[1],
        "Level stationary": level_result[1] < 0.05,
        "Difference stationary": diff_result[1] < 0.05
    })
# Display summary
adf_results_df = pd.DataFrame(adf_results)
print("\nStationarity Test Summary:")
print(adf_results_df.to_string(index=False))
# Investigate the integration order of unemployment

unemployment = "gr_unemployment_pct"

adf_sample["unemployment_diff2"] = (
    adf_sample[unemployment].diff().diff()
)

ols.adf_test(
    adf_sample,
    variable="unemployment_diff2"
)
# Select estimation period
train_start = pd.Period(
    estimation_window_start,
    freq="M"
)

kpss_sample = df.loc[
    train_start:forecast_origin
].copy()

# First difference
kpss_sample["unemployment_diff1"] = (
    kpss_sample["gr_unemployment_pct"].diff()
)

# Second difference
kpss_sample["unemployment_diff2"] = (
    kpss_sample["gr_unemployment_pct"].diff().diff()
)

# KPSS on unemployment levels
ols.kpss_test(
    kpss_sample,
    "gr_unemployment_pct"
)

# KPSS on first differences
ols.kpss_test(
    kpss_sample,
    "unemployment_diff1"
)

# KPSS on second differences
ols.kpss_test(
    kpss_sample,
    "unemployment_diff2"
)
print("\nEstimation sample verification")
print("First observation:", train.index.min())
print("Last observation:", train.index.max())
print("Number of observations:", len(train))

print("\nSelected lag orders:")
print(best_orders)

print("\nRegression formula:")
print(formula)
