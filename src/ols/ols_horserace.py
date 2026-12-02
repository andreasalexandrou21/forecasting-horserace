
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

from scipy.stats import jarque_bera
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import (
    acorr_breusch_godfrey,
    acorr_ljungbox,
    het_breuschpagan,
    het_white,
    het_arch,
)

import ols_helper as ols


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_START = pd.Period("2001-01", freq="M")
FIRST_TARGET = pd.Period("2015-01", freq="M")
LAST_TARGET = pd.Period("2025-11", freq="M")

VALIDATION_END = pd.Period("2020-12", freq="M")
TEST_START = pd.Period("2021-01", freq="M")

MAX_LAG = 6

WINDOWS = {
    "Expanding": None,
    "Rolling_60": 60,
    "Rolling_120": 120,
}

TARGET_LEVEL = "gr10y_yield_pct"
TARGET_CHANGE = "gr10y_yield_change"

ALL_VARIABLES = [
    "inflation",
    "german_yield",
    "unemployment",
    "interbank",
]

# Main model selected for detailed examination
FOCUS_MODEL = "M3_Diff_NoUnemp"

M3_EXPANDING = f"{FOCUS_MODEL}__Expanding"
M3_ROLLING = f"{FOCUS_MODEL}__Rolling_60"


# ============================================================
# 2. FORMATTING FUNCTIONS
# ============================================================

def print_section(title):
    print("\n" + "=" * 85)
    print(f"  {title}")
    print("=" * 85)


def print_table(df, decimals=4, index=False):

    if df.empty:
        print("No observations available.")
        return

    print(
        df.round(decimals).to_string(index=index)
    )


def format_p(p):

    if pd.isna(p):
        return "N/A"

    if p < 0.0001:
        return "<0.0001"

    return f"{p:.4f}"


def print_best_model(metrics, title):

    print_section(title)

    best = metrics.loc[
        metrics["RMSE_pp"].idxmin()
    ]

    print(f"Model              : {best['Model']}")
    print(f"RMSE               : {best['RMSE_pp']:.4f} pp")
    print(f"MAE                : {best['MAE_pp']:.4f} pp")
    print(f"Mean forecast error: {best['Mean_Error_pp']:+.4f} pp")
    print(f"Forecast months    : {int(best['N'])}")

    if best["OOS_R2_vs_Naive"] > 0:
        print("Result: Better RMSE than the naive benchmark.")

    elif best["OOS_R2_vs_Naive"] < 0:
        print("Result: Worse RMSE than the naive benchmark.")

    else:
        print("Result: Equal RMSE to the naive benchmark.")

    return str(best["Model"])


# ============================================================
# 3. DEFINE FOUR OLS MODELS
# ============================================================

MODEL_CONFIGS = {

    "M1_Levels_NoUnemp": {
        "target": TARGET_LEVEL,
        "differenced": False,
        "variables": [
            "inflation",
            "german_yield",
            "interbank",
        ],
    },

    "M2_Levels_Unemp": {
        "target": TARGET_LEVEL,
        "differenced": False,
        "variables": ALL_VARIABLES,
    },

    "M3_Diff_NoUnemp": {
        "target": TARGET_CHANGE,
        "differenced": True,
        "variables": [
            "inflation",
            "german_yield",
            "interbank",
        ],
    },

    "M4_Diff_Unemp": {
        "target": TARGET_CHANGE,
        "differenced": True,
        "variables": ALL_VARIABLES,
    },
}


# ============================================================
# 4. LOAD AND TRANSFORM DATA
# ============================================================

print_section("1. LOADING DATA")

raw = ols.load_data(
    ROOT / "data" / "fred_raw.csv"
)

# M3 and M4 forecast yield changes.
raw[TARGET_CHANGE] = (
    raw[TARGET_LEVEL].diff()
)

difference_schemes = {

    False: {
        "inflation": 0,
        "german_yield": 0,
        "unemployment": 0,
        "interbank": 0,
    },

    True: {
        "inflation": 1,
        "german_yield": 1,
        "unemployment": 2,
        "interbank": 1,
    },
}

prepared = {}

for differenced, orders in difference_schemes.items():

    prepared[differenced] = ols.create_lags(
        raw.copy(),
        max_lag=MAX_LAG,
        difference_orders=orders,
    )

print("Dataset starts   :", raw.index.min())
print("Dataset ends     :", raw.index.max())
print("Target           : Greek 10-year government yield")
print("Forecast horizon : One month ahead")
print("BIC selection    : Data through December 2014")


# ============================================================
# 5. INITIAL BIC LAG SELECTION
# ============================================================

print_section("2. INITIAL MODEL SPECIFICATIONS")

INITIAL_ORIGIN = FIRST_TARGET - 1

for model_name, config in MODEL_CONFIGS.items():

    data = prepared[config["differenced"]]

    best_orders, best_bic = ols.select_lags(
        df=data,
        target=config["target"],
        variables=config["variables"],
        max_lag=MAX_LAG,
        start=TRAIN_START,
        end=INITIAL_ORIGIN,
        include_crisis=False,
    )

    config["lag_orders"] = best_orders
    config["initial_bic"] = best_bic

    features = [
        f"{variable}_lag{lag}"
        for variable, order in best_orders.items()
        for lag in range(1, order + 1)
    ]

    config["features"] = features

    config["formula"] = (
        config["target"]
        + " ~ "
        + " + ".join(features)
    )

    # Common candidate sample for BIC selection.
    config["required_columns"] = [
        config["target"],
        *[
            f"{variable}_lag{lag}"
            for variable in config["variables"]
            for lag in range(1, MAX_LAG + 1)
        ],
    ]

    print(f"\n{model_name}")
    print("-" * 70)
    print("Target variable :", config["target"])
    print("Selected lags   :", best_orders)
    print(f"Initial BIC     : {best_bic:.4f}")
    print("Formula         :", config["formula"])


# ============================================================
# 6. RESIDUAL DIAGNOSTICS
# ============================================================

def run_diagnostics(model):

    residuals = np.asarray(model.resid)
    exog = model.model.exog

    bg = acorr_breusch_godfrey(
        model,
        nlags=4,
    )

    lb = acorr_ljungbox(
        residuals,
        lags=[4],
        return_df=True,
    )

    bp = het_breuschpagan(
        residuals,
        exog,
    )

    try:
        white = het_white(
            residuals,
            exog,
        )
        white_p = float(white[1])

    except (ValueError, AssertionError):
        white_p = np.nan

    arch = het_arch(
        residuals,
        nlags=4,
    )

    jb = jarque_bera(residuals)

    return {
        "N": int(model.nobs),
        "R2": model.rsquared,
        "Adjusted_R2": model.rsquared_adj,
        "DW": durbin_watson(residuals),
        "BG_p": bg[1],
        "LjungBox_p": lb["lb_pvalue"].iloc[0],
        "BP_p": bp[1],
        "White_p": white_p,
        "ARCH_p": arch[1],
        "JB_p": jb.pvalue,
    }


def print_diagnostic_interpretation(row):

    print_section(
        f"DIAGNOSTICS — {row['model']} / {row['window']}"
    )

    print("Snapshot      :", row["snapshot"])
    print("Forecast month:", row["forecast_month"])
    print("Observations  :", int(row["N"]))
    print(f"R-squared     : {row['R2']:.4f}")
    print(f"Adjusted R2   : {row['Adjusted_R2']:.4f}")
    print(f"Durbin-Watson : {row['DW']:.4f}")

    tests = {

        "BG_p": (
            "Breusch-Godfrey",
            "Serial correlation detected",
            "Serial correlation not rejected",
        ),

        "LjungBox_p": (
            "Ljung-Box",
            "Residual autocorrelation detected",
            "Autocorrelation not rejected",
        ),

        "BP_p": (
            "Breusch-Pagan",
            "Heteroskedasticity detected",
            "Heteroskedasticity not detected",
        ),

        "White_p": (
            "White",
            "Heteroskedasticity detected",
            "Heteroskedasticity not detected",
        ),

        "ARCH_p": (
            "ARCH LM",
            "ARCH effects detected",
            "ARCH effects not detected",
        ),

        "JB_p": (
            "Jarque-Bera",
            "Residual normality rejected",
            "Normality not rejected",
        ),
    }

    print("\nTests at the 5% significance level:\n")

    for column, (
        name, reject_text, no_reject_text
    ) in tests.items():

        p = row[column]

        if pd.isna(p):
            result = "Unavailable"

        elif p < 0.05:
            result = reject_text

        else:
            result = no_reject_text

        print(
            f"{name:<20} "
            f"p={format_p(p):<10} {result}"
        )


# ============================================================
# 7. ESTIMATION WINDOW FUNCTION
# ============================================================

def get_training_sample(
    data,
    origin,
    window,
    required_columns,
):

    if window is None:
        start = TRAIN_START

    else:
        start = origin - (window - 1)

    return data.loc[
        start:origin
    ].dropna(subset=required_columns)


# ============================================================
# 8. AUTOMATED FORECASTING
# ============================================================

print_section("3. RUNNING MONTHLY FORECASTS")

forecast_records = []
diagnostic_records = []

targets = pd.period_range(
    FIRST_TARGET,
    LAST_TARGET,
    freq="M",
)

for model_name, config in MODEL_CONFIGS.items():

    data = prepared[config["differenced"]]
    features = config["features"]

    for window_name, window in WINDOWS.items():

        first_snapshot = None
        last_snapshot = None

        count = 0

        for target in targets:

            origin = target - 1

            train = get_training_sample(
                data=data,
                origin=origin,
                window=window,
                required_columns=config["required_columns"],
            )

            next_x = data.reindex(
                [target]
            )[features]

            previous_yield = raw[TARGET_LEVEL].get(
                origin,
                np.nan,
            )

            actual_yield = raw[TARGET_LEVEL].get(
                target,
                np.nan,
            )

            # Only evaluate valid one-step forecasts.
            if (
                len(train) <= len(features) + 10
                or next_x.isna().any().any()
                or pd.isna(previous_yield)
                or pd.isna(actual_yield)
            ):
                continue

            # Re-estimate OLS at every forecast origin.
            model = smf.ols(
                config["formula"],
                data=train,
            ).fit()

            prediction = float(
                model.predict(next_x).iloc[0]
            )

            # Convert all forecasts into yield LEVELS.
            if config["differenced"]:
                forecast_yield = (
                    previous_yield + prediction
                )

            else:
                forecast_yield = prediction

            error = actual_yield - forecast_yield

            forecast_records.append({
                "target": target,
                "model": model_name,
                "window": window_name,
                "actual": actual_yield,
                "forecast": forecast_yield,
                "error": error,
                "absolute_error": abs(error),
            })

            if first_snapshot is None:
                first_snapshot = (target, model)

            last_snapshot = (target, model)
            count += 1

        # Residual diagnostics for first and last forecasts.
        if first_snapshot is not None:

            snapshots = {
                "First": first_snapshot,
                "Last": last_snapshot,
            }

            for snapshot_name, (
                snapshot_month,
                snapshot_model,
            ) in snapshots.items():

                diagnostic_records.append({
                    "model": model_name,
                    "window": window_name,
                    "snapshot": snapshot_name,
                    "forecast_month": str(snapshot_month),
                    **run_diagnostics(snapshot_model),
                })

        print(
            f"{model_name:<23} "
            f"{window_name:<12} "
            f"{count:>4} valid forecasts"
        )


# ============================================================
# 9. CREATE COMMON-MONTH FORECAST TABLE
# ============================================================

print_section("4. VERIFYING FORECAST OBSERVATIONS")

forecasts = pd.DataFrame(forecast_records)

if forecasts.empty:
    raise ValueError("No valid forecasts generated.")

forecasts["configuration"] = (
    forecasts["model"]
    + "__"
    + forecasts["window"]
)

wide = forecasts.pivot(
    index="target",
    columns="configuration",
    values="forecast",
)

expected = {
    f"{model}__{window}"
    for model in MODEL_CONFIGS
    for window in WINDOWS
}

missing = expected - set(wide.columns)

if missing:
    raise ValueError(
        f"Missing forecasting configurations: {missing}"
    )

# Ensure all 12 OLS configurations use the same months.
wide = wide.dropna(
    subset=list(expected)
)

if wide.empty:
    raise ValueError(
        "No common forecast months found."
    )

wide = wide.sort_index()

# Actual observed Greek yield.
wide["actual"] = raw[TARGET_LEVEL].reindex(
    wide.index
)

# Naive one-month-ahead forecast.
wide["Naive"] = pd.Series(
    {
        month: raw[TARGET_LEVEL].get(
            month - 1,
            np.nan,
        )
        for month in wide.index
    }
)

wide = wide.dropna(
    subset=["actual", "Naive"]
)

all_targets = pd.period_range(
    FIRST_TARGET,
    LAST_TARGET,
    freq="M",
)

excluded_months = all_targets.difference(
    wide.index
)

print("Requested period  :", FIRST_TARGET, "to", LAST_TARGET)
print("Valid months      :", len(wide))
print("OLS configurations:", len(expected))

print("\nExcluded months:")

if len(excluded_months):
    print(", ".join(map(str, excluded_months)))

else:
    print("None")


# ============================================================
# 10. FORECAST ACCURACY METRICS
# ============================================================

def calculate_metrics(data):

    if data.empty:
        raise ValueError("Evaluation sample is empty.")

    naive_errors = data["actual"] - data["Naive"]
    naive_mse = np.mean(naive_errors ** 2)

    records = []

    for name in data.columns:

        if name == "actual":
            continue

        errors = data["actual"] - data[name]

        mse = np.mean(errors ** 2)

        records.append({
            "Model": name,
            "N": len(errors),
            "RMSE_pp": np.sqrt(mse),
            "MAE_pp": np.mean(np.abs(errors)),
            "Mean_Error_pp": np.mean(errors),
            "OOS_R2_vs_Naive": (
                1 - mse / naive_mse
                if naive_mse > 0 else np.nan
            ),
        })

    return (
        pd.DataFrame(records)
        .sort_values("RMSE_pp")
        .reset_index(drop=True)
    )


# ============================================================
# 11. VALIDATION AND FINAL TEST PERIODS
# ============================================================

validation = wide.loc[
    FIRST_TARGET:VALIDATION_END
]

final_test = wide.loc[
    TEST_START:LAST_TARGET
]

if validation.empty or final_test.empty:
    raise ValueError(
        "Validation or final test period is empty."
    )

validation_metrics = calculate_metrics(validation)
final_metrics = calculate_metrics(final_test)
full_metrics = calculate_metrics(wide)


# ============================================================
# 12. MODEL SELECTION — VALIDATION ONLY
# ============================================================

print_section("5. VALIDATION — MODEL SELECTION")

print(
    "Period:",
    validation.index.min(),
    "to",
    validation.index.max(),
)

print("Months:", len(validation))

print("\nModels ranked by RMSE:\n")
print_table(validation_metrics)

best_overall = print_best_model(
    validation_metrics,
    "BEST OVERALL VALIDATION MODEL"
)

ols_validation = validation_metrics[
    validation_metrics["Model"] != "Naive"
].copy()

best_ols = print_best_model(
    ols_validation,
    "BEST OLS MODEL — VALIDATION"
)

rolling_validation = ols_validation[
    ols_validation["Model"].str.contains("Rolling_")
].copy()

best_rolling = print_best_model(
    rolling_validation,
    "BEST ROLLING OLS — VALIDATION"
)


# ============================================================
# 13. FINAL PSEUDO-OUT-OF-SAMPLE EVALUATION
# ============================================================

print_section("6. FINAL OUT-OF-SAMPLE EVALUATION")

print(
    "Period:",
    final_test.index.min(),
    "to",
    final_test.index.max(),
)

print("Months:", len(final_test))

print("\nAll configurations ranked by RMSE:\n")
print_table(final_metrics)

selected_names = list(dict.fromkeys([
    "Naive",
    best_overall,
    best_ols,
    best_rolling,
    M3_EXPANDING,
    M3_ROLLING,
]))

selected_final = final_metrics[
    final_metrics["Model"].isin(selected_names)
].copy()

print_section(
    "VALIDATION-SELECTED MODELS AND M3 ON FINAL TEST"
)

print_table(selected_final)

print(
    "\nModel selection uses validation RMSE; "
    "final-period results evaluate performance."
)


# ============================================================
# 14. M3 EXPANDING VS M3 ROLLING VS NAIVE
# ============================================================

def compare_m3_period(data, period_name):

    print_section(
        f"7. M3 FORECAST COMPARISON — {period_name}"
    )

    selected = data[
        ["actual", M3_EXPANDING, M3_ROLLING, "Naive"]
    ].copy()

    selected = selected.rename(
        columns={
            "actual": "Actual_Yield",
            M3_EXPANDING: "M3_Expanding",
            M3_ROLLING: "M3_Rolling_60",
            "Naive": "Naive_Forecast",
        }
    )

    selected["Expanding_Error_pp"] = (
        selected["Actual_Yield"]
        - selected["M3_Expanding"]
    )

    selected["Rolling_Error_pp"] = (
        selected["Actual_Yield"]
        - selected["M3_Rolling_60"]
    )

    selected["Naive_Error_pp"] = (
        selected["Actual_Yield"]
        - selected["Naive_Forecast"]
    )

    results = []

    error_columns = {
        "M3 Expanding": "Expanding_Error_pp",
        "M3 Rolling 60": "Rolling_Error_pp",
        "Naive": "Naive_Error_pp",
    }

    for name, error_col in error_columns.items():

        errors = selected[error_col]

        results.append({
            "Model": name,
            "N": len(errors),
            "RMSE_pp": np.sqrt(
                np.mean(errors ** 2)
            ),
            "MAE_pp": np.mean(
                np.abs(errors)
            ),
            "Mean_Error_pp": np.mean(errors),
        })

    accuracy = (
        pd.DataFrame(results)
        .sort_values("RMSE_pp")
        .reset_index(drop=True)
    )

    print("Period:", selected.index.min(),
          "to", selected.index.max())

    print("Forecast months:", len(selected))

    print("\nForecast accuracy (lower is better):\n")
    print_table(accuracy)

    best = accuracy.iloc[0]

    print(
        f"\nLowest RMSE: {best['Model']} "
        f"({best['RMSE_pp']:.4f} pp)"
    )

    expanding_rmse = accuracy.loc[
        accuracy["Model"] == "M3 Expanding",
        "RMSE_pp"
    ].iloc[0]

    rolling_rmse = accuracy.loc[
        accuracy["Model"] == "M3 Rolling 60",
        "RMSE_pp"
    ].iloc[0]

    difference = rolling_rmse - expanding_rmse

    print("\nM3 window comparison:")

    if difference < 0:
        print(
            f"Rolling 60 improves RMSE over Expanding "
            f"by {abs(difference):.4f} pp."
        )

    elif difference > 0:
        print(
            f"Expanding improves RMSE over Rolling 60 "
            f"by {difference:.4f} pp."
        )

    else:
        print("Both M3 windows have equal RMSE.")

    return selected, accuracy


# Compare M3 across the full historical evaluation.
m3_full, m3_full_accuracy = compare_m3_period(
    wide,
    "FULL PERIOD 2015–2025"
)

# Compare M3 on the final evaluation period.
m3_final, m3_final_accuracy = compare_m3_period(
    final_test,
    "FINAL PERIOD 2021–2025"
)


# ============================================================
# 15. ACTUAL VS PREDICTED MONTHLY VALUES
# ============================================================

print_section("8. M3 — ACTUAL VS PREDICTED YIELDS")

print("Final evaluation period:")
print(
    m3_final.index.min(),
    "to",
    m3_final.index.max(),
)

print("\nLast 12 forecast months:\n")

display_columns = [
    "Actual_Yield",
    "M3_Expanding",
    "M3_Rolling_60",
    "Naive_Forecast",
    "Expanding_Error_pp",
    "Rolling_Error_pp",
]

print_table(
    m3_final[display_columns].tail(12),
    index=True,
)

print(
    "\nForecast errors are actual minus predicted "
    "yields, measured in percentage points."
)


# ============================================================
# 16. RESIDUAL DIAGNOSTICS
# ============================================================

diagnostics_df = pd.DataFrame(
    diagnostic_records
)

print_section("9. RESIDUAL DIAGNOSTICS — ALL MODELS")

diagnostic_columns = [
    "model",
    "window",
    "snapshot",
    "DW",
    "BG_p",
    "LjungBox_p",
    "BP_p",
    "White_p",
    "ARCH_p",
    "JB_p",
]

print_table(
    diagnostics_df[diagnostic_columns]
)

# Detailed diagnostics for M3 Expanding and Rolling 60.
for window_name in ["Expanding", "Rolling_60"]:

    selected_diagnostics = diagnostics_df[
        (diagnostics_df["model"] == FOCUS_MODEL)
        & (diagnostics_df["window"] == window_name)
        & (diagnostics_df["snapshot"] == "Last")
    ]

    if not selected_diagnostics.empty:
        print_diagnostic_interpretation(
            selected_diagnostics.iloc[0]
        )


# ============================================================
# 17. PLOT ACTUAL, EXPANDING, ROLLING, AND NAIVE
# ============================================================

print_section("10. PLOTTING M3 FORECAST COMPARISON")

# Use full 2015-2025 evaluation period.
plot_data = m3_full.copy()

plot_data.index = plot_data.index.to_timestamp()

fig, ax = plt.subplots(figsize=(15, 7))

ax.plot(
    plot_data.index,
    plot_data["Actual_Yield"],
    label="Actual Greek 10Y Yield",
    linewidth=2.5,
    color="black",
)

ax.plot(
    plot_data.index,
    plot_data["M3_Expanding"],
    label="M3 Expanding Window",
    linewidth=1.6,
    linestyle="--",
    color="tab:green",
)

ax.plot(
    plot_data.index,
    plot_data["M3_Rolling_60"],
    label="M3 Rolling 60-Month Window",
    linewidth=1.6,
    linestyle="-.",
    color="tab:orange",
)

# ax.plot(
#     plot_data.index,
#     plot_data["Naive_Forecast"],
#     label="Naive Benchmark",
#     linewidth=1.3,
#     linestyle=":",
#     color="tab:green",
# )

# Mark beginning of the final evaluation period.
test_boundary = TEST_START.to_timestamp()

ax.axvline(
    test_boundary,
    linestyle="--",
    linewidth=1.2,
    color="tab:red",
    alpha=0.75,
    label="Final Evaluation Begins (2021)",
)

ax.set_title(
    "Greek 10-Year Government Bond Yield\n"
    "M3 Expanding vs Rolling 60-Month Forecasts",
    fontsize=14,
)

ax.set_xlabel("Forecast Month")
ax.set_ylabel("Greek 10-Year Yield (%)")

ax.grid(alpha=0.25)
ax.legend(loc="best")

plt.tight_layout()
plt.show()


# ============================================================
# 18. OPTIONAL ERROR COMPARISON PLOT
# ============================================================

print_section("11. PLOTTING M3 FORECAST ERRORS")

error_data = m3_full.copy()

error_data.index = error_data.index.to_timestamp()

fig, ax = plt.subplots(figsize=(15, 5))

ax.plot(
    error_data.index,
    error_data["Expanding_Error_pp"],
    label="M3 Expanding Forecast Error",
    linewidth=1.4,
    color="tab:blue",
)

ax.plot(
    error_data.index,
    error_data["Rolling_Error_pp"],
    label="M3 Rolling 60 Forecast Error",
    linewidth=1.4,
    color="tab:orange",
)

ax.axhline(
    0,
    color="black",
    linewidth=1,
    linestyle=":",
)

ax.axvline(
    TEST_START.to_timestamp(),
    linestyle="--",
    color="tab:red",
    alpha=0.75,
    label="Final Evaluation Begins",
)

ax.set_title(
    "Greek 10-Year Yield Forecast Errors\n"
    "M3 Expanding vs Rolling 60-Month Windows",
)

ax.set_xlabel("Forecast Month")
ax.set_ylabel("Forecast Error (percentage points)")

ax.grid(alpha=0.25)
ax.legend()

plt.tight_layout()
plt.show()


# ============================================================
# 19. FINAL SUMMARY
# ============================================================

print_section("12. FINAL FORECASTING SUMMARY")

print("Forecast evaluation completed.")

print("\nMODEL SELECTION")
print("Best overall on validation :", best_overall)
print("Best OLS on validation     :", best_ols)
print("Best rolling OLS           :", best_rolling)

print("\nM3 — FINAL PERIOD ACCURACY")

print_table(m3_final_accuracy)

print("\nM3 — FULL PERIOD ACCURACY")

print_table(m3_full_accuracy)

print("\nFINAL INTERPRETATION")

final_best = m3_final_accuracy.iloc[0]

print(
    f"Lowest final-period RMSE among M3 expanding, "
    f"M3 rolling 60 and naive: {final_best['Model']}"
)

print(
    "Model rankings are based on observed forecast "
    "errors, not in-sample R-squared."
)

print(
    "M3 predicts monthly yield changes, which are "
    "added to the previous observed yield."
)

print(
    "The pseudo-out-of-sample evaluation uses "
    "historical data rather than real-time vintages."
)

print(
    "The final-period data have previously been examined, "
    "so the results are not an untouched holdout."
)

print("\nNo files or images were saved locally.")

# ============================================================
# DIAGNOSE M3 EXPANDING PHASE LAG
# Actual vs predicted monthly yield changes
# ============================================================

print_section("M3 EXPANDING — PHASE LAG DIAGNOSTIC")

phase_data = m3_full.copy()

# Actual monthly yield change:
# Actual current yield minus previous observed yield
phase_data["Actual_Change"] = (
    phase_data["Actual_Yield"]
    - phase_data["Naive_Forecast"]
)

# Predicted yield change:
# Expanding forecast minus previous observed yield
phase_data["Predicted_Change"] = (
    phase_data["M3_Expanding"]
    - phase_data["Naive_Forecast"]
)

# Forecast errors in yield changes
phase_data["Change_Error"] = (
    phase_data["Actual_Change"]
    - phase_data["Predicted_Change"]
)

print("\nMonthly yield-change forecasting accuracy")

change_rmse = np.sqrt(
    np.mean(phase_data["Change_Error"] ** 2)
)

change_mae = np.mean(
    np.abs(phase_data["Change_Error"])
)

print(f"RMSE: {change_rmse:.4f} pp")
print(f"MAE : {change_mae:.4f} pp")

print("\nActual vs predicted monthly changes:")
print(
    phase_data[
        ["Actual_Change", "Predicted_Change"]
    ].tail(12).round(4).to_string()
)

# Plot
plot_changes = phase_data.copy()
plot_changes.index = plot_changes.index.to_timestamp()

plt.figure(figsize=(14, 6))

plt.plot(
    plot_changes.index,
    plot_changes["Actual_Change"],
    label="Actual Monthly Yield Change",
    linewidth=1.8,
)

plt.plot(
    plot_changes.index,
    plot_changes["Predicted_Change"],
    label="M3 Expanding Predicted Change",
    linestyle="--",
    linewidth=1.8,
)

plt.axhline(
    0,
    color="black",
    linestyle=":",
    linewidth=1,
)

plt.title(
    "M3 Expanding: Actual vs Predicted Monthly "
    "Greek Yield Changes"
)

plt.xlabel("Month")
plt.ylabel("Yield Change (percentage points)")

plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.show()

# ============================================================
# LEAD-LAG CORRELATION ANALYSIS
# ============================================================

print_section("M3 EXPANDING — LEAD-LAG CORRELATIONS")

actual_changes = phase_data["Actual_Change"]
predicted_changes = phase_data["Predicted_Change"]

lag_results = []

for lag in range(-6, 7):

    correlation = (
        predicted_changes.corr(
            actual_changes.shift(-lag)
        )
    )

    lag_results.append({
        "Lag_Months": lag,
        "Correlation": correlation,
    })

lag_df = pd.DataFrame(lag_results)

print(lag_df.round(4).to_string(index=False))

valid_lags = lag_df.dropna(subset=["Correlation"])

if not valid_lags.empty:

    best_row = valid_lags.loc[
        valid_lags["Correlation"].idxmax()
    ]

    print("\nHighest sample correlation:")

    print(
        f"Lag: {int(best_row['Lag_Months'])} months"
    )

    print(
        f"Correlation: {best_row['Correlation']:.4f}"
    )

# ============================================================
# M3 EXPANDING — DIRECTIONAL ACCURACY
# ============================================================

print_section("M3 EXPANDING — DIRECTIONAL FORECAST ACCURACY")

direction_data = phase_data[
    ["Actual_Change", "Predicted_Change"]
].dropna().copy()

# Compare positive and negative changes.
# Exclude zero actual changes from directional scoring.
direction_data = direction_data[
    direction_data["Actual_Change"] != 0
]

actual_direction = np.sign(
    direction_data["Actual_Change"]
)

predicted_direction = np.sign(
    direction_data["Predicted_Change"]
)

correct_direction = (
    actual_direction == predicted_direction
)

direction_accuracy = (
    correct_direction.mean() * 100
)

print("Observations:", len(direction_data))

print(
    f"Correct directional forecasts: "
    f"{correct_direction.sum()}"
)

print(
    f"Directional accuracy: "
    f"{direction_accuracy:.2f}%"
)

# Positive vs negative direction counts
print("\nActual direction distribution:")

print(
    actual_direction.value_counts()
)

print("\nPredicted direction distribution:")

print(
    predicted_direction.value_counts()
)

# ============================================================
# M3 EXPANDING — FORECAST MAGNITUDE DIAGNOSTIC
# ============================================================

print_section("M3 EXPANDING — FORECAST MAGNITUDE DIAGNOSTIC")

actual = phase_data["Actual_Change"]
predicted = phase_data["Predicted_Change"]

print("\nActual monthly yield changes:")
print(f"Mean     : {actual.mean():+.4f} pp")
print(f"Std dev  : {actual.std():.4f} pp")
print(f"Mean abs : {actual.abs().mean():.4f} pp")

print("\nPredicted monthly yield changes:")
print(f"Mean     : {predicted.mean():+.4f} pp")
print(f"Std dev  : {predicted.std():.4f} pp")
print(f"Mean abs : {predicted.abs().mean():.4f} pp")

print("\nForecast variability ratio:")
print(
    f"{predicted.std() / actual.std():.4f}"
)

# Compare errors during large and small yield movements
diagnostic = phase_data[
    ["Actual_Change", "Predicted_Change"]
].dropna().copy()

diagnostic["Absolute_Actual_Change"] = (
    diagnostic["Actual_Change"].abs()
)

diagnostic["Absolute_Forecast_Error"] = (
    diagnostic["Actual_Change"]
    - diagnostic["Predicted_Change"]
).abs()

threshold = diagnostic[
    "Absolute_Actual_Change"
].median()

diagnostic["Movement_Size"] = np.where(
    diagnostic["Absolute_Actual_Change"] > threshold,
    "Large movement",
    "Small movement",
)

summary = diagnostic.groupby(
    "Movement_Size"
).agg(
    N=("Absolute_Forecast_Error", "size"),
    MAE_pp=("Absolute_Forecast_Error", "mean"),
    Mean_Actual_Movement=(
        "Absolute_Actual_Change", "mean"
    ),
)

print("\nForecast errors by movement size:")
print(summary.round(4).to_string())

# ============================================================
# M3 VS NAIVE — PERFORMANCE BY MOVEMENT SIZE
# ============================================================

print_section("M3 VS NAIVE — LARGE AND SMALL MOVEMENTS")

# Naive predicts zero monthly yield change.
diagnostic["Naive_Absolute_Error"] = (
    diagnostic["Actual_Change"].abs()
)

diagnostic["M3_Squared_Error"] = (
    diagnostic["Actual_Change"]
    - diagnostic["Predicted_Change"]
) ** 2

diagnostic["Naive_Squared_Error"] = (
    diagnostic["Actual_Change"] ** 2
)

results = []

for category, group in diagnostic.groupby("Movement_Size"):

    m3_rmse = np.sqrt(
        group["M3_Squared_Error"].mean()
    )

    naive_rmse = np.sqrt(
        group["Naive_Squared_Error"].mean()
    )

    results.append({
        "Movement": category,
        "N": len(group),
        "M3_RMSE": m3_rmse,
        "Naive_RMSE": naive_rmse,
        "M3_MAE": group[
            "Absolute_Forecast_Error"
        ].mean(),
        "Naive_MAE": group[
            "Naive_Absolute_Error"
        ].mean(),
    })

movement_results = pd.DataFrame(results)

movement_results["RMSE_Difference"] = (
    movement_results["M3_RMSE"]
    - movement_results["Naive_RMSE"]
)

print(
    movement_results.round(4).to_string(index=False)
)

print(
    "\nPositive RMSE difference means M3 performs "
    "worse than the naive benchmark."
)

# ============================================================
# 20. M3 EXPANDING — COMPLETE ECONOMETRIC DIAGNOSTICS
# ============================================================

import statsmodels.api as sm

from scipy.stats import f as f_distribution

from statsmodels.stats.outliers_influence import (
    variance_inflation_factor,
)

from statsmodels.stats.diagnostic import (
    breaks_cusumolsresid,
    linear_reset,
)

from statsmodels.tsa.stattools import adfuller, kpss


print_section("13. M3 EXPANDING — ECONOMETRIC EVALUATION")

M3_NAME = "M3_Diff_NoUnemp"

m3_config = MODEL_CONFIGS[M3_NAME]
m3_data = prepared[True]

m3_features = m3_config["features"]
m3_formula = m3_config["formula"]

# Use the original pre-forecast estimation period.
# This avoids estimating diagnostics on future test data.
m3_train = m3_data.loc[
    TRAIN_START:FIRST_TARGET - 1
].dropna(
    subset=m3_config["required_columns"]
).copy()

print("Model:", M3_NAME)
print("Estimation period:", m3_train.index.min(),
      "to", m3_train.index.max())
print("Observations:", len(m3_train))
print("Explanatory variables:", m3_features)

print("\nRegression equation:")
print(m3_formula)


# ============================================================
# 21. ORIGINAL OLS AND HAC-ROBUST ESTIMATION
# ============================================================

print_section("14. M3 — COEFFICIENTS AND T-STATISTICS")

# Conventional OLS
m3_ols = smf.ols(
    m3_formula,
    data=m3_train,
).fit()

# Newey-West HAC-robust standard errors
m3_hac = smf.ols(
    m3_formula,
    data=m3_train,
).fit(
    cov_type="HAC",
    cov_kwds={"maxlags": 4},
)

coefficient_table = pd.DataFrame({
    "Coefficient": m3_ols.params,
    "OLS_SE": m3_ols.bse,
    "OLS_t": m3_ols.tvalues,
    "OLS_p": m3_ols.pvalues,
    "HAC_SE": m3_hac.bse,
    "HAC_z": m3_hac.tvalues,
    "HAC_p": m3_hac.pvalues,
})

coefficient_table["HAC_Significant_5pct"] = (
    coefficient_table["HAC_p"] < 0.05
)

print("\nOLS versus Newey-West HAC inference:\n")
print(coefficient_table.round(4).to_string())

print("\nModel goodness of fit:")
print(f"R-squared          : {m3_ols.rsquared:.4f}")
print(f"Adjusted R-squared : {m3_ols.rsquared_adj:.4f}")
print(f"AIC                : {m3_ols.aic:.4f}")
print(f"BIC                : {m3_ols.bic:.4f}")

print("\nJoint significance of explanatory variables:")
print(f"Conventional F-statistic: {m3_ols.fvalue:.4f}")
print(f"Conventional F p-value  : {m3_ols.f_pvalue:.6f}")

# HAC-robust joint test: all slopes equal zero
joint_restrictions = ", ".join(
    f"{feature} = 0"
    for feature in m3_features
)

joint_hac = m3_hac.wald_test(
    joint_restrictions,
    scalar=True,
)

print(f"HAC Wald statistic      : {float(joint_hac.statistic):.4f}")
print(f"HAC Wald p-value        : {float(joint_hac.pvalue):.6f}")

print("\nInterpretation:")
print(
    "HAC adjusts coefficient uncertainty for "
    "autocorrelation and heteroskedasticity."
)
print(
    "The OLS coefficients and point forecasts "
    "do not change."
)
print(
    "HAC_z uses the robust asymptotic normal reference "
    "distribution rather than the conventional OLS t test."
)


# ============================================================
# 22. SERIAL CORRELATION AND HETEROSKEDASTICITY
# ============================================================

print_section("15. M3 — RESIDUAL ASSUMPTION TESTS")

m3_diagnostics = run_diagnostics(m3_ols)

diagnostic_tests = {
    "Breusch-Godfrey (lag 4)": (
        "BG_p",
        "No serial correlation",
    ),
    "Ljung-Box (lag 4)": (
        "LjungBox_p",
        "No residual autocorrelation",
    ),
    "Breusch-Pagan": (
        "BP_p",
        "Homoskedasticity",
    ),
    "White": (
        "White_p",
        "Homoskedasticity",
    ),
    "ARCH LM (lag 4)": (
        "ARCH_p",
        "No ARCH effects",
    ),
    "Jarque-Bera": (
        "JB_p",
        "Normally distributed errors",
    ),
}

test_records = []

for test_name, (column, null_hypothesis) in diagnostic_tests.items():

    p = m3_diagnostics[column]

    if pd.isna(p):
        decision = "Unavailable"
    elif p < 0.05:
        decision = "Reject H0"
    else:
        decision = "Fail to reject H0"

    test_records.append({
        "Test": test_name,
        "Null hypothesis": null_hypothesis,
        "p-value": p,
        "Decision_5pct": decision,
    })

diagnostic_summary = pd.DataFrame(test_records)

print("\nResidual diagnostic tests:\n")
print(diagnostic_summary.round(6).to_string(index=False))

print("\nDurbin-Watson:",
      f"{m3_diagnostics['DW']:.4f}")

print(
    "\nNote: These diagnostic p-values describe the "
    "original OLS residuals. HAC does not change them."
)


# ============================================================
# 23. MULTICOLLINEARITY — VIF
# ============================================================

print_section("16. M3 — MULTICOLLINEARITY TESTS")

X_m3 = m3_ols.model.exog
exog_names = m3_ols.model.exog_names

vif_records = []

for j, name in enumerate(exog_names):

    if name == "Intercept":
        continue

    vif_value = variance_inflation_factor(
        X_m3, j
    )

    vif_records.append({
        "Variable": name,
        "VIF": vif_value,
        "Tolerance": (
            1 / vif_value
            if vif_value > 0 else np.nan
        ),
    })

vif_table = pd.DataFrame(vif_records)

print("\nVariance Inflation Factors:\n")
print(vif_table.round(4).to_string(index=False))

print("\nPairwise correlations between regressors:\n")
print(
    m3_train[m3_features]
    .corr()
    .round(4)
    .to_string()
)

print("\nDesign matrix condition number:")
print(f"{m3_ols.condition_number:.4f}")

print(
    "\nVIF above 5 may warrant investigation; "
    "VIF above 10 is often treated as substantial."
)
print(
    "These are guidelines, not formal significance tests."
)


# ============================================================
# 24. STATIONARITY OF M3 VARIABLES
# ============================================================

print_section("17. M3 — STATIONARITY TESTS")

stationarity_records = []

for variable in [
    m3_config["target"],
    *m3_features,
]:

    series = m3_train[variable].dropna()

    adf = adfuller(
        series,
        regression="c",
        autolag="AIC",
    )

    kpss_result = kpss(
        series,
        regression="c",
        nlags="auto",
    )

    stationarity_records.append({
        "Variable": variable,
        "ADF_p": adf[1],
        "KPSS_p": kpss_result[1],
        "ADF_Reject_UnitRoot": adf[1] < 0.05,
        "KPSS_Reject_Stationarity": (
            kpss_result[1] < 0.05
        ),
    })

stationarity_table = pd.DataFrame(
    stationarity_records
)

print(stationarity_table.round(5).to_string(index=False))

print("\nADF H0: Unit root.")
print("KPSS H0: Stationarity.")
print(
    "Results can be distorted by structural breaks "
    "and should not be treated as definitive proof."
)


# ============================================================
# 25. CHOW TEST — OCTOBER 2009
# ============================================================

print_section("18. M3 — CHOW STRUCTURAL BREAK TEST")

BREAK_DATE = pd.Period("2009-10", freq="M")

before = m3_train.loc[
    m3_train.index < BREAK_DATE
]

after = m3_train.loc[
    m3_train.index >= BREAK_DATE
]

k = int(m3_ols.df_model + 1)

print("Break date:", BREAK_DATE)
print("Before observations:", len(before))
print("After observations :", len(after))
print("Parameters         :", k)

if len(before) > k and len(after) > k:

    model_before = smf.ols(
        m3_formula,
        data=before,
    ).fit()

    model_after = smf.ols(
        m3_formula,
        data=after,
    ).fit()

    rss_pooled = m3_ols.ssr

    rss_split = (
        model_before.ssr + model_after.ssr
    )

    n_total = len(before) + len(after)

    chow_f = (
        ((rss_pooled - rss_split) / k)
        /
        (rss_split / (n_total - 2 * k))
    )

    chow_p = f_distribution.sf(
        chow_f,
        k,
        n_total - 2 * k,
    )

    print(f"\nChow F-statistic: {chow_f:.4f}")
    print(f"Chow p-value    : {chow_p:.6f}")

    if chow_p < 0.05:
        print(
            "Classical Chow test rejects "
            "parameter stability."
        )
    else:
        print(
            "Classical Chow test does not reject "
            "parameter stability."
        )

    coefficient_comparison = pd.DataFrame({
        "Before": model_before.params,
        "After": model_after.params,
    })

    coefficient_comparison["Difference"] = (
        coefficient_comparison["After"]
        - coefficient_comparison["Before"]
    )

    print("\nPre-break versus post-break coefficients:\n")

    print(
        coefficient_comparison
        .round(4)
        .to_string()
    )

else:
    print(
        "Chow test skipped: insufficient "
        "observations on either side."
    )

print(
    "\nImportant: The classical Chow test assumes "
    "an appropriate error structure. Serial correlation "
    "or heteroskedasticity can invalidate its usual "
    "F-reference distribution."
)


# ============================================================
# 26. ADDITIONAL SPECIFICATION AND STABILITY TESTS
# ============================================================

print_section("19. M3 — ADDITIONAL SPECIFICATION TESTS")

# Ramsey RESET: omitted nonlinear functional forms
try:
    reset_result = linear_reset(
        m3_ols,
        power=2,
        use_f=True,
    )

    print(
        f"Ramsey RESET p-value : "
        f"{float(reset_result.pvalue):.6f}"
    )

except (ValueError, AssertionError) as error:
    print("RESET unavailable:", error)

# CUSUM: parameter stability diagnostic
try:
    cusum = breaks_cusumolsresid(
        m3_ols.resid,
        ddof=k,
    )

    print(f"CUSUM statistic      : {cusum[0]:.4f}")
    print(f"CUSUM p-value        : {cusum[1]:.6f}")

except (ValueError, AssertionError) as error:
    print("CUSUM unavailable:", error)

print(
    "\nRESET and CUSUM are additional specification "
    "diagnostics. Their conventional p-values also "
    "require appropriate statistical assumptions."
)



