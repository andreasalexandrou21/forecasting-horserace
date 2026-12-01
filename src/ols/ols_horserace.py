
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

OUTPUT_DIR = ROOT / "outputs" / "ols"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

# The model to examine in detail
FOCUS_MODEL = "M3_Diff_NoUnemp"
FOCUS_WINDOW = "Rolling_60"
FOCUS_CONFIG = f"{FOCUS_MODEL}__{FOCUS_WINDOW}"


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

    best = metrics.loc[metrics["RMSE_pp"].idxmin()]

    print(f"Model             : {best['Model']}")
    print(f"RMSE              : {best['RMSE_pp']:.4f} pp")
    print(f"MAE               : {best['MAE_pp']:.4f} pp")
    print(f"Mean forecast error: {best['Mean_Error_pp']:+.4f} pp")
    print(f"Forecast months   : {int(best['N'])}")

    if best["OOS_R2_vs_Naive"] > 0:
        print("Result: Better RMSE than the naive benchmark.")
    elif best["OOS_R2_vs_Naive"] < 0:
        print("Result: Worse RMSE than the naive benchmark.")
    else:
        print("Result: Same RMSE as the naive benchmark.")

    return str(best["Model"])


# ============================================================
# 3. DEFINE FOUR OLS MODELS — NO M5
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

# Only M3 and M4 use first-differenced yields
raw[TARGET_CHANGE] = raw[TARGET_LEVEL].diff()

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

print("Dataset starts :", raw.index.min())
print("Dataset ends   :", raw.index.max())
print("Forecast target: Greek 10-year yield (%)")
print("Forecast horizon: One month ahead")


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

    # Common candidate sample used for BIC selection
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
        model, nlags=4
    )

    lb = acorr_ljungbox(
        residuals,
        lags=[4],
        return_df=True,
    )

    bp = het_breuschpagan(
        residuals, exog
    )

    try:
        white = het_white(residuals, exog)
        white_p = float(white[1])
    except (ValueError, AssertionError):
        white_p = np.nan

    arch = het_arch(
        residuals, nlags=4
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

    print_section("M3 ROLLING MODEL — RESIDUAL DIAGNOSTICS")

    print("Model         :", row["model"])
    print("Window        :", row["window"])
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
            "No significant serial correlation detected",
        ),
        "LjungBox_p": (
            "Ljung-Box",
            "Residual autocorrelation detected",
            "Residual autocorrelation not rejected",
        ),
        "BP_p": (
            "Breusch-Pagan",
            "Heteroskedasticity detected",
            "Homoskedasticity not rejected",
        ),
        "White_p": (
            "White",
            "Heteroskedasticity detected",
            "Homoskedasticity not rejected",
        ),
        "ARCH_p": (
            "ARCH LM",
            "ARCH effects detected",
            "ARCH effects not rejected",
        ),
        "JB_p": (
            "Jarque-Bera",
            "Normality rejected",
            "Normality not rejected",
        ),
    }

    print("\nTest results (5% significance level):")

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
                origin, np.nan
            )

            actual_yield = raw[TARGET_LEVEL].get(
                target, np.nan
            )

            if (
                len(train) <= len(features) + 10
                or next_x.isna().any().any()
                or pd.isna(previous_yield)
                or pd.isna(actual_yield)
            ):
                continue

            # Re-estimate at every forecast origin
            model = smf.ols(
                config["formula"],
                data=train,
            ).fit()

            prediction = float(
                model.predict(next_x).iloc[0]
            )

            # M3/M4 predict CHANGES; M1/M2 predict LEVELS.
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

        # Diagnostics on first and last fitted regressions
        if first_snapshot is not None:

            for snapshot_name, (
                snapshot_month, snapshot_model
            ) in {
                "First": first_snapshot,
                "Last": last_snapshot,
            }.items():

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
            f"{count:>4} forecasts"
        )


# ============================================================
# 9. CREATE COMMON-MONTH FORECAST TABLE
# ============================================================

print_section("4. VERIFYING FORECAST OBSERVATIONS")

forecasts = pd.DataFrame(forecast_records)

if forecasts.empty:
    raise ValueError("No valid forecasts generated.")

forecasts["configuration"] = (
    forecasts["model"] + "__" + forecasts["window"]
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

# Ensure every configuration is evaluated on identical dates
wide = wide.dropna(subset=list(expected))

if wide.empty:
    raise ValueError(
        "No common forecast months found."
    )

wide = wide.sort_index()

wide["actual"] = raw[TARGET_LEVEL].reindex(
    wide.index
)

wide["Naive"] = pd.Series(
    {
        month: raw[TARGET_LEVEL].get(
            month - 1, np.nan
        )
        for month in wide.index
    }
)

wide = wide.dropna(subset=["actual", "Naive"])

all_targets = pd.period_range(
    FIRST_TARGET,
    LAST_TARGET,
    freq="M",
)

excluded_months = all_targets.difference(
    wide.index
)

print("Requested period :", FIRST_TARGET, "to", LAST_TARGET)
print("Valid months     :", len(wide))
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

print("Period:", validation.index.min(),
      "to", validation.index.max())
print("Months:", len(validation))

print("\nModels ranked by RMSE:\n")
print_table(validation_metrics)

best_overall = print_best_model(
    validation_metrics,
    "BEST OVERALL VALIDATION MODEL"
)

ols_validation = validation_metrics[
    validation_metrics["Model"] != "Naive"
]

best_ols = print_best_model(
    ols_validation,
    "BEST OLS MODEL — VALIDATION"
)

rolling_validation = ols_validation[
    ols_validation["Model"].str.contains("Rolling_")
]

best_rolling = print_best_model(
    rolling_validation,
    "BEST ROLLING OLS — VALIDATION"
)


# ============================================================
# 13. FINAL PSEUDO-OUT-OF-SAMPLE EVALUATION
# ============================================================

print_section("6. FINAL OUT-OF-SAMPLE EVALUATION")

print("Period:", final_test.index.min(),
      "to", final_test.index.max())
print("Months:", len(final_test))

print("\nAll configurations ranked by RMSE:\n")
print_table(final_metrics)

selected_names = list(dict.fromkeys([
    "Naive",
    best_overall,
    best_ols,
    best_rolling,
    FOCUS_CONFIG,
]))

selected_final = final_metrics[
    final_metrics["Model"].isin(selected_names)
]

print_section("VALIDATION-SELECTED MODELS AND M3 ON FINAL TEST")

print_table(selected_final)

print(
    "\nNote: Rankings above describe final performance. "
    "Model selection was based on validation RMSE."
)


# ============================================================
# 14. M3 ROLLING 60 — ACTUAL VS PREDICTED
# ============================================================

print_section("7. M3 ROLLING 60 — FORECAST VERIFICATION")

comparison = final_test[
    ["actual", FOCUS_CONFIG, "Naive"]
].copy()

comparison["M3_Error_pp"] = (
    comparison["actual"] - comparison[FOCUS_CONFIG]
)

comparison["M3_Absolute_Error_pp"] = (
    comparison["M3_Error_pp"].abs()
)

comparison["Naive_Error_pp"] = (
    comparison["actual"] - comparison["Naive"]
)

comparison = comparison.rename(
    columns={
        "actual": "Actual_Yield",
        FOCUS_CONFIG: "M3_Predicted_Yield",
        "Naive": "Naive_Predicted_Yield",
    }
)

print("Model            :", FOCUS_MODEL)
print("Window           : Rolling 60 months")
print("Forecast horizon : One month")
print("Period           :", comparison.index.min(),
      "to", comparison.index.max())
print("Forecasts        :", len(comparison))

print("\nLast 12 forecast months:\n")

print_table(
    comparison.tail(12),
    index=True,
)


# ============================================================
# 15. M3 VS NAIVE — RMSE AND MAE
# ============================================================

print_section("8. M3 ROLLING 60 VS NAIVE BENCHMARK")

m3_errors = comparison["M3_Error_pp"]
naive_errors = comparison["Naive_Error_pp"]

m3_rmse = np.sqrt(np.mean(m3_errors ** 2))
naive_rmse = np.sqrt(np.mean(naive_errors ** 2))

m3_mae = np.mean(np.abs(m3_errors))
naive_mae = np.mean(np.abs(naive_errors))

m3_bias = np.mean(m3_errors)
naive_bias = np.mean(naive_errors)

verification = pd.DataFrame([
    {
        "Model": "M3 Rolling 60",
        "RMSE_pp": m3_rmse,
        "MAE_pp": m3_mae,
        "Mean_Error_pp": m3_bias,
    },
    {
        "Model": "Naive",
        "RMSE_pp": naive_rmse,
        "MAE_pp": naive_mae,
        "Mean_Error_pp": naive_bias,
    },
])

print_table(verification)

rmse_difference_pct = (
    (m3_rmse / naive_rmse - 1) * 100
    if naive_rmse > 0 else np.nan
)

print("\nInterpretation:")

if m3_rmse < naive_rmse:
    print("M3 has lower RMSE than the naive forecast.")
elif m3_rmse > naive_rmse:
    print("The naive forecast has lower RMSE than M3.")
else:
    print("M3 and naive have equal RMSE.")

print(
    f"M3 RMSE relative to naive: "
    f"{rmse_difference_pct:+.2f}%"
)

print(
    "Positive mean error means underprediction; "
    "negative mean error means overprediction."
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

# Detailed diagnostics specifically for M3 Rolling 60
m3_diagnostics = diagnostics_df[
    (diagnostics_df["model"] == FOCUS_MODEL)
    & (diagnostics_df["window"] == FOCUS_WINDOW)
    & (diagnostics_df["snapshot"] == "Last")
]

if not m3_diagnostics.empty:
    print_diagnostic_interpretation(
        m3_diagnostics.iloc[0]
    )


# ============================================================
# 17. PLOT M3 AGAINST ACTUAL YIELDS
# ============================================================

print_section("10. PLOTTING M3 ROLLING FORECASTS")

plot_data = comparison.copy()
plot_data.index = plot_data.index.to_timestamp()

plt.figure(figsize=(13, 6))

plt.plot(
    plot_data.index,
    plot_data["Actual_Yield"],
    label="Actual Greek 10Y Yield",
    linewidth=2,
)

plt.plot(
    plot_data.index,
    plot_data["M3_Predicted_Yield"],
    label="M3 Rolling 60-Month OLS",
    linestyle="--",
)

plt.plot(
    plot_data.index,
    plot_data["Naive_Predicted_Yield"],
    label="Naive Benchmark",
    linestyle=":",
)

plt.title(
    "Greek 10-Year Government Bond Yield\n"
    "M3 Rolling 60-Month Pseudo-Out-of-Sample Forecast"
)

plt.xlabel("Forecast Month")
plt.ylabel("Government Bond Yield (%)")

plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.show()

# ============================================================
# 19. FINAL SUMMARY
# ============================================================

print_section("11. FINAL FORECASTING SUMMARY")

print("Forecast evaluation completed.")

print("\nMODEL SELECTION")
print("Best overall on validation :", best_overall)
print("Best OLS on validation     :", best_ols)
print("Best rolling OLS           :", best_rolling)

print("\nM3 ROLLING 60 — FINAL TEST")
print(f"M3 RMSE     : {m3_rmse:.4f} pp")
print(f"M3 MAE      : {m3_mae:.4f} pp")
print(f"Naive RMSE  : {naive_rmse:.4f} pp")
print(f"Naive MAE   : {naive_mae:.4f} pp")

print("\nOUTPUT LOCATION")
print(OUTPUT_DIR)

print("\nIMPORTANT INTERPRETATION")
print(
    "M1/M2 forecast yield levels; "
    "M3/M4 forecast yield changes."
)
print(
    "All forecast accuracy comparisons use yield levels."
)
print(
    "A low RMSE is evidence of forecasting accuracy, "
    "not proof of correct economic specification."
)
print(
    "This is a pseudo-out-of-sample evaluation "
    "using historical data, not vintage real-time data."
)
print(
    "The final-period data have previously been examined, "
    "so this is not a completely untouched holdout."
)
