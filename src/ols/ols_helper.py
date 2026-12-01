import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.stattools import kpss
from scipy.stats import f
import statsmodels.formula.api as smf

def load_data(file_path):
    """
    Load monthly economic data and create a continuous
    monthly index.
    """

    # Read the original CSV
    df = pd.read_csv(file_path)

    # Convert date column to monthly periods
    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M")

    # Set month as the index and sort chronologically
    df = df.set_index("month").sort_index()

    # Create a complete monthly calendar
    calendar = pd.period_range(
        df.index.min(),
        df.index.max(),
        freq="M"
    )

    # Preserve missing months as NaN
    df = df.reindex(calendar)

    return df


from scipy.stats import f
import statsmodels.formula.api as smf
import pandas as pd


def chow_test(df, formula, break_date):
    """
    Classical Chow test for a prespecified break date.

    break_date marks the first month of the second regime.
    """

    break_date = pd.Period(break_date, freq="M")

    before = df.loc[df.index < break_date]
    after = df.loc[df.index >= break_date]

    pooled = smf.ols(formula, data=df).fit()
    model_before = smf.ols(formula, data=before).fit()
    model_after = smf.ols(formula, data=after).fit()

    # Number of estimated parameters including intercept
    k = len(pooled.params)

    n1 = int(model_before.nobs)
    n2 = int(model_after.nobs)

    if n1 <= k or n2 <= k:
        raise ValueError(
            "Insufficient observations on one side of the break."
        )

    rss_pooled = sum(pooled.resid ** 2)
    rss_before = sum(model_before.resid ** 2)
    rss_after = sum(model_after.resid ** 2)

    numerator = (
        rss_pooled - rss_before - rss_after
    ) / k

    denominator = (
        rss_before + rss_after
    ) / (n1 + n2 - 2 * k)

    f_stat = numerator / denominator

    p_value = f.sf(
        f_stat,
        k,
        n1 + n2 - 2 * k
    )

    return {
        "break_date": str(break_date),
        "F_statistic": f_stat,
        "p_value": p_value,
        "n_before": n1,
        "n_after": n2
    }

def create_lags(df, max_lag=6, difference_orders=None):
    """
    Transform predictors using specified difference orders
    and generate lags 1 through max_lag.
    """
    df = df.copy()
    variables = {
        "inflation": "gr_hicp_annual_rate_pct",
        "german_yield": "de10y_yield_pct",
        "unemployment": "gr_unemployment_pct",
        "interbank": "gr3m_interbank_pct"
    }
    if difference_orders is None:
        difference_orders = {}
    for name, column in variables.items():
        # Get the specified difference order
        d = difference_orders.get(name, 0)
        if d not in (0, 1, 2):
            raise ValueError(
                f"Invalid difference order for {name}: {d}"
            )
        # Transform the original variable
        transformed = df[column].copy()

        for _ in range(d):
            transformed = transformed.diff()
        # Generate lagged transformed variables
        for lag in range(1, max_lag + 1):
            df[f"{name}_lag{lag}"] = transformed.shift(lag)
    return df

def create_crisis_dummy(df, crisis_periods):
    """
    Create a crisis dummy from specified monthly date ranges.
    """
    df = df.copy()
    df["crisis_dummy"] = 0
    for start, end in crisis_periods:
        start = pd.Period(start, freq="M")
        end = pd.Period(end, freq="M")
        df.loc[start:end, "crisis_dummy"] = 1
    return df
from itertools import product
import statsmodels.formula.api as smf


def select_lags(df, target, variables, max_lag, start, end, include_crisis=False):
    """
    Select lag orders for each variable using BIC.
    Each selected order includes lags 1 through p.
    The crisis dummy is optional.
    """
    # Fix the estimation sample for fair comparison
    all_lags = [
        f"{variable}_lag{lag}"
        for variable in variables
        for lag in range(1, max_lag + 1)
    ]
    # Define required columns
    required_columns = [target, *all_lags]
    if include_crisis:
        required_columns.append("crisis_dummy")
    # Use the same estimation sample for all models
    sample = df.loc[start:end].dropna(
        subset=required_columns
    )
    if sample.empty:
        raise ValueError(
            "No complete training observations."
        )
    # Initialise BIC comparison
    best_bic = float("inf")
    best_orders = None
    # Try every combination of lag orders
    for orders in product(
        range(1, max_lag + 1),
        repeat=len(variables)
    ):
        features = [
            f"{variable}_lag{lag}"
            for variable, order in zip(variables, orders)
            for lag in range(1, order + 1)
        ]
        # Include crisis dummy only when requested
        if include_crisis:
            features.append("crisis_dummy")
        # Construct and estimate the OLS model
        formula = target + " ~ " + " + ".join(features)
        model = smf.ols(
            formula,
            data=sample
        ).fit()
        # Store the model with the lowest BIC
        if model.bic < best_bic:
            best_bic = model.bic
            best_orders = dict(zip(variables, orders))
    return best_orders, best_bic



def adf_test(df, variable):
    """
    Perform the Augmented Dickey-Fuller unit root test.
    """
    series = df[variable].dropna()
    result = adfuller(
        series,
        regression="c",
        autolag="AIC"
    )
    print(f"\nADF Test: {variable}")
    print(f"ADF Statistic: {result[0]:.4f}")
    print(f"p-value: {result[1]:.6f}")
    print(f"Selected lag: {result[2]}")
    print(f"Observations: {result[3]}")
    print("\nCritical Values:")
    for level, value in result[4].items():
        print(f"{level}: {value:.4f}")
    if result[1] < 0.05:
        print("Reject H0: Evidence of stationarity.")
    else:
        print("Fail to reject H0: Insufficient evidence of stationarity.")
    return result

def kpss_test(df, variable):
    """
    KPSS test for level stationarity.
    H0: The series is stationary.
    H1: The series is nonstationary.
    """
    series = df[variable].dropna()
    result = kpss(
        series,
        regression="c",
        nlags="auto"
    )
    print(f"\nKPSS Test: {variable}")
    print(f"KPSS Statistic: {result[0]:.4f}")
    print(f"p-value: {result[1]:.6f}")
    print(f"Selected lags: {result[2]}")
    print("\nCritical Values:")
    for level, value in result[3].items():
        print(f"{level}: {value:.4f}")
    if result[1] < 0.05:
        print("Reject H0: Evidence against stationarity.")
    else:
        print("Fail to reject H0: Stationarity not rejected.")
    return result

def compare_restricted_unrestricted(df, target, features):
    """
    Compare restricted and unrestricted OLS models.

    Restricted: excludes unemployment.
    Unrestricted: includes unemployment.

    Both models use identical observations.
    """

    # 1. Identify unemployment variables
    unemployment_features = [
        feature for feature in features
        if feature.startswith("unemployment_lag")
    ]

    # 2. Identify the remaining predictors
    restricted_features = [
        feature for feature in features
        if feature not in unemployment_features
    ]

    if not unemployment_features:
        raise ValueError(
            "No unemployment variables found in features."
        )

    # 3. Use identical observations for both models
    sample = df.dropna(
        subset=[target, *features]
    )

    # 4. Construct regression formulas
    restricted_formula = (
        target + " ~ " + " + ".join(restricted_features)
    )

    unrestricted_formula = (
        target + " ~ " + " + ".join(features)
    )

    # 5. Estimate both models
    restricted_model = smf.ols(
        restricted_formula,
        data=sample
    ).fit()

    unrestricted_model = smf.ols(
        unrestricted_formula,
        data=sample
    ).fit()

    # 6. Classical partial F-test
    f_stat, p_value, df_diff = (
        unrestricted_model.compare_f_test(
            restricted_model
        )
    )

    return {
        "restricted_model": restricted_model,
        "unrestricted_model": unrestricted_model,
        "F_statistic": f_stat,
        "p_value": p_value,
        "number_restrictions": df_diff,
        "restricted_features": restricted_features,
        "unemployment_features": unemployment_features,
        "n_observations": len(sample),
        "Unrestricted_BIC": unrestricted_model.bic,
        "Restricted_BIC": restricted_model.bic
    }
