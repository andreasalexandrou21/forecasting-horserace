"""Reproduce the numbers shown in the app. Run: python reproduce.py"""

import sys

from src.ols import models_tests_garch
from horserace import (
    DEFAULT_EVAL,
    HORIZONS,
    format_arima_spec,
    GARCH_LABEL,
    VOL_BENCH,
    format_ols_spec,
    load_data,
    run_mean_race,
    run_vol_race,
)


if __name__ == "__main__":
    sys.stdout.reconfigure(
        encoding="utf-8"
    )  # Δ in the OLS label; Windows pipes default to cp1252
    y, filled = load_data()
    print(
        f"Greek 10Y yield, {y.index[0]:%Y-%m} to {y.index[-1]:%Y-%m}, {len(y)} months; "
        f"interpolated: {', '.join(f'{d:%Y-%m}' for d in filled) or 'none'}"
    )
    for h in HORIZONS:
        _, board = run_mean_race(y, DEFAULT_EVAL, h)
        print(f"\nMean race, h={h}, evaluation window {DEFAULT_EVAL} months")
        spec = board.attrs["arima_spec"]
        print(
            f"{format_arima_spec(spec)} fixed by "
            "Box-Jenkins identification; expanding-window coefficient re-estimation"
        )
        print(
            f"{format_ols_spec(board.attrs['ols_spec'])}; lags by BIC on 2001-01..2015-01, "
            "expanding-window coefficient re-estimation"
        )
        print(board.round(4).to_string())
        print("\nForecast tests (DM two-sided, negative = first model better; CW one-sided)")
        print(board.attrs["tests"].round(4).to_string())
    for h in HORIZONS:
        _, board = run_vol_race(y, DEFAULT_EVAL, h)
        print(f"\nVolatility race, h={h}, evaluation window {DEFAULT_EVAL} months")
        print(
            f"GARCH = {GARCH_LABEL} on the ARIMA residuals vs {VOL_BENCH} variance; "
            "proxy = squared one-step ARIMA errors summed over the horizon"
        )
        print(board.round(4).to_string())
    print(
        "\nRobustness: OLS diagnostics and OLS-GARCH on their own window, 2015-02 to 2025-11"
    )
    models_tests_garch.main()
