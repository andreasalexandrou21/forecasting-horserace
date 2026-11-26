"""Reproduce the numbers shown in the app. Run: python reproduce.py"""

from horserace import (
    DEFAULT_EVAL,
    HORIZONS,
    format_arima_spec,
    load_data,
    run_mean_race,
)


if __name__ == "__main__":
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
            f"Selected {format_arima_spec(spec['order'], spec['trend'])} by BIC "
            f"({spec['bic']:.2f}; {spec['candidates']} converged candidates)"
        )
        print(board.round(4).to_string())
