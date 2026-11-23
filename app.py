"""Forecasting Horserace dashboard (initial version). Run: python app.py"""

import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

from horserace import (
    DEFAULT_EVAL,
    HORIZONS,
    MIN_EVAL,
    load_data,
    run_mean_race,
)

Y, FILLED = load_data()
N = len(Y)

# One colour per model everywhere (Okabe-Ito, colourblind-safe). Add OLS/ARIMA/GARCH here.
COLORS = {
    "Actual": "#1f2328",
    "Naive": "#888888",
    "OLS": "#0072B2",
    "ARIMA": "#D55E00",
    "GARCH": "#009E73",
}
DASH = {"Actual": "solid", "Naive": "dot"}

EVENTS = {
    "2008-09-01": "GFC",
    "2010-05-01": "Bailout",
    "2012-03-01": "PSI",
    "2015-07-01": "Capital controls",
    "2020-03-01": "COVID",
}


def kpi(label, value, note=""):
    return html.Div(
        [
            html.Div(label, className="kpi-label"),
            html.Div(value, className="kpi-value"),
            html.Div(note, className="kpi-note"),
        ],
        className="kpi",
    )


def base_layout(fig, title):
    fig.update_layout(
        title=title,
        template="plotly_white",
        font_family="Arial, sans-serif",
        hovermode="x unified",
        margin=dict(l=50, r=20, t=50, b=40),
        yaxis_title="Yield (% p.a.)",
        legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
    )
    return fig


def data_figure(split, show_events):
    fig = go.Figure(
        go.Scatter(
            x=Y.index,
            y=Y,
            name="Greek 10Y yield",
            line=dict(color=COLORS["Actual"], width=2),
        )
    )
    fig.add_vrect(
        x0=Y.index[0],
        x1=split,
        fillcolor="#0072B2",
        opacity=0.07,
        line_width=0,
        annotation_text="Estimation window",
        annotation_position="top left",
    )
    fig.add_vline(x=split, line_dash="dash", line_color="#555")
    fig.add_annotation(
        x=split,
        y=1,
        yref="paper",
        text="Evaluation starts",
        showarrow=False,
        xanchor="left",
        yanchor="top",
    )
    if len(FILLED):
        fig.add_trace(
            go.Scatter(
                x=FILLED,
                y=Y[FILLED],
                mode="markers",
                name="Interpolated (missing in source)",
                marker=dict(
                    symbol="circle-open", size=10, color="#D55E00", line_width=2
                ),
            )
        )
    if show_events:
        for d, label in EVENTS.items():
            # add_vline(annotation_text=...) breaks on date axes, so line and label are separate calls
            fig.add_vline(x=d, line_dash="dot", line_color="#bbb", line_width=1)
            # labels sit above the plot so they never cover the 2012 spike
            fig.add_annotation(
                x=d,
                y=1,
                yref="paper",
                text=label,
                showarrow=False,
                yanchor="bottom",
                font=dict(size=10, color="#777"),
            )
    fig.update_xaxes(
        rangeslider_visible=True,
        rangeselector=dict(
            buttons=[
                dict(count=5, label="5Y", step="year", stepmode="backward"),
                dict(count=10, label="10Y", step="year", stepmode="backward"),
                dict(step="all", label="All"),
            ]
        ),
    )
    # page header already names the series; the hint under the chart explains the marker
    return base_layout(fig, None).update_layout(showlegend=False, margin_t=40)


def race_figure(fc, h):
    fig = go.Figure()
    for col in fc.columns:
        fig.add_trace(
            go.Scatter(
                x=fc.index,
                y=fc[col],
                name=col,
                line=dict(
                    color=COLORS.get(col),
                    dash=DASH.get(col, "dash"),
                    width=2 if col == "Actual" else 1.5,
                ),
            )
        )
    return base_layout(fig, f"{h}-step-ahead forecasts vs actual, evaluation window")


def scoreboard(board):
    best = board["RMSE"].idxmin()
    head = html.Tr([html.Th("Model")] + [html.Th(c) for c in board.columns])
    rows = [
        html.Tr(
            [html.Td(m)] + [html.Td(f"{v:.3f}") for v in r],
            className="best" if m == best else "",
        )
        for m, r in board.iterrows()
    ]
    return html.Table([html.Thead(head), html.Tbody(rows)], className="board")


controls = html.Div(
    [
        html.H3("Controls"),
        html.Label("Evaluation window (months)", htmlFor="n-eval"),
        dcc.Slider(
            id="n-eval",
            min=MIN_EVAL,
            max=N // 2,
            step=6,
            value=DEFAULT_EVAL,
            marks={v: str(v) for v in range(MIN_EVAL, N // 2 + 1, 30)},
            tooltip={"placement": "bottom", "always_visible": False},
        ),
        html.P(
            f"At least {MIN_EVAL} forecasts (brief); the rest of the sample is the estimation window.",
            className="hint",
        ),
        html.Label("Forecast horizon h (months)", htmlFor="h"),
        dcc.RadioItems(
            id="h",
            options=[{"label": f" h = {h}", "value": h} for h in HORIZONS],
            value=1,
            inline=True,
            className="radio",
        ),
        html.Label("Chart options"),
        dcc.Checklist(
            id="events",
            options=[{"label": " Show crisis events", "value": "on"}],
            value=["on"],
        ),
        html.Div(id="split-text", className="hint"),
    ],
    className="sidebar",
)

app = Dash(__name__, title="Forecasting Horserace")
app.layout = html.Div(
    [
        html.Header(
            [
                # Text wordmark, not the crest: UCD's logo artwork is password protected and its use is controlled by University Relations.
                html.P(
                    "UCD Michael Smurfit Graduate Business School, FIN41660 Financial Econometrics",
                    className="wordmark",
                ),
                html.H1("The Forecasting Horserace"),
                html.P(
                    "Greek 10-year government bond yield, % p.a., monthly. Source: OECD via FRED (IRLTLT01GRM156N)."
                ),
            ]
        ),
        html.Div(
            [
                controls,
                html.Main(
                    [
                        html.Div(id="error", className="error"),
                        html.Div(id="kpis", className="kpis"),
                        dcc.Tabs(
                            [
                                dcc.Tab(
                                    label="Data",
                                    children=[
                                        dcc.Graph(
                                            id="data-fig", config={"displaylogo": False}
                                        ),
                                        html.P(
                                            "July 2015 is missing in the source (Greek bank holiday and capital controls); "
                                            "filled by linear interpolation for now, marked on the chart.",
                                            className="hint",
                                        ),
                                    ],
                                ),
                                dcc.Tab(
                                    label="Mean race: OLS vs ARIMA vs naive",
                                    children=[
                                        dcc.Graph(
                                            id="race-fig", config={"displaylogo": False}
                                        ),
                                        html.H4("Scoreboard"),
                                        html.Div(id="board"),
                                        html.P(
                                            "Ratio = model loss / naive loss. Below 1 beats the naive random walk. "
                                            "Best RMSE in bold. OLS and ARIMA columns appear once added to horserace.py; "
                                            "Diebold-Mariano p-values and cumulative loss differentials come next.",
                                            className="hint",
                                        ),
                                    ],
                                ),
                                dcc.Tab(
                                    label="Volatility race: GARCH vs naive",
                                    children=[
                                        html.Div(
                                            [
                                                html.H4("Not built yet"),
                                                html.P(
                                                    "GARCH forecasts the conditional variance, so it races separately: "
                                                    "variance forecasts vs a realised-variance proxy, scored with RMSE on the variance and QLIKE. "
                                                    "To decide on Wednesday: the variance proxy for monthly data and the naive variance benchmark."
                                                ),
                                            ],
                                            className="placeholder",
                                        ),
                                    ],
                                ),
                            ]
                        ),
                    ]
                ),
            ],
            className="body",
        ),
    ]
)


@app.callback(
    Output("kpis", "children"),
    Output("data-fig", "figure"),
    Output("race-fig", "figure"),
    Output("board", "children"),
    Output("split-text", "children"),
    Output("error", "children"),
    Input("n-eval", "value"),
    Input("h", "value"),
    Input("events", "value"),
)
def update(n_eval, h, events):
    try:
        fc, board = run_mean_race(Y, int(n_eval), int(h))
    except (ValueError, TypeError) as e:
        # Invalid inputs show a message and fall back to the defaults instead of crashing.
        n_eval, h = DEFAULT_EVAL, 1
        fc, board = run_mean_race(Y, n_eval, h)
        err = f"{e} Showing the default settings instead."
    else:
        err = ""
    split = Y.index[N - n_eval]
    naive = board.loc["Naive"]
    kpis = [
        kpi("Latest yield", f"{Y.iloc[-1]:.2f}%", f"{Y.index[-1]:%b %Y}"),
        kpi("Sample", f"{N} months", f"{Y.index[0]:%b %Y} to {Y.index[-1]:%b %Y}"),
        kpi(
            "Estimation / evaluation",
            f"{N - n_eval} / {n_eval}",
            f"evaluation from {split:%b %Y} ({n_eval / N:.0%})",
        ),
        kpi(
            f"Naive RMSE, h={h}",
            f"{naive['RMSE']:.3f} pp",
            f"MAE {naive['MAE']:.3f} pp",
        ),
    ]
    split_text = f"Estimation: {Y.index[0]:%b %Y} to {Y.index[N - n_eval - 1]:%b %Y}. Evaluation: {split:%b %Y} to {Y.index[-1]:%b %Y}."
    return (
        kpis,
        data_figure(split, bool(events)),
        race_figure(fc, h),
        scoreboard(board),
        split_text,
        err,
    )


if __name__ == "__main__":
    app.run()
