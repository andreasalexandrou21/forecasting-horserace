"""Forecasting Horserace dashboard. Run: python app.py"""

import hashlib
import pickle
from functools import lru_cache
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from dash import Dash, Input, Output, dcc, html

from horserace import (
    DEFAULT_EVAL,
    HORIZONS,
    MIN_EVAL,
    format_arima_spec,
    load_data,
    run_mean_race,
)

Y, FILLED = load_data()
N = len(Y)


CACHE = Path(__file__).parent / ".cache"
# Results are only reused while the data and horserace.py are unchanged.
CACHE_KEY = hashlib.md5(
    pd.util.hash_pandas_object(Y).values.tobytes()
    + (Path(__file__).parent / "horserace.py").read_bytes()
).hexdigest()[:12]


@lru_cache(maxsize=32)
def cached_mean_race(n_eval, h):
    """Refitting ARIMA at every origin takes seconds, so keep results in memory and on
    disk: after the first launch the dashboard opens without refitting."""
    path = CACHE / f"race_{CACHE_KEY}_{n_eval}_{h}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    result = run_mean_race(Y, n_eval, h)
    CACHE.mkdir(exist_ok=True)
    path.write_bytes(pickle.dumps(result))
    return result


# One colour per model everywhere (Okabe-Ito, colourblind-safe). Add OLS/ARIMA/GARCH here.
# "Actual" is drawn in the theme's ink colour so it stays visible in dark mode.
COLORS = {
    "Naive": "#888888",
    "OLS": "#0072B2",
    "ARIMA": "#D55E00",
    "GARCH": "#009E73",
}
# Line style as well as colour, so models stay apart without colour vision.
DASH = {"Actual": "solid", "Naive": "dot", "OLS": "dash", "ARIMA": "dashdot"}

# Chart colours per theme; the matching page colours are in assets/style.css.
THEMES = {
    "light": dict(
        ink="#1f2328",
        muted="#636c76",
        grid="#e3e6ea",
        axis="#9aa1a9",
        panel="#f6f7f9",
        active="#dbe4ee",
        hover="#ffffff",
    ),
    "dark": dict(
        ink="#e6e8eb",
        muted="#9aa4b0",
        grid="#2c3540",
        axis="#5b6672",
        panel="#222a33",
        active="#33414f",
        hover="#1a2027",
    ),
}


def make_template(t):
    # Editorial chart style: horizontal grid only, muted ticks, transparent so the card shows through.
    return go.layout.Template(
        layout=dict(
            font=dict(family="Arial, Helvetica, sans-serif", size=13, color=t["ink"]),
            title=dict(
                font=dict(size=16), x=0, xanchor="left", xref="paper", pad=dict(b=8)
            ),
            colorway=[COLORS[m] for m in ("OLS", "ARIMA", "GARCH")],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=56, r=16, t=48, b=40),
            hovermode="x unified",
            hoverlabel=dict(
                bgcolor=t["hover"],
                bordercolor=t["grid"],
                font=dict(size=12, color=t["ink"]),
                namelength=-1,
            ),
            legend=dict(
                orientation="h",
                x=1,
                xanchor="right",
                y=1.02,
                yanchor="bottom",
                font_size=12,
            ),
            xaxis=dict(
                showgrid=False,
                showline=True,
                linecolor=t["axis"],
                ticks="outside",
                tickcolor=t["axis"],
                ticklen=4,
                tickfont_color=t["muted"],
                zeroline=False,
                automargin=True,
                showspikes=True,
                spikemode="across",
                spikesnap="cursor",
                spikethickness=1,
                spikedash="solid",
                spikecolor=t["axis"],
                unifiedhovertitle_text="<b>%{x|%b %Y}</b>",
            ),
            yaxis=dict(
                gridcolor=t["grid"],
                zeroline=False,
                tickfont_color=t["muted"],
                title=dict(font=dict(color=t["muted"], size=12), standoff=8),
                automargin=True,
            ),
            annotationdefaults=dict(
                font=dict(size=11, color=t["muted"]), showarrow=False
            ),
        )
    )


for _name, _t in THEMES.items():
    pio.templates[f"horserace_{_name}"] = make_template(_t)

EVENTS = {
    "2008-09-01": "GFC",
    "2010-05-01": "Bailout",
    "2012-03-01": "PSI",
    "2015-07-01": "Capital controls",
    "2020-03-01": "COVID",
}


def kpi(label, value, note="", extra=None):
    return html.Div(
        [
            html.Div(label, className="kpi-label"),
            html.Div(value, className="kpi-value"),
            html.Div(note, className="kpi-note"),
            extra,
        ],
        className="kpi",
    )


def sparkline(s, th):
    fig = go.Figure(
        go.Scatter(
            x=s.index, y=s, mode="lines", line=dict(width=1.5, color=THEMES[th]["ink"])
        )
    )
    fig.update_layout(
        template="none",
        height=36,
        margin=dict(l=0, r=0, t=0, b=0),
        xaxis_visible=False,
        yaxis_visible=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return dcc.Graph(figure=fig, config={"staticPlot": True}, className="spark")


def base_layout(fig, title, th):
    # uirevision keeps the user's zoom when the controls re-run the callback
    return fig.update_layout(template=f"horserace_{th}", title=title, uirevision="keep")


def empty_figure(title, message, th):
    fig = go.Figure()
    fig.add_annotation(
        x=0.5, y=0.5, xref="paper", yref="paper", text=message, font_size=13
    )
    return base_layout(fig, title, th).update_layout(
        height=300, xaxis_visible=False, yaxis_visible=False
    )


def data_figure(split, show_events, th):
    t = THEMES[th]
    fig = go.Figure(
        go.Scatter(
            x=Y.index,
            y=Y,
            name="Greek 10Y yield",
            line=dict(color=t["ink"], width=2),
            hovertemplate="%{y:.2f}%",
        )
    )
    fig.add_vrect(
        x0=Y.index[0],
        x1=split,
        # neutral grey: blue would read as the OLS line
        fillcolor=t["muted"],
        opacity=0.07,
        line_width=0,
        annotation_text="Estimation window",
        annotation_position="top left",
    )
    fig.add_vline(x=split, line_dash="dash", line_color=t["axis"])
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
            fig.add_vline(x=d, line_dash="dot", line_color=t["axis"], line_width=1)
            # labels sit above the plot so they never cover the 2012 spike
            fig.add_annotation(
                x=d,
                y=1,
                yref="paper",
                text=label,
                showarrow=False,
                yanchor="bottom",
                font=dict(size=10, color=t["muted"]),
            )
    fig.update_xaxes(
        rangeslider=dict(
            visible=True,
            thickness=0.06,
            bgcolor=t["panel"],
            bordercolor=t["grid"],
            borderwidth=1,
        ),
        rangeselector=dict(
            bgcolor=t["panel"],
            activecolor=t["active"],
            bordercolor=t["grid"],
            borderwidth=1,
            font=dict(size=11, color=t["ink"]),
            buttons=[
                dict(count=5, label="5Y", step="year", stepmode="backward"),
                dict(count=10, label="10Y", step="year", stepmode="backward"),
                dict(step="all", label="All"),
            ],
        ),
    )
    # page header already names the series; the hint under the chart explains the marker
    return base_layout(fig, None, th).update_layout(
        showlegend=False,
        margin_t=40,
        yaxis_title="Yield (% p.a.)",
        yaxis_ticksuffix="%",
    )


def race_figure(fc, h, th):
    fig = go.Figure()
    for col in fc.columns:
        fig.add_trace(
            go.Scatter(
                x=fc.index,
                y=fc[col],
                name=col,
                line=dict(
                    color=THEMES[th]["ink"] if col == "Actual" else COLORS.get(col),
                    dash=DASH.get(col, "dash"),
                    width=2 if col == "Actual" else 1.5,
                ),
                hovertemplate="%{y:.2f}%",
            )
        )
    return base_layout(
        fig, f"{h}-step-ahead forecasts vs actual, evaluation window", th
    ).update_layout(yaxis_title="Yield (% p.a.)", yaxis_ticksuffix="%")


def ratio_figure(board, th):
    title = "Who wins: RMSE relative to naive"
    if len(board) < 2:
        return empty_figure(
            title, "Appears once OLS or ARIMA is added to horserace.py", th
        )
    # Ascending order puts the best model at the top of a horizontal bar chart.
    b = board["RMSE ratio"].sort_values(ascending=False)
    fig = go.Figure(
        go.Bar(
            x=b,
            y=b.index,
            orientation="h",
            marker=dict(
                color=[COLORS.get(m) for m in b.index],
                cornerradius=3,
                pattern_shape=["/" if m == "Naive" else "" for m in b.index],
            ),
            texttemplate="%{x:.3f}",
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=1, line_dash="dash", line_color=THEMES[th]["axis"])
    return base_layout(fig, title, th).update_layout(
        height=300,
        hovermode="closest",
        xaxis_title="RMSE ratio (below 1 beats naive)",
        xaxis_showspikes=False,
    )


def lossdiff_figure(fc, th):
    title = "Cumulative gain over naive (rising = winning)"
    models = [c for c in fc.columns if c not in ("Actual", "Naive")]
    if not models:
        return empty_figure(
            title, "Appears once OLS or ARIMA is added to horserace.py", th
        )
    e_naive = fc["Actual"] - fc["Naive"]
    fig = go.Figure()
    for m in models:
        # Rises while the model beats naive, falls while it loses (the DM-test loss differential, summed).
        d = (e_naive**2 - (fc["Actual"] - fc[m]) ** 2).cumsum()
        fig.add_trace(
            go.Scatter(
                x=d.index,
                y=d,
                name=m,
                line=dict(color=COLORS.get(m), dash=DASH.get(m, "dash"), width=2),
                hovertemplate="%{y:+.3f}",
            )
        )
    fig.add_hline(y=0, line_color=THEMES[th]["axis"])
    return base_layout(fig, title, th).update_layout(
        height=300,
        yaxis_title="pp²",
        # legend inside the plot so it cannot collide with the title
        legend=dict(x=0.01, xanchor="left", y=0.99, yanchor="top", orientation="v"),
    )


def scoreboard(board):
    best = board["RMSE"].idxmin()
    head = html.Tr([html.Th("Model")] + [html.Th(c) for c in board.columns])
    rows = [
        html.Tr(
            [html.Td(m)]
            + [
                # ratio cells coloured next to the number: below 1 beats naive
                html.Td(
                    f"{v:.3f}",
                    className=("win" if v < 1 else "lose" if v > 1 else "")
                    if "ratio" in c
                    else "",
                )
                for c, v in r.items()
            ],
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
            allow_direct_input=False,
            persistence=True,
            persistence_type="session",
        ),
        html.P(
            f"At least {MIN_EVAL} forecasts (brief); the rest of the sample is the estimation window.",
            className="hint",
        ),
        html.Label("Forecast horizon h (months)", htmlFor="h"),
        dcc.RadioItems(
            id="h",
            options=[{"label": f"h = {h}", "value": h} for h in HORIZONS],
            value=1,
            inline=True,
            className="radio",
            persistence=True,
            persistence_type="session",
        ),
        html.Label("Chart options"),
        dcc.Checklist(
            id="events",
            options=[{"label": "Show crisis events", "value": "on"}],
            value=["on"],
            persistence=True,
            persistence_type="session",
        ),
        html.Div(id="split-text", className="hint"),
    ],
    className="sidebar",
)

app = Dash(__name__, title="Forecasting Horserace")

tabs = dcc.Tabs(
    [
        dcc.Tab(
            label="Data",
            children=[
                dcc.Graph(id="data-fig", config={"displaylogo": False}),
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
                dcc.Graph(id="race-fig", config={"displaylogo": False}),
                html.Div(
                    [
                        dcc.Graph(id="ratio-fig", config={"displaylogo": False}),
                        dcc.Graph(id="loss-fig", config={"displaylogo": False}),
                    ],
                    className="duo",
                ),
                html.H4("Scoreboard"),
                html.Div(id="board"),
                html.P(
                    "Ratio = model loss / naive loss. Below 1 beats the naive random walk. "
                    "Best RMSE marked. ARIMA(0,1,1) on the log yield with a March 2020 dummy "
                    "is identified by the Box-Jenkins procedure on the initial training "
                    "window, then re-estimated at every forecast origin. OLS and "
                    "Diebold-Mariano p-values come next.",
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
)

app.layout = html.Div(
    [
        html.Header(
            [
                # Crest from ucd.ie (t4media/crest-ucd.svg). For internal coursework use only.
                html.Img(
                    src=app.get_asset_url("ucd-crest.svg"),
                    alt="University College Dublin",
                    className="crest",
                ),
                html.Img(
                    src=app.get_asset_url("team-mark.png"),
                    alt="The Trojan Horse Race",
                    className="team-mark",
                ),
                html.Div(
                    [
                        html.P(
                            "UCD Michael Smurfit Graduate Business School, FIN41660 Financial Econometrics",
                            className="wordmark",
                        ),
                        html.H1(
                            [
                                "The Forecasting Horserace",
                                html.Span("by The Trojan Horse Race", className="team"),
                            ]
                        ),
                        html.P(
                            "Greek 10-year government bond yield, % p.a., monthly. Source: OECD via FRED (IRLTLT01GRM156N)."
                        ),
                    ]
                ),
                dcc.Checklist(
                    id="dark",
                    options=[{"label": "Dark mode", "value": "on"}],
                    value=[],
                    persistence=True,
                    persistence_type="local",
                    className="theme-toggle",
                ),
            ]
        ),
        html.Div(
            [
                controls,
                html.Main(
                    [
                        html.Div(id="error", className="error"),
                        # One overlay for everything the callback redraws; blur instead of blanking.
                        dcc.Loading(
                            [html.Div(id="kpis", className="kpis"), tabs],
                            type="dot",
                            delay_show=250,
                            show_initially=False,
                            overlay_style={
                                "visibility": "visible",
                                "filter": "blur(2px)",
                            },
                        ),
                    ]
                ),
            ],
            className="body",
        ),
    ]
)

# Page colours switch instantly in the browser; the charts follow via the server callback below.
app.clientside_callback(
    """function(v) {
        document.documentElement.dataset.theme = v && v.length ? "dark" : "light";
        return window.dash_clientside.no_update;
    }""",
    Output("dark", "className"),
    Input("dark", "value"),
)


@app.callback(
    Output("kpis", "children"),
    Output("data-fig", "figure"),
    Output("race-fig", "figure"),
    Output("ratio-fig", "figure"),
    Output("loss-fig", "figure"),
    Output("board", "children"),
    Output("split-text", "children"),
    Output("error", "children"),
    Input("n-eval", "value"),
    Input("h", "value"),
    Input("events", "value"),
    Input("dark", "value"),
)
def update(n_eval, h, events, dark):
    th = "dark" if dark else "light"
    try:
        n_eval, h = int(n_eval), int(h)
        fc, board = cached_mean_race(n_eval, h)
    except (ValueError, TypeError) as e:
        # Invalid inputs show a message and fall back to the defaults instead of crashing.
        n_eval, h = DEFAULT_EVAL, 1
        fc, board = cached_mean_race(n_eval, h)
        err = f"{e} Showing the default settings instead."
    else:
        err = ""
    split = Y.index[N - n_eval]
    naive = board.loc["Naive"]
    arima = board.loc["ARIMA"]
    arima_spec = board.attrs["arima_spec"]
    arima_label = format_arima_spec(arima_spec)
    kpis = [
        kpi(
            "Latest yield",
            f"{Y.iloc[-1]:.2f}%",
            f"{Y.iloc[-1] - Y.iloc[-2]:+.2f} pp vs {Y.index[-2]:%b}, {Y.index[-1]:%b %Y}",
            sparkline(Y.iloc[-36:], th),
        ),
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
        kpi(
            f"Box-Jenkins ARIMA RMSE, h={h}",
            f"{arima['RMSE']:.3f} pp",
            f"{arima_label}; ratio {arima['RMSE ratio']:.3f}",
        ),
    ]
    split_text = (
        f"Pre-evaluation sample: {Y.index[0]:%b %Y} to {Y.index[N - n_eval - 1]:%b %Y}. "
        f"Evaluation: {split:%b %Y} to {Y.index[-1]:%b %Y}. "
        f"Initial h={h} forecast origin: {Y.index[N - n_eval - h]:%b %Y}. "
        f"{arima_label} fixed by Box-Jenkins identification; coefficients re-estimated "
        f"on an expanding window at every origin."
    )
    return (
        kpis,
        data_figure(split, bool(events), th),
        race_figure(fc, h, th),
        ratio_figure(board, th),
        lossdiff_figure(fc, th),
        scoreboard(board),
        split_text,
        err,
    )


if __name__ == "__main__":
    app.run()
