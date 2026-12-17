"""Forecasting Horserace dashboard. Run: python app.py"""

import hashlib
import os
import sqlite3
from contextlib import closing
import random
import pickle
from functools import lru_cache
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from dash import (
    ClientsideFunction,
    Dash,
    Input,
    Output,
    State,
    ctx,
    dcc,
    html,
    no_update,
)
from dash.exceptions import PreventUpdate

import game

from horserace import (
    DEFAULT_EVAL,
    HORIZONS,
    MAX_EVAL,
    MIN_EVAL,
    FRED_PATH,
    GARCH_LABEL,
    VOL_BENCH,
    format_arima_spec,
    format_ols_spec,
    load_data,
    qlike,
    run_mean_race,
    run_vol_race,
)

Y, FILLED = load_data()
N = len(Y)


CACHE = Path(__file__).parent / ".cache"
# Results are only reused while the data and the model code are unchanged.
CACHE_KEY = hashlib.md5(
    pd.util.hash_pandas_object(Y).values.tobytes()
    + (Path(__file__).parent / "horserace.py").read_bytes()
    + (Path(__file__).parent / "src" / "ols" / "ols_horserace.py").read_bytes()
    + FRED_PATH.read_bytes()
).hexdigest()[:12]


RACES = {"race": run_mean_race, "vol": run_vol_race}


@lru_cache(maxsize=64)
def cached_race(kind, n_eval, h):
    """Refitting ARIMA (and GARCH) at every origin takes seconds, so keep results in memory
    and on disk: after the first launch the dashboard opens without refitting."""
    path = CACHE / f"{kind}_{CACHE_KEY}_{n_eval}_{h}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    result = RACES[kind](Y, n_eval, h)
    CACHE.mkdir(exist_ok=True)
    path.write_bytes(pickle.dumps(result))
    return result


# One colour per model everywhere (Okabe-Ito, colourblind-safe). Add OLS/ARIMA/GARCH here.
# All lines are solid: colour plus a direct end-of-line label tells models apart.
COLORS = {
    "Naive": "#888888",
    "OLS": "#0072B2",
    "ARIMA": "#D55E00",
    "OLS-GARCH": "#CC79A7",
    "GARCH": "#009E73",
    VOL_BENCH: "#888888",
}

# Chart colours; the matching page colours are in assets/style.css.
T = dict(
    ink="#1f2328",
    muted="#636c76",
    grid="#e3e6ea",
    axis="#9aa1a9",
    hover="#ffffff",
    win="#00703c",
    lose="#a3361a",
)
FONT = '"Segoe UI", system-ui, -apple-system, sans-serif'


def color(name):
    return T["ink"] if name in ("Actual", "Proxy") else COLORS.get(name, T["muted"])


def make_template(t):
    # Editorial chart style: horizontal grid only, muted ticks, transparent so the card shows through.
    return go.layout.Template(
        layout=dict(
            font=dict(family=FONT, size=13, color=t["ink"]),
            title=dict(
                font=dict(size=15, color=t["ink"]),
                x=0,
                xanchor="left",
                xref="paper",
                pad=dict(b=8),
                subtitle=dict(font=dict(size=12, color=t["muted"])),
            ),
            colorway=[COLORS[m] for m in ("OLS", "ARIMA", "GARCH")],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=56, r=16, t=64, b=40),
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
                title=dict(font=dict(color=t["muted"], size=12), standoff=8),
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


pio.templates["horserace"] = make_template(T)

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


def sparkline(s):
    fig = go.Figure(
        go.Scatter(x=s.index, y=s, mode="lines", line=dict(width=1.5, color=T["ink"]))
    )
    fig.update_layout(
        template="none",
        margin=dict(l=0, r=0, t=0, b=0),
        xaxis_visible=False,
        yaxis_visible=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return dcc.Graph(
        figure=fig, config={"staticPlot": True}, responsive=True, className="spark"
    )


def base_layout(fig, title, subtitle=None):
    # uirevision keeps the user's zoom when the controls re-run the callback
    return fig.update_layout(
        template="horserace",
        title=dict(text=title, subtitle_text=subtitle) if title else None,
        uirevision="keep",
    )


def empty_figure(title, message):
    fig = go.Figure()
    fig.add_annotation(
        x=0.5, y=0.5, xref="paper", yref="paper", text=message, font_size=13
    )
    return base_layout(fig, title).update_layout(
        xaxis_visible=False, yaxis_visible=False
    )


def end_labels(fig, ends, span, row=None, gap=0.06):
    """Label each line at its last point instead of a legend. `ends` maps name ->
    (x, y); labels closer than `gap` of the axis span are pushed apart so they never stack."""
    step = span * gap
    placed = []
    for name, (x, y) in sorted(ends.items(), key=lambda kv: kv[1][1]):
        y_lab = max(y, placed[-1] + step) if placed else y
        placed.append(y_lab)
        fig.add_annotation(
            x=x,
            y=y_lab,
            text=f"<b>{name}</b>",
            xanchor="left",
            xshift=6,
            font=dict(size=12, color=color(name)),
            showarrow=False,
            **({"row": row, "col": 1} if row else {}),
        )


def data_figure(split, show_events):
    fig = go.Figure(
        go.Scatter(
            x=Y.index,
            y=Y,
            name="Greek 10Y yield",
            line=dict(color=T["ink"], width=2),
            hovertemplate="%{y:.2f}%",
        )
    )
    # Shade what is scored (the evaluation window), not what is fitted.
    fig.add_vrect(
        x0=split, x1=Y.index[-1], fillcolor=COLORS["OLS"], opacity=0.06, line_width=0
    )
    fig.add_vline(x=split, line_color=T["axis"], line_width=1)
    fig.add_annotation(
        x=split,
        y=0.97,
        yref="paper",
        text="Evaluation window",
        xanchor="left",
        xshift=6,
        yanchor="top",
        font=dict(size=11, color=T["muted"]),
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
        for i, (d, label) in enumerate(EVENTS.items()):
            # add_vline(annotation_text=...) breaks on date axes, so line and label are separate calls
            fig.add_vline(x=d, line_dash="dot", line_color=T["grid"], line_width=1)
            # above the plot, alternating two heights so neighbours never collide
            fig.add_annotation(
                x=d,
                y=1.01 + 0.06 * (i % 2),
                yref="paper",
                text=label,
                yanchor="bottom",
                font=dict(size=11, color=T["muted"]),
            )
    # page header already names the series; the hint under the chart explains the marker
    return base_layout(fig, None).update_layout(
        showlegend=False,
        margin_t=56,
        yaxis_title="Yield (% p.a.)",
        yaxis_ticksuffix="%",
    )


def race_figure(fc, h):
    """Top: actual vs forecasts. Bottom: each model's error, so misses are visible
    month by month instead of hidden in overlapping lagged lines."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.66, 0.34],
        vertical_spacing=0.08,
    )
    models = [c for c in fc.columns if c != "Actual"]
    for col in ["Actual", *models]:
        fig.add_trace(
            go.Scatter(
                x=fc.index,
                y=fc[col],
                name=col,
                line=dict(color=color(col), width=2.6 if col == "Actual" else 1.4),
                hovertemplate="%{y:.2f}%",
            ),
            row=1,
            col=1,
        )
    for m in models:
        err = fc["Actual"] - fc[m]
        fig.add_trace(
            go.Scatter(
                x=fc.index,
                y=err,
                name=f"{m} error",
                line=dict(color=color(m), width=1.4),
                hovertemplate="%{y:+.2f} pp",
                showlegend=False,
            ),
            row=2,
            col=1,
        )
    fig.add_hline(y=0, line_color=T["axis"], line_width=1, row=2, col=1)
    end_labels(
        fig,
        {c: (fc.index[-1], fc[c].iloc[-1]) for c in fc.columns},
        fc.max().max() - fc.min().min(),
        row=1,
    )
    fig.update_xaxes(showticklabels=False, row=1, col=1)
    fig.update_xaxes(
        showspikes=True,
        spikemode="across",
        spikethickness=1,
        spikecolor=T["axis"],
        unifiedhovertitle_text="<b>%{x|%b %Y}</b>",
    )
    fig.update_yaxes(title_text="Yield (% p.a.)", ticksuffix="%", row=1, col=1)
    fig.update_yaxes(title_text="Error (pp)", row=2, col=1)
    return base_layout(
        fig,
        f"{h}-step-ahead forecasts vs actual",
        "Evaluation window. Bottom panel: actual minus forecast, above 0 = forecast too low.",
    ).update_layout(showlegend=False, margin_r=72)


def ratio_figure(board):
    title = "Who wins: RMSE relative to naive"
    if len(board) < 2:
        return empty_figure(title, "Appears once OLS or ARIMA is added to horserace.py")
    # Ascending order puts the best model at the top.
    b = board["RMSE ratio"].sort_values(ascending=False)
    fig = go.Figure()
    for m, v in b.items():
        # lollipop: stick from the reference line at 1 to the model's ratio
        fig.add_trace(
            go.Scatter(
                x=[1, v],
                y=[m, m],
                mode="lines",
                line=dict(color=color(m), width=2),
                hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=b,
            y=b.index,
            mode="markers+text",
            marker=dict(size=13, color=[color(m) for m in b.index]),
            text=[f"{v:.3f}" for v in b],
            textposition=["middle right" if v >= 1 else "middle left" for v in b],
            textfont=dict(size=12, color=T["ink"]),
            cliponaxis=False,
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=1, line_color=T["axis"], line_width=1)
    pad = max(0.05, (b - 1).abs().max() * 1.6)
    return base_layout(
        fig, title, "Left of 1 beats the naive random walk"
    ).update_layout(
        showlegend=False,
        hovermode="closest",
        xaxis_range=[1 - pad, 1 + pad],
        xaxis_title="RMSE ratio",
        xaxis_showspikes=False,
        yaxis_showgrid=False,
    )


def lossdiff_figure(fc):
    title = "Cumulative gain over naive"
    models = [c for c in fc.columns if c not in ("Actual", "Naive")]
    if not models:
        return empty_figure(title, "Appears once OLS or ARIMA is added to horserace.py")
    e_naive = fc["Actual"] - fc["Naive"]
    fig = go.Figure()
    ends, lo, hi = {}, 0.0, 0.0
    for m in models:
        # Rises while the model beats naive, falls while it loses (the DM-test loss differential, summed).
        d = (e_naive**2 - (fc["Actual"] - fc[m]) ** 2).cumsum()
        lo, hi = min(lo, d.min()), max(hi, d.max())
        ends[m] = (d.index[-1], d.iloc[-1])
        fig.add_trace(
            go.Scatter(
                x=d.index,
                y=d,
                name=m,
                line=dict(color=color(m), width=2),
                hovertemplate="%{y:+.3f}",
            )
        )
    pad = (hi - lo or 1) * 0.15
    lo, hi = lo - pad, hi + pad
    fig.add_hrect(y0=0, y1=hi, fillcolor=T["win"], opacity=0.05, line_width=0)
    fig.add_hrect(y0=lo, y1=0, fillcolor=T["lose"], opacity=0.05, line_width=0)
    fig.add_hline(y=0, line_color=T["axis"], line_width=1)
    end_labels(fig, ends, hi - lo)
    return base_layout(
        fig, title, "Rising = beating naive (squared-error loss, summed)"
    ).update_layout(
        showlegend=False,
        yaxis_title="pp²",
        yaxis_range=[lo, hi],
        margin_r=64,
    )


def vol_figure(fc, h):
    """Variance forecasts vs the realised proxy. Log axis: the proxy spans four orders of
    magnitude, so on a linear axis the forecasts would be a flat line at the bottom."""
    fig = go.Figure(
        go.Scatter(
            x=fc.index,
            y=fc["Proxy"],
            name="Proxy",
            mode="markers",
            marker=dict(color=T["ink"], size=5, opacity=0.6),
            hovertemplate="%{y:.1f}",
        )
    )
    for m in (VOL_BENCH, "GARCH"):
        fig.add_trace(
            go.Scatter(
                x=fc.index,
                y=fc[m],
                name=GARCH_LABEL if m == "GARCH" else m,
                line=dict(color=color(m), width=2),
                hovertemplate="%{y:.1f}",
            )
        )
    what = "next month" if h == 1 else f"next {h} months, cumulative"
    return base_layout(
        fig,
        f"Variance forecasts vs realised, {what}",
        "Dots: squared one-step ARIMA errors (summed over the horizon). "
        "Units: (% change in the yield)², log scale.",
    ).update_layout(
        yaxis_type="log",
        yaxis_title="Variance",
        legend_title_text="",
        # under the plot: above it, the legend collides with the title on phones
        legend=dict(x=0, xanchor="left", y=-0.1, yanchor="top"),
    )


def vol_loss_figure(fc):
    d = (qlike(fc[VOL_BENCH], fc["Proxy"]) - qlike(fc["GARCH"], fc["Proxy"])).cumsum()
    lo, hi = min(0.0, d.min()), max(0.0, d.max())
    pad = (hi - lo or 1) * 0.15
    lo, hi = lo - pad, hi + pad
    fig = go.Figure(
        go.Scatter(
            x=d.index,
            y=d,
            name="GARCH",
            line=dict(color=color("GARCH"), width=2),
            hovertemplate="%{y:+.2f}",
        )
    )
    fig.add_hrect(y0=0, y1=hi, fillcolor=T["win"], opacity=0.05, line_width=0)
    fig.add_hrect(y0=lo, y1=0, fillcolor=T["lose"], opacity=0.05, line_width=0)
    fig.add_hline(y=0, line_color=T["axis"], line_width=1)
    end_labels(fig, {"GARCH": (d.index[-1], d.iloc[-1])}, hi - lo)
    return base_layout(
        fig,
        f"Cumulative QLIKE gain over {VOL_BENCH.lower()}",
        "Rising = GARCH beating the rolling variance (the DM loss differential, summed)",
    ).update_layout(
        showlegend=False, yaxis_title="QLIKE", yaxis_range=[lo, hi], margin_r=64
    )


def scoreboard(board, best_col="RMSE"):
    best = board[best_col].idxmin() if best_col else None
    head = html.Tr(
        [html.Th(board.index.name or "Model")] + [html.Th(c) for c in board.columns]
    )
    rows = [
        html.Tr(
            [html.Td(m)]
            + [
                # ratio cells coloured next to the number: below 1 beats naive
                html.Td(
                    "" if pd.isna(v) else f"{v:.3f}",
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


# A <details> so phones can fold the controls away; style.css keeps it open on wide screens.
controls = html.Details(
    [
        html.Summary(html.H3("Controls")),
        html.Label("Evaluation window (months)", htmlFor="n-eval"),
        dcc.Slider(
            id="n-eval",
            min=MIN_EVAL,
            max=MAX_EVAL,
            step=6,
            value=DEFAULT_EVAL,
            marks={v: str(v) for v in range(MIN_EVAL, MAX_EVAL + 1, 6)},
            tooltip={"placement": "bottom", "always_visible": False},
            allow_direct_input=False,
            persistence=True,
            persistence_type="session",
        ),
        html.P(
            f"At least {MIN_EVAL} forecasts (brief) and at most {MAX_EVAL}, because the models were "
            "chosen on the data before that. The rest of the sample is the estimation window.",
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

# ---- Play tab: Beat the Model -------------------------------------------------------
GAME_PATHS = game.precompute(Y)  # model paths at every playable cutoff, fitted once
POOL = sorted(GAME_PATHS)
YOU = "#CC79A7"  # Okabe-Ito pink, unused by any model
WINDOW = 36  # months of history on the drawing chart, so the 12-month zone stays wide


def game_total(g):
    return sum(r["total"] for r in g["results"])


def game_figure(g, drawn):
    r = g["round"]
    c = g["cutoffs"][r]
    last = float(Y.iloc[c])
    hist = Y.iloc[max(0, c - WINDOW + 1) : c + 1]
    if g["phase"] == "draw":
        # Dates hidden: the x-axis counts months from the cutoff ("today").
        x_hist = list(range(1 - len(hist), 1))
        fig = go.Figure(
            go.Scatter(
                x=x_hist,
                y=hist.tolist(),
                name="History",
                line=dict(color=T["ink"], width=2),
            )
        )
        for m in ("ARIMA", "OLS"):
            if m.lower() in g["hints"]:
                fig.add_trace(
                    go.Scatter(
                        x=list(range(game.STEPS + 1)),
                        y=[last, *GAME_PATHS[c][m].tolist()],
                        name=f"{m} (hint)",
                        line=dict(color=COLORS[m], width=1.5),
                        opacity=0.6,
                    )
                )
        shown = (drawn or {}).get("shown") or []
        fig.add_trace(
            go.Scatter(
                x=list(range(len(shown) + 1)),
                y=[last, *shown],
                name="You",
                mode="lines+markers",
                line=dict(color=YOU, width=3),
                marker_size=6,
            )
        )
        fig.add_vrect(x0=0.5, x1=12.5, fillcolor=YOU, opacity=0.06, line_width=0)
        fig.add_annotation(
            x=12.5,
            xanchor="right",  # grows leftward, so it is not clipped on phones
            y=1,
            yref="paper",
            yanchor="bottom",
            text="Drag here to draw the next 12 months",
        )
        pad = max(1.5, 0.8 * (hist.max() - hist.min()))
        return base_layout(fig, None).update_layout(
            meta=f"draw-{r}-{c}",  # draw.js resets the drawing when this changes
            dragmode=False,
            hovermode=False,
            showlegend=False,
            margin_t=40,
            xaxis=dict(
                range=[x_hist[0] - 0.5, 12.5],
                title_text="Months from today",
                showspikes=False,
                fixedrange=True,
            ),
            yaxis=dict(
                range=[max(0, hist.min() - pad), hist.max() + pad],
                fixedrange=True,
                ticksuffix="%",
                title_text="Yield (% p.a.)",
            ),
        )
    # Reveal: real dates, then draw.js animates the actual path month by month.
    dates = Y.index[c : c + game.STEPS + 1]
    fig = go.Figure(
        go.Scatter(
            x=hist.index,
            y=hist.tolist(),
            name="History",
            line=dict(color=T["ink"], width=2),
            hovertemplate="%{y:.2f}%",
        )
    )
    for m, p in GAME_PATHS[c].items():
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=[last, *p],
                name=m,
                line=dict(color=color(m), width=1.6),
                visible="legendonly",
                meta="model",
                hovertemplate="%{y:.2f}%",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=[last, *g["user"]],
            name="You",
            line=dict(color=YOU, width=3),
            hovertemplate="%{y:.2f}%",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates[:1],
            y=[last],
            name="Actual",
            line=dict(color=T["ink"], width=3.5),
            hovertemplate="%{y:.2f}%",
        )
    )
    vals = [*hist, *Y.iloc[c : c + game.STEPS + 1], *g["user"]]
    vals += [v for p in GAME_PATHS[c].values() for v in p]
    pad = 0.08 * (max(vals) - min(vals))
    events = [
        label
        for d, label in EVENTS.items()
        if hist.index[0] <= pd.Timestamp(d) <= dates[-1]
    ]
    return base_layout(
        fig,
        f"{dates[1]:%b %Y} to {dates[-1]:%b %Y}",
        "Around this time: " + ", ".join(events) if events else None,
    ).update_layout(
        # Explicit date range: without one, Plotly carries the drawing chart's numeric
        # range over, rejects it on a date axis and shows Jan 2000 (an empty chart).
        xaxis=dict(
            type="date",
            range=[
                hist.index[0] - pd.DateOffset(days=15),
                dates[-1] + pd.DateOffset(days=15),
            ],
        ),
        yaxis=dict(range=[min(vals) - pad, max(vals) + pad], ticksuffix="%"),
    )


def score_card(res, total):
    rows = [("You", res["user_mae"], None)] + [
        (m, e, res["beaten"][m]) for m, e in res["model_mae"].items()
    ]
    table = html.Table(
        [
            html.Thead(
                html.Tr([html.Th("Forecast"), html.Th("MAE (pp)"), html.Th("")])
            ),
            html.Tbody(
                [
                    html.Tr(
                        [
                            html.Td(n),
                            html.Td(f"{e:.3f}"),
                            html.Td(
                                "" if b is None else "beaten" if b else "not beaten",
                                className="win" if b else "lose" if b is False else "",
                            ),
                        ]
                    )
                    for n, e, b in rows
                ]
            ),
        ],
        className="board",
    )
    lines = [("Models beaten", f"+{res['wins']}"), ("Skill bonus", f"+{res['skill']}")]
    if res["multiplier"] > 1:
        lines.append(("Streak", f"x{res['multiplier']}"))
    if res["hint_cost"]:
        lines.append(("Hints", f"-{res['hint_cost']}"))
    lines += [("Round", res["total"]), ("Game", total)]
    return [
        table,
        html.Ul(
            [html.Li([html.Span(k), html.Span(v)]) for k, v in lines],
            className="breakdown",
        ),
    ]


# Shared high scores: one SQLite file for every visitor (a Railway volume when deployed).
DB = Path(os.environ.get("LEADERBOARD_DB", Path(__file__).parent / "leaderboard.db"))


def db():
    return closing(sqlite3.connect(DB))


with db() as con, con:
    if os.environ.get("LEADERBOARD_RESET") == "1":
        con.execute("DROP TABLE IF EXISTS scores")
    con.execute("CREATE TABLE IF NOT EXISTS scores (name TEXT, score INTEGER)")


def top_scores():
    with db() as con:
        rows = con.execute("SELECT name, score FROM scores ORDER BY score DESC LIMIT 10")
        return [{"name": n, "score": sc} for n, sc in rows]


def add_score(name, score):
    with db() as con, con:
        con.execute("INSERT INTO scores VALUES (?, ?)", (name, score))


def leaderboard_table(board):
    if not board:
        return html.P("No scores yet. Be the first.", className="hint")
    return html.Table(
        [
            html.Thead(html.Tr([html.Th("#"), html.Th("Name"), html.Th("Score")])),
            html.Tbody(
                [
                    html.Tr([html.Td(i), html.Td(e["name"]), html.Td(e["score"])])
                    for i, e in enumerate(board, 1)
                ]
            ),
        ],
        className="board",
    )


play_tab = dcc.Tab(
    label="Play: beat the model",
    children=[
        html.Div(
            id="start-view",
            className="play",
            children=[
                html.H4("Beat the Model"),
                html.P(
                    f"{game.ROUNDS} rounds. Each round shows the yield up to a hidden date. "
                    "Drag across the shaded area to draw the next 12 months; let go early "
                    "and the line stays flat to the end. Beat "
                    + ", ".join(f"{m} for +{p}" for m, p in game.HORSE_POINTS.items())
                    + " (harder models pay more), plus up to +200 for accuracy. "
                    "Beat every model 3 rounds in a row for x1.5.",
                    className="hint",
                ),
                html.Div(
                    [
                        dcc.Input(
                            id="player",
                            placeholder="Your name",
                            maxLength=20,
                            debounce=True,
                        ),
                        html.Button("Start", id="start-btn", className="btn"),
                    ],
                    className="controls-row",
                ),
                html.H4("High scores"),
                html.Div(id="board-start"),
            ],
        ),
        html.Div(
            id="round-view",
            className="play",
            hidden=True,
            children=[
                html.Div(id="round-head", className="round-head"),
                dcc.Graph(
                    id="game-fig", config={"displayModeBar": False}, responsive=True
                ),
                html.Div(
                    id="draw-controls",
                    className="controls-row",
                    children=[
                        html.Button(
                            f"Peek ARIMA path (-{game.HINTS['arima']})",
                            id="hint-arima",
                            className="btn ghost",
                        ),
                        html.Button(
                            f"Peek OLS path (-{game.HINTS['ols']})",
                            id="hint-ols",
                            className="btn ghost",
                        ),
                        html.Button(
                            f"Reveal the year (-{game.HINTS['year']})",
                            id="hint-year",
                            className="btn ghost",
                        ),
                        html.Label("Month-12 value (%)", htmlFor="fallback-y"),
                        dcc.Input(id="fallback-y", type="number", step=0.1),
                        html.Button(
                            "Draw line", id="fallback-btn", className="btn ghost"
                        ),
                        html.Button(
                            "Submit", id="submit-btn", className="btn", disabled=True
                        ),
                    ],
                ),
                html.Details(
                    [html.Summary("Data table (free)"), html.Div(id="data-table")]
                ),
                html.Div(
                    id="reveal-panel",
                    hidden=True,
                    style={"display": "none"},
                    children=[
                        html.Div(id="score-card", className="score-card"),
                        html.Button(id="next-btn", className="btn"),
                    ],
                ),
            ],
        ),
        html.Div(
            id="end-view",
            className="play",
            hidden=True,
            children=[
                html.Div(id="end-summary"),
                html.H4("High scores"),
                html.Div(id="board-end"),
                html.Button("Play again", id="again-btn", className="btn"),
            ],
        ),
    ],
)
game_stores = [
    # Game survives a reload within the tab session; the scores live in the database and this
    # store only signals that the board changed.
    dcc.Store(id="game", storage_type="session"),
    dcc.Store(id="leaderboard"),
    dcc.Store(id="user-path"),
    dcc.Store(id="reveal-data"),
    dcc.Interval(id="reveal-tick", interval=120, max_intervals=12, disabled=True),
]

app = Dash(__name__, title="Forecasting Horserace")
server = app.server  # gunicorn entry point: gunicorn app:server

tabs = dcc.Tabs(
    mobile_breakpoint=0,  # keep one row of tabs on phones; style.css lets it scroll sideways
    children=[
        dcc.Tab(
            label="Data",
            children=[
                dcc.Graph(
                    id="data-fig", config={"displaylogo": False}, responsive=True
                ),
                html.P(
                    "July 2015 is missing in the source (Greek bank holiday and capital controls); "
                    "filled by linear interpolation for now, marked on the chart.",
                    className="hint",
                ),
            ],
        ),
        dcc.Tab(
            label="Mean race",
            children=[
                dcc.Graph(
                    id="race-fig", config={"displaylogo": False}, responsive=True
                ),
                html.Div(
                    [
                        dcc.Graph(
                            id="ratio-fig",
                            config={"displaylogo": False},
                            responsive=True,
                        ),
                        dcc.Graph(
                            id="loss-fig",
                            config={"displaylogo": False},
                            responsive=True,
                        ),
                    ],
                    className="duo",
                ),
                html.H4("Scoreboard"),
                html.Div(id="board"),
                html.H4("Forecast tests"),
                html.Div(id="tests-board"),
                html.P(
                    "Ratio = model loss / naive loss. Below 1 beats the naive random walk. "
                    "Best RMSE marked. ARIMA(0,1,1) on the log yield with a March 2020 dummy "
                    "is identified by the Box-Jenkins procedure on the initial training "
                    "window, then re-estimated at every forecast origin. OLS is Sooraj and "
                    "Dylan's M3: the change in the yield on lagged changes in inflation, the "
                    "Bund yield and the interbank rate (lags chosen by BIC on 2001-2015), "
                    "direct h-step, re-estimated on an expanding window. OLS-GARCH is the same "
                    "regression estimated jointly with a GARCH(1,1) with Student-t errors. "
                    "DM: Diebold-Mariano on squared and absolute errors (two-sided, Newey-West "
                    "variance, small-sample correction); a negative statistic means the first "
                    "model has the lower loss. CW: Clark-West on squared errors (one-sided), for "
                    "a benchmark that is a special case of the model, as the random walk is "
                    "here (Lecture 12); a small p means the model beats naive.",
                    className="hint",
                ),
            ],
        ),
        dcc.Tab(
            label="Volatility race",
            children=[
                dcc.Graph(id="vol-fig", config={"displaylogo": False}, responsive=True),
                dcc.Graph(
                    id="vol-loss-fig", config={"displaylogo": False}, responsive=True
                ),
                html.H4("Scoreboard"),
                html.Div(id="vol-board"),
                html.P(
                    f"GARCH forecasts the conditional variance, so it races separately from the "
                    f"mean models. {GARCH_LABEL}: at every origin the ARIMA(0,1,1) on the log "
                    "yield is refitted, then a zero-mean GARCH(1,1) with Student-t errors is "
                    "fitted to its residuals (two steps, because the arch package has no MA "
                    "term). Benchmark: the mean of the last 60 squared residuals. At h=3 both "
                    "forecast the cumulative variance of the next three months. Proxy: the "
                    "squared one-step ARIMA forecast errors, summed over the horizon. Ratio = "
                    "model loss / benchmark loss, below 1 beats the benchmark; best QLIKE "
                    "marked. DM p: Diebold-Mariano vs the benchmark with a Newey-West variance "
                    "and the Harvey-Leybourne-Newbold correction.",
                    className="hint",
                ),
            ],
        ),
        play_tab,
    ]
)

app.layout = html.Div(
    [
        *game_stores,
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


@app.callback(
    Output("kpis", "children"),
    Output("data-fig", "figure"),
    Output("race-fig", "figure"),
    Output("ratio-fig", "figure"),
    Output("loss-fig", "figure"),
    Output("board", "children"),
    Output("tests-board", "children"),
    Output("vol-fig", "figure"),
    Output("vol-loss-fig", "figure"),
    Output("vol-board", "children"),
    Output("split-text", "children"),
    Output("error", "children"),
    Input("n-eval", "value"),
    Input("h", "value"),
    Input("events", "value"),
)
def update(n_eval, h, events):
    try:
        n_eval, h = int(n_eval), int(h)
        fc, board = cached_race("race", n_eval, h)
    except (ValueError, TypeError) as e:
        # Invalid inputs show a message and fall back to the defaults instead of crashing.
        n_eval, h = DEFAULT_EVAL, 1
        fc, board = cached_race("race", n_eval, h)
        err = f"{e} Showing the default settings instead."
    else:
        err = ""
    vol_fc, vol_board = cached_race("vol", n_eval, h)
    split = Y.index[N - n_eval]
    naive = board.loc["Naive"]
    arima = board.loc["ARIMA"]
    arima_spec = board.attrs["arima_spec"]
    arima_label = format_arima_spec(arima_spec)
    ols = board.loc["OLS"]
    ols_label = format_ols_spec(board.attrs["ols_spec"])
    kpis = [
        kpi(
            "Latest yield",
            f"{Y.iloc[-1]:.2f}%",
            f"{Y.iloc[-1] - Y.iloc[-2]:+.2f} pp vs {Y.index[-2]:%b}, {Y.index[-1]:%b %Y}",
            sparkline(Y.iloc[-36:]),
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
        kpi(
            f"M3 OLS RMSE, h={h}",
            f"{ols['RMSE']:.3f} pp",
            f"{ols_label}; ratio {ols['RMSE ratio']:.3f}",
        ),
    ]
    split_text = (
        f"Pre-evaluation sample: {Y.index[0]:%b %Y} to {Y.index[N - n_eval - 1]:%b %Y}. "
        f"Evaluation: {split:%b %Y} to {Y.index[-1]:%b %Y}. "
        f"Initial h={h} forecast origin: {Y.index[N - n_eval - h]:%b %Y}. "
        f"{arima_label} fixed by Box-Jenkins identification, OLS lags fixed by BIC; all "
        f"re-estimate their coefficients on an expanding window at every origin."
    )
    return (
        kpis,
        data_figure(split, bool(events)),
        race_figure(fc, h),
        ratio_figure(board),
        lossdiff_figure(fc),
        scoreboard(board),
        scoreboard(board.attrs["tests"], None),
        vol_figure(vol_fc, h),
        vol_loss_figure(vol_fc),
        scoreboard(vol_board, "QLIKE"),
        split_text,
        err,
    )


@app.callback(
    Output("game", "data"),
    Output("leaderboard", "data"),
    Output("user-path", "data"),
    Input("start-btn", "n_clicks"),
    Input("again-btn", "n_clicks"),
    Input("hint-arima", "n_clicks"),
    Input("hint-ols", "n_clicks"),
    Input("hint-year", "n_clicks"),
    Input("submit-btn", "n_clicks"),
    Input("next-btn", "n_clicks"),
    State("player", "value"),
    State("user-path", "data"),
    State("game", "data"),
    prevent_initial_call=True,
)
def play(_start, _again, _h1, _h2, _h3, _submit, _next, name, drawn, g):
    trig = ctx.triggered_id
    if trig in ("start-btn", "again-btn"):
        g = dict(
            name=(name or "").strip()[:20] or "Anonymous",
            cutoffs=random.sample(POOL, game.ROUNDS),
            round=0,
            phase="draw",
            hints=[],
            streak=0,
            results=[],
        )
        return g, no_update, None
    if not g:
        raise PreventUpdate
    if trig.startswith("hint-") and g["phase"] == "draw":
        hint = trig.removeprefix("hint-")
        if hint not in g["hints"]:
            g["hints"].append(hint)
        return g, no_update, no_update
    if trig == "submit-btn" and g["phase"] == "draw" and (drawn or {}).get("path"):
        c = g["cutoffs"][g["round"]]
        actual = Y.iloc[c + 1 : c + 1 + game.STEPS].to_numpy()
        res = game.score_round(
            drawn["path"], actual, GAME_PATHS[c], g["hints"], g["streak"]
        )
        g.update(phase="reveal", user=drawn["path"], streak=res["streak"])
        g["results"].append(res)
        return g, no_update, no_update
    if trig == "next-btn" and g["phase"] == "reveal":
        g.update(round=g["round"] + 1, hints=[])
        if g["round"] < game.ROUNDS:
            g["phase"] = "draw"
            return g, no_update, None
        g["phase"] = "end"
        add_score(g["name"], game_total(g))
        return g, top_scores(), None
    raise PreventUpdate


@app.callback(
    Output("start-view", "hidden"),
    Output("round-view", "hidden"),
    Output("end-view", "hidden"),
    Output("round-head", "children"),
    Output("game-fig", "figure"),
    Output("draw-controls", "hidden"),
    Output("hint-arima", "disabled"),
    Output("hint-ols", "disabled"),
    Output("hint-year", "disabled"),
    Output("data-table", "children"),
    Output("reveal-panel", "hidden"),
    Output("score-card", "children"),
    Output("next-btn", "children"),
    Output("reveal-data", "data"),
    Output("reveal-tick", "n_intervals"),
    Output("reveal-tick", "disabled"),
    Output("end-summary", "children"),
    Output("board-start", "children"),
    Output("board-end", "children"),
    Input("game", "data"),
    Input("leaderboard", "data"),
    State("user-path", "data"),
)
def render_game(g, _changed, drawn):
    board = top_scores()
    boards = [leaderboard_table(board), leaderboard_table(board)]
    phase = (g or {}).get("phase", "start")
    out = [phase != "start", phase not in ("draw", "reveal"), phase != "end"]
    out += [no_update] * 14
    if phase == "end":
        out[16] = html.H3(f"{g['name']}, final score {game_total(g)}")
    if phase not in ("draw", "reveal"):
        out[15] = True
        return out + boards
    r, c = g["round"], g["cutoffs"][g["round"]]
    text = f"Round {r + 1} of {game.ROUNDS}. Score {game_total(g)}."
    if "year" in g["hints"]:
        text += f" Today is {Y.index[c]:%Y}."
    # One dot per round: filled gold for a full sweep, navy for played, ring for current.
    dots = [
        html.Span(
            className="dot "
            + (
                ("sweep" if all(g["results"][i]["beaten"].values()) else "played")
                if i < len(g["results"])
                else "current"
                if i == r
                else ""
            ),
            title=f"Round {i + 1}",
        )
        for i in range(game.ROUNDS)
    ]
    s = g["streak"]
    streak = (
        f"Streak {s}: x{game.STREAK_MULT} active"
        if s >= game.STREAK_AFTER
        else f"Streak {s} of {game.STREAK_AFTER + 1} for x{game.STREAK_MULT}"
        if s
        else None
    )
    head = [
        html.Span(dots, className="dots", **{"aria-hidden": "true"}),
        html.Span(text),
        html.Span(streak, className="streak") if streak else None,
    ]
    recent = Y.iloc[c - 11 : c + 1]
    table = html.Table(
        [
            html.Thead(html.Tr([html.Th("Month"), html.Th("Yield")])),
            html.Tbody(
                [
                    html.Tr([html.Td(i - 11), html.Td(f"{v:.2f}%")])
                    for i, v in enumerate(recent)
                ]
            ),
        ],
        className="board",
    )
    out[3:13] = [
        head,
        game_figure(g, drawn),
        phase != "draw",
        "arima" in g["hints"],
        "ols" in g["hints"],
        "year" in g["hints"],
        table,
        phase != "reveal",
        score_card(g["results"][-1], game_total(g)) if phase == "reveal" else [],
        "Next round" if r + 1 < game.ROUNDS else "See final score",
    ]
    if phase == "reveal":
        dates = Y.index[c : c + game.STEPS + 1]
        out[13] = {
            "x": [f"{d:%Y-%m-%d}" for d in dates],
            "y": Y.iloc[c : c + game.STEPS + 1].tolist(),
        }
        out[14:16] = [0, False]
    else:
        out[15] = True
    return out + boards


app.clientside_callback(
    "function(d) { return !(d && d.path); }",
    Output("submit-btn", "disabled"),
    Input("user-path", "data"),
)
app.clientside_callback(
    ClientsideFunction("game", "straight"),
    Output("fallback-y", "className"),
    Input("fallback-btn", "n_clicks"),
    prevent_initial_call=True,
)
app.clientside_callback(
    ClientsideFunction("game", "reveal"),
    Output("reveal-panel", "style"),
    Input("reveal-tick", "n_intervals"),
    State("reveal-data", "data"),
    prevent_initial_call=True,
)
if __name__ == "__main__":
    app.run()
