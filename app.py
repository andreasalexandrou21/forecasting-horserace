"""Forecasting Horserace dashboard. Run: python app.py"""

import hashlib
import os
import sqlite3
import time
import unicodedata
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
    BOX_JENKINS_SPEC,
    DEFAULT_EVAL,
    HORIZONS,
    MAX_EVAL,
    MIN_EVAL,
    FRED_PATH,
    GARCH_LABEL,
    VOL_BENCH,
    describe_data,
    diagnostics,
    format_arima_spec,
    load_data,
    mean_verdict,
    qlike,
    run_mean_race,
    run_vol_race,
    unit_root_tests,
    vol_verdict,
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


# One colour per model everywhere (Okabe-Ito, colourblind-safe).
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
    ink="#0f172a",
    muted="#526071",
    grid="#e6ebf2",
    axis="#cbd5e1",
    hover="#ffffff",
    win="#047857",
    lose="#b91c1c",
    navy="#004377",
)
FONT = '"Segoe UI Variable", "Segoe UI", system-ui, -apple-system, sans-serif'


def color(name):
    return T["ink"] if name in ("Actual", "Proxy") else COLORS.get(name, T["muted"])


def rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


def make_template(t):
    # Editorial chart style: subtle horizontal grid, crisp typography, transparent card backdrop.
    return go.layout.Template(
        layout=dict(
            font=dict(family=FONT, size=13, color=t["ink"]),
            title=dict(
                font=dict(size=15.5, color=t["ink"]),
                x=0,
                xanchor="left",
                xref="paper",
                pad=dict(b=8),
                subtitle=dict(font=dict(size=12, color=t["muted"])),
            ),
            colorway=[COLORS[m] for m in ("OLS", "ARIMA", "GARCH")],
            barmode="overlay",
            bargap=0.68,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=56, r=16, t=64, b=40),
            hovermode="x unified",
            hoverlabel=dict(
                bgcolor=t["hover"],
                bordercolor=t["axis"],
                font=dict(size=12.5, color=t["ink"]),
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
                spikedash="dot",
                spikecolor=t["navy"],
                unifiedhovertitle_text="<b>%{x|%b %Y}</b>",
            ),
            yaxis=dict(
                gridcolor=t["grid"],
                griddash="dot",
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


def kpi(label, value, note="", extra=None, accent=None, badge=None, badge_cls="", best=False):
    head = [html.Span(label, className="kpi-label")]
    if badge:
        head.append(html.Span(badge, className=f"kpi-badge {badge_cls}".strip()))
    cls = "kpi kpi-best" if best else "kpi"
    style = {"--kpi-accent": accent} if accent else None
    # Note: children[1] must stay the .kpi-value Div for draw.js's number-counting animation.
    return html.Div(
        [
            html.Div(head, className="kpi-head"),
            html.Div(value, className="kpi-value"),
            html.Div(note, className="kpi-note"),
            extra,
        ],
        className=cls,
        style=style,
    )


def sparkline(s):
    fig = go.Figure(
        [
            go.Scatter(
                x=s.index,
                y=s,
                mode="lines",
                line=dict(width=1.8, color=T["navy"]),
                fill="tozeroy",
                fillcolor="rgba(0, 67, 119, 0.10)",
            ),
            go.Scatter(
                x=[s.index[-1]],
                y=[s.iloc[-1]],
                mode="markers",
                marker=dict(size=5.5, color=T["navy"], line=dict(width=1.5, color="#ffffff")),
            ),
        ]
    )
    lo, hi = float(s.min()), float(s.max())
    pad = (hi - lo) * 0.18 or 0.5
    fig.update_layout(
        template="none",
        showlegend=False,
        margin=dict(l=2, r=4, t=2, b=2),
        xaxis_visible=False,
        yaxis=dict(visible=False, range=[lo - pad * 0.5, hi + pad]),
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
            font=dict(size=11.5, color=color(name)),
            bgcolor="rgba(255,255,255,0.88)",
            borderpad=2,
            showarrow=False,
            **({"row": row, "col": 1} if row else {}),
        )
    # End the axis at the last month; the labels sit in the right margin.
    fig.update_xaxes(range=[fig.data[0].x[0], x])


def data_figure(split, show_events):
    y_est = Y[Y.index <= split]
    y_eval = Y[Y.index > split]
    fig = go.Figure(
        [
            go.Bar(
                x=y_est.index,
                y=y_est,
                marker=dict(color="rgba(56, 152, 236, 0.16)", line_width=0),
                hoverinfo="skip",
                showlegend=False,
            ),
            go.Bar(
                x=y_eval.index,
                y=y_eval,
                marker=dict(color="rgba(0, 114, 178, 0.22)", line_width=0),
                hoverinfo="skip",
                showlegend=False,
            ),
            go.Scatter(
                x=Y.index,
                y=Y,
                name="Greek 10Y yield",
                line=dict(color="#002542", width=2.4),
                fill="tozeroy",
                fillgradient=dict(
                    type="vertical",
                    colorscale=[
                        [0, "rgba(56, 152, 236, 0.06)"],
                        [0.5, "rgba(56, 152, 236, 0.22)"],
                        [1, "rgba(56, 152, 236, 0.38)"],
                    ],
                ),
                hovertemplate="%{y:.2f}%",
            ),
            go.Scatter(
                x=[Y.index[-1]],
                y=[Y.iloc[-1]],
                mode="markers",
                marker=dict(size=8, color=COLORS["OLS"], line=dict(width=2, color="#ffffff")),
                hoverinfo="skip",
                showlegend=False,
            ),
        ]
    )
    # Shade what is scored (the evaluation window), plus a sleek bottom range-bar indicator.
    fig.add_vrect(
        x0=split, x1=Y.index[-1], fillcolor=COLORS["OLS"], opacity=0.075, line_width=0
    )
    fig.add_vline(x=split, line_color=COLORS["OLS"], line_dash="dash", line_width=1.2)
    fig.add_shape(
        type="line",
        x0=Y.index[0],
        x1=Y.index[-1],
        y0=0,
        y1=0,
        xref="x",
        yref="paper",
        line=dict(color="rgba(203, 213, 225, 0.85)", width=5),
    )
    fig.add_shape(
        type="line",
        x0=split,
        x1=Y.index[-1],
        y0=0,
        y1=0,
        xref="x",
        yref="paper",
        line=dict(color=COLORS["OLS"], width=5),
    )
    fig.add_annotation(
        x=split,
        y=0.96,
        yref="paper",
        text="<b>Evaluation window</b>",
        xanchor="left",
        xshift=8,
        yanchor="top",
        font=dict(size=11, color=COLORS["OLS"]),
        bgcolor="rgba(239, 246, 255, 0.94)",
        bordercolor="rgba(0, 114, 178, 0.28)",
        borderwidth=1,
        borderpad=5,
    )
    fig.add_annotation(
        x=Y.index[-1],
        y=0.80,
        yref="paper",
        text=f"<b>{Y.iloc[-1]:.2f}%</b><br><span style='font-size:10px;color:#526071'>Latest ({Y.index[-1]:%b %Y})</span>",
        xanchor="right",
        xshift=-6,
        yanchor="top",
        align="center",
        font=dict(size=14, color="#002542"),
        bgcolor="rgba(239, 246, 255, 0.94)",
        bordercolor="rgba(0, 114, 178, 0.28)",
        borderwidth=1,
        borderpad=7,
    )
    if len(FILLED):
        fig.add_trace(
            go.Scatter(
                x=FILLED,
                y=Y[FILLED],
                mode="markers",
                name="Interpolated (missing in source)",
                marker=dict(
                    symbol="circle-open", size=10, color="#D55E00", line_width=2.2
                ),
            )
        )
    if show_events:
        for i, (d, label) in enumerate(EVENTS.items()):
            # add_vline(annotation_text=...) breaks on date axes, so line and label are separate calls
            fig.add_vline(x=d, line_dash="dot", line_color="rgba(100,116,139,0.42)", line_width=1)
            # above the plot, alternating two heights so neighbours never collide
            fig.add_annotation(
                x=d,
                y=1.02 + 0.065 * (i % 2),
                yref="paper",
                text=label,
                yanchor="bottom",
                font=dict(size=10.5, color=T["muted"]),
                bgcolor="rgba(248,250,252,0.92)",
                borderpad=2,
            )
    # page header already names the series; the hint under the chart explains the marker
    return base_layout(fig, None).update_layout(
        showlegend=False,
        margin_t=56,
        yaxis_title="Yield (% p.a.)",
        yaxis_ticksuffix="%",
    )


def panels(series, height_gap=0.085):
    """One small chart per series, stacked on a shared time axis. `series` maps a panel
    title -> (data, colour, number format)."""
    fig = make_subplots(
        rows=len(series),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=height_gap,
        subplot_titles=list(series),
    )
    for i, (data, colour, fmt) in enumerate(series.values(), 1):
        fig.add_trace(
            go.Bar(
                x=data.index,
                y=data,
                marker=dict(color=rgba(colour, 0.20), line_width=0),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=i,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=data.index,
                y=data,
                name="",
                line=dict(color=colour, width=1.7),
                hovertemplate=fmt,
            ),
            row=i,
            col=1,
        )
    fig.update_annotations(
        x=0, xanchor="left", font=dict(size=12.5, color=T["ink"]), showarrow=False
    )
    fig.update_xaxes(unifiedhovertitle_text="<b>%{x|%b %Y}</b>")
    return base_layout(fig, None).update_layout(showlegend=False, margin_t=32)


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
    fig.add_trace(
        go.Bar(
            x=fc.index,
            y=fc["Actual"],
            marker=dict(color="rgba(15, 23, 42, 0.07)", line_width=0),
            hoverinfo="skip",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    for col in ["Actual", *models]:
        fig.add_trace(
            go.Scatter(
                x=fc.index,
                y=fc[col],
                name=col,
                line=dict(color=color(col), width=2.8 if col == "Actual" else 1.7),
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
                line=dict(color=color(m), width=1.6),
                hovertemplate="%{y:+.2f} pp",
                showlegend=False,
            ),
            row=2,
            col=1,
        )
    fig.add_hline(y=0, line_color=T["axis"], line_dash="dash", line_width=1.2, row=2, col=1)
    end_labels(
        fig,
        {c: (fc.index[-1], fc[c].iloc[-1]) for c in fc.columns},
        fc.max().max() - fc.min().min(),
        row=1,
        gap=0.09,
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
    ).update_layout(showlegend=False, margin_r=88)


def ratio_figure(board):
    title = "Who wins: RMSE relative to naive"
    # Ascending order puts the best model at the top.
    b = board["RMSE ratio"].sort_values(ascending=False)
    fig = go.Figure()
    pad = max(0.05, (b - 1).abs().max() * 1.6)
    fig.add_vrect(x0=1 - pad, x1=1, fillcolor=T["win"], opacity=0.045, line_width=0)
    for m, v in b.items():
        # lollipop: stick from the reference line at 1 to the model's ratio
        fig.add_trace(
            go.Scatter(
                x=[1, v],
                y=[m, m],
                mode="lines",
                line=dict(color=color(m), width=3),
                hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=b,
            y=b.index,
            mode="markers+text",
            marker=dict(
                size=14,
                color=[color(m) for m in b.index],
                line=dict(width=2, color="#ffffff"),
            ),
            text=[f"<b>{v:.3f}</b>" for v in b],
            textposition=["middle right" if v >= 1 else "middle left" for v in b],
            textfont=dict(size=12, color=T["ink"]),
            cliponaxis=False,
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=1, line_color=T["axis"], line_dash="dash", line_width=1.3)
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
        margin_r=88,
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
    bar_colors = [
        "rgba(0, 158, 115, 0.24)" if v >= 0 else "rgba(185, 28, 28, 0.18)"
        for v in d
    ]
    fig = go.Figure(
        [
            go.Bar(
                x=d.index,
                y=d,
                marker=dict(color=bar_colors, line_width=0),
                hoverinfo="skip",
                showlegend=False,
            ),
            go.Scatter(
                x=d.index,
                y=d,
                name="GARCH",
                line=dict(color=color("GARCH"), width=2.3),
                hovertemplate="%{y:+.2f}",
            ),
        ]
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

    def cell(c, v):
        if isinstance(v, str):
            return html.Td(v)
        if pd.isna(v):
            return html.Td("")
        text = "<0.001" if "p" in c.split() and v < 0.001 else f"{v:.3f}"
        if "ratio" in c:
            tone = "win" if v < 1 else "lose" if v > 1 else "neutral"
            return html.Td(html.Span(text, className=f"ratio-pill {tone}"), className=tone)
        if "R²" in c:
            tone = "win" if v > 0 else "lose" if v < 0 else "neutral"
            return html.Td(html.Span(text, className=f"ratio-pill {tone}"), className=tone)
        if "p" in c.split() and v < 0.05:
            return html.Td(text, className="sig")
        return html.Td(text)

    rows = [
        html.Tr(
            [html.Td(m)] + [cell(c, v) for c, v in r.items()],
            className="best" if m == best else "",
        )
        for m, r in board.iterrows()
    ]
    return html.Table([html.Thead(head), html.Tbody(rows)], className="board")


def result_summary(board, vol_board, h, n_eval):
    def dm_badge(p):
        value = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        sig = p < 0.05
        label = f"DM {value} · {'Significant' if sig else 'Not significant'}"
        return html.Span(label, className=f"dm-pill {'sig' if sig else 'muted'}")

    mean_ratio = board.loc["ARIMA", "RMSE ratio"]
    vol_ratio = vol_board.loc["GARCH", "QLIKE ratio"]
    mean_pct = abs((1 - mean_ratio) * 100)
    vol_pct = abs((1 - vol_ratio) * 100)
    mean_win = mean_ratio <= 1
    vol_win = vol_ratio <= 1

    return html.Section(
        [
            html.Div(
                [
                    html.Span("THE FORECASTING HORSE RACE", className="eyebrow"),
                    html.H2("Which model earns its place?"),
                    html.P(
                        "Out-of-sample forecast accuracy scored against the random walk and rolling variance benchmarks.",
                        className="summary-deck",
                    ),
                    html.Div(
                        [
                            html.Span(f"{n_eval} monthly forecasts", className="meta-pill"),
                            html.Span(f"{h}-month horizon", className="meta-pill"),
                            html.Span("Greek 10Y yield", className="meta-pill"),
                        ],
                        className="summary-pills",
                    ),
                ],
                className="summary-lead",
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Span("01 / YIELD FORECAST", className="result-kicker"),
                                    dm_badge(board.attrs["tests"].loc["ARIMA vs Naive", "p (squared)"]),
                                ],
                                className="result-top",
                            ),
                            html.Strong("ARIMA"),
                            html.Div(
                                [
                                    html.Span(
                                        f"{mean_pct:.1f}% {'lower' if mean_win else 'higher'} RMSE",
                                        className=f"result-number {'win' if mean_win else 'lose'}",
                                    ),
                                    html.Span(" vs naive random walk", className="result-vs"),
                                ],
                                className="result-stat",
                            ),
                            html.Span(
                                f"RMSE ratio {mean_ratio:.3f}× · Expanding window",
                                className="result-detail",
                            ),
                        ],
                        className="result-card arima-result",
                        key=f"arima-{n_eval}-{h}",  # a new key replays the card flip
                    ),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Span("02 / VOLATILITY FORECAST", className="result-kicker"),
                                    dm_badge(vol_board.loc["GARCH", "DM p QLIKE"]),
                                ],
                                className="result-top",
                            ),
                            html.Strong("GARCH"),
                            html.Div(
                                [
                                    html.Span(
                                        f"{vol_pct:.1f}% {'lower' if vol_win else 'higher'} QLIKE",
                                        className=f"result-number {'win' if vol_win else 'lose'}",
                                    ),
                                    html.Span(" vs rolling variance", className="result-vs"),
                                ],
                                className="result-stat",
                            ),
                            html.Span(
                                f"QLIKE ratio {vol_ratio:.3f}× · Student-t errors",
                                className="result-detail",
                            ),
                        ],
                        className="result-card garch-result",
                        key=f"garch-{n_eval}-{h}",
                    ),
                ],
                className="result-grid",
            ),
        ],
        className="result-summary",
        **{"aria-label": "Forecast results summary"},
    )


def model_key_card():
    items = [
        ("Naive", "Random walk"),
        ("OLS", "Macro regression"),
        ("ARIMA", "Box-Jenkins log"),
        ("OLS-GARCH", "Regression + GARCH"),
        ("GARCH", "Conditional variance"),
    ]
    return html.Div(
        [
            html.Div("Model Palette", className="key-title"),
            html.Ul(
                [
                    html.Li(
                        [
                            html.Span(className="swatch", style={"backgroundColor": COLORS[m]}),
                            html.Span(m, className="key-name"),
                            html.Span(desc, className="key-desc"),
                        ]
                    )
                    for m, desc in items
                ],
                className="model-key-list",
            ),
        ],
        className="model-key",
    )


# A <details> so phones can fold the controls away; style.css keeps it open on wide screens.
controls = html.Details(
    [
        html.Summary(
            [
                html.H3("Controls"),
                html.Span("Parameters", className="sidebar-badge"),
            ]
        ),
        html.Div(
            [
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
                    "Held-out months scored out-of-sample. Specifications were chosen on earlier data only.",
                    className="hint",
                ),
            ],
            className="control-group",
        ),
        html.Div(
            [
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
            ],
            className="control-group",
        ),
        html.Div(
            [
                html.Label("Chart options"),
                dcc.Checklist(
                    id="events",
                    options=[{"label": "Show crisis events", "value": "on"}],
                    value=["on"],
                    className="checklist",
                    persistence=True,
                    persistence_type="session",
                ),
            ],
            className="control-group",
        ),
        html.Div(id="split-text", className="split-card"),
        model_key_card(),
    ],
    className="sidebar",
)

# ---- Play tab: Beat the Model -------------------------------------------------------
GAME_PATHS = game.precompute(Y)  # model paths at every playable cutoff, fitted once
POOL = sorted(GAME_PATHS)
YOU = "#CC79A7"  # Okabe-Ito pink; only OLS-GARCH shares it, and it is not in the game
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
        # under the plot: above it, the legend collides with the title on phones
        legend=dict(x=0, xanchor="left", y=-0.1, yanchor="top"),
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


def name_key(name):
    """The same player however the name is typed: ignores capitals, accents (Greek
    capitals have none) and extra spaces."""
    letters = unicodedata.normalize("NFD", name)
    plain = "".join(ch for ch in letters if not unicodedata.combining(ch))
    return " ".join(plain.casefold().split())


def db():
    con = sqlite3.connect(DB)
    con.create_function("name_key", 1, name_key)
    return closing(con)


with db() as con, con:
    if os.environ.get("LEADERBOARD_RESET") == "1":
        con.execute("DROP TABLE IF EXISTS scores")
    con.execute("CREATE TABLE IF NOT EXISTS scores (name TEXT, score INTEGER)")


def top_scores(limit=10):
    """One row per player: best score and games played. limit=-1 returns everyone."""
    with db() as con:
        # With MAX, SQLite takes name and rowid from the best game. On a tie the older one leads.
        rows = con.execute(
            "SELECT name, MAX(score) AS best, COUNT(*) FROM scores "
            "GROUP BY name_key(name) ORDER BY best DESC, rowid LIMIT ?",
            (limit,),
        )
        return [{"name": n, "score": sc, "games": k} for n, sc, k in rows]


def leader_note(name, score):
    """How a finished game compares with the board. Call before add_score."""
    board = top_scores(-1)
    if not board:
        return "You are the first on the board."
    leader = board[0]
    # "Anonymous" is shared by everyone without a name, so it is never "you".
    mine = [
        e
        for e in board
        if name != "Anonymous" and name_key(e["name"]) == name_key(name)
    ]
    gap = score - leader["score"]
    points = f"{gap} point{'' if gap == 1 else 's'}"
    if gap > 0 and leader in mine:
        return f"New record! You beat your own top score by {points}."
    if gap > 0:
        return f"New leader! You beat {leader['name']} by {points}."
    if mine and score < mine[0]["score"]:
        return f"Your best is still {mine[0]['score']}."
    return ""


def add_score(name, score):
    with db() as con, con:
        con.execute("INSERT INTO scores VALUES (?, ?)", (name, score))


def leaderboard_table(board):
    if not board:
        return html.P("No scores yet. Be the first on the board.", className="hint")
    return html.Table(
        [
            html.Thead(
                html.Tr([html.Th(c) for c in ("#", "Name", "Score", "Games")])
            ),
            html.Tbody(
                [
                    html.Tr(
                        [
                            html.Td(
                                html.Span(str(i), className=f"rank-badge rank-{i}" if i <= 3 else "rank-badge")
                            ),
                            html.Td(e["name"]),
                            html.Td(f"{e['score']:,}"),
                            html.Td(e["games"]),
                        ]
                    )
                    for i, e in enumerate(board, 1)
                ]
            ),
        ],
        className="board scores",
    )


play_tab = dcc.Tab(
    label="Play: beat the model",
    children=[
        html.Div(
            id="start-view",
            className="play",
            children=[
                html.Div(
                    [
                        html.Div(
                            [
                                html.Span("INTERACTIVE CHALLENGE", className="eyebrow"),
                                html.H3("Beat the Model"),
                                html.P(
                                    f"Play {game.ROUNDS} rounds against our fitted models. Each round shows the yield up to a hidden date. Drag across the shaded zone to forecast the next 12 months (release early to stay flat).",
                                    className="hint play-lead",
                                ),
                                html.Div(
                                    [
                                        html.Span(
                                            f"Beat {m} +{p}",
                                            className="score-pill",
                                            style={"--pill-color": COLORS.get(m, T["navy"])},
                                        )
                                        for m, p in game.HORSE_POINTS.items()
                                    ]
                                    + [
                                        html.Span(f"Accuracy up to +{game.SKILL_MAX}", className="score-pill accent"),
                                        html.Span(f"3-round sweep ×{game.STREAK_MULT}", className="score-pill gold"),
                                    ],
                                    className="score-pills",
                                ),
                                html.Div(
                                    [
                                        dcc.Input(
                                            id="player",
                                            placeholder="Enter your name",
                                            maxLength=20,
                                            debounce=True,
                                            persistence=True,  # the browser remembers the name
                                        ),
                                        html.Button("Start game", id="start-btn", className="btn"),
                                    ],
                                    className="controls-row start-form",
                                ),
                            ],
                            className="panel play-brief",
                        ),
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Span("HALL OF FAME", className="eyebrow"),
                                        html.H4("High scores"),
                                    ],
                                    className="panel-head",
                                ),
                                html.Div(id="board-start", className="scroll"),
                            ],
                            className="panel play-board-card",
                        ),
                    ],
                    className="play-grid",
                ),
            ],
        ),
        html.Div(
            id="round-view",
            className="play",
            hidden=True,
            children=[
                # Left panel: score and hints while drawing, the results after Submit.
                html.Div(
                    className="game-panel",
                    children=[
                        html.Div(id="round-head", className="round-head"),
                        html.Div(
                            id="hints",
                            children=[
                                html.H4("Hints"),
                                html.Button(
                                    f"Peek ARIMA (-{game.HINTS['arima']})",
                                    id="hint-arima",
                                    className="btn ghost",
                                ),
                                html.Button(
                                    f"Peek OLS (-{game.HINTS['ols']})",
                                    id="hint-ols",
                                    className="btn ghost",
                                ),
                                html.Button(
                                    f"Reveal the year (-{game.HINTS['year']})",
                                    id="hint-year",
                                    className="btn ghost",
                                ),
                            ],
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
                    [
                        dcc.Graph(
                            id="game-fig",
                            config={"displayModeBar": False},
                            responsive=True,
                        ),
                        html.Div(id="data-table"),
                    ],
                    className="chart-row",
                ),
                html.Div(
                    id="draw-controls",
                    className="controls-row",
                    children=[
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
                # Opened and closed by draw.js, which also fills the emoji rain.
                html.Dialog(
                    id="end-pop",
                    children=[
                        html.Div(className="rain", **{"aria-hidden": "true"}),
                        html.Div(
                            [
                                html.Div(id="pop-body"),
                                html.Div(
                                    [
                                        html.Button(
                                            "Play again", id="pop-again", className="btn"
                                        ),
                                        html.Button(
                                            "See high scores", className="btn ghost"
                                        ),
                                    ],
                                    className="pop-buttons",
                                ),
                            ],
                            className="pop-card",
                        ),
                    ],
                    **{"aria-label": "Final score"},
                ),
            ],
        ),
    ],
)
game_stores = [
    # Game survives a reload within the tab session; the scores live in the database and this
    # store only signals that a game has just finished.
    dcc.Store(id="game", storage_type="session"),
    dcc.Store(id="leaderboard"),
    dcc.Store(id="user-path"),
    dcc.Store(id="reveal-data"),
    dcc.Interval(id="reveal-tick", interval=120, max_intervals=12, disabled=True),
]

# ---- Data and Diagnostics tabs: fixed samples, so they are built once ----------------
INPUTS, STATS = describe_data(Y)
DIAG = diagnostics(Y)
# What each model's tests mean for the race: (title, residual panel title, text).
DIAG_TEXT = {
    "ARIMA": (
        format_arima_spec(BOX_JENKINS_SPEC),
        "ARIMA residuals (% change)",
        "No autocorrelation is left, so the mean equation is adequate. The residuals still "
        "have fat tails and volatility clusters, which is what the GARCH model is for.",
    ),
    "GARCH": (
        GARCH_LABEL,
        "ARIMA-GARCH standardised residuals",
        "Fitted to the ARIMA residuals. The volatility clusters are gone. The tails are still "
        "fatter than normal, which the Student-t errors allow for. α + β is 1, so a shock to "
        "the variance does not die out and there is no finite long-run variance.",
    ),
    "OLS": (
        "OLS",
        "OLS residuals (pp)",
        "None of the inputs is significant, and the residuals show autocorrelation and "
        "volatility clusters. The standard errors are Newey-West with 4 lags, which allow "
        "for both.",
    ),
    "OLS-GARCH": (
        "OLS-GARCH(1,1)-t",
        "OLS-GARCH standardised residuals",
        "The same regression with GARCH errors. The autocorrelation and the volatility "
        "clusters are gone, and the German yield becomes significant.",
    ),
}


def section_intro(eyebrow, title, subtitle=None):
    children = [html.Span(eyebrow, className="eyebrow"), html.H3(title)]
    if subtitle:
        children.append(html.P(subtitle))
    return html.Div(children, className="section-intro")


def diagnostics_block(name):
    d, (title, _, text) = DIAG[name], DIAG_TEXT[name]
    first, last = d["resid"].index[[0, -1]]
    return [
        html.Div(
            [
                html.Div(
                    [
                        html.Span(name, className="model-tag", style={"--tag-color": color(name)}),
                        html.H4(title),
                        html.Span(
                            f"{first:%b %Y} – {last:%b %Y} · {len(d['resid'])} months",
                            className="sample-pill",
                        ),
                    ],
                    className="diag-head",
                ),
                html.P(text, className="hint"),
                html.Div(
                    [
                        html.Div(scoreboard(d["coefs"], None), className="scroll"),
                        html.Div(scoreboard(d["tests"], None), className="scroll"),
                    ],
                    className="duo",
                ),
            ],
            className="panel diag-card",
            style={"--card-accent": color(name)},
        )
    ]


diagnostics_tab = dcc.Tab(
    label="Diagnostics",
    children=[
        section_intro(
            "MODEL SPECIFICATION & CHECKS",
            "Pre-race diagnostics on the estimation sample",
            "Specifications stay fixed in the race (ARIMA order from Box-Jenkins, OLS lags from BIC). Only parameters are re-estimated on an expanding window at every origin.",
        ),
        html.Div(
            [
                html.Div(
                    [
                        html.Span("STATIONARITY", className="eyebrow"),
                        html.H4("Unit root tests"),
                    ],
                    className="panel-head",
                ),
                html.Div(scoreboard(unit_root_tests(Y), None), className="scroll"),
                html.Details(
                    [
                        html.Summary("How to interpret ADF and KPSS p-values"),
                        html.P(
                            "p-values. I(1) means one unit root. ADF: the null is a unit root. KPSS: the null is stationarity, and its "
                            "p-values are only tabulated between 0.01 and 0.10. The series have a unit root in "
                            "levels and are stationary in changes, so every model works with changes. KPSS is "
                            "borderline for the level of the log yield, so there the ADF test decides. Log "
                            "yield: to April 2020. Other series: to January 2015.",
                            className="hint",
                        ),
                    ],
                    className="method-note",
                ),
            ],
            className="panel",
        ),
        html.Div(
            [
                html.Div(
                    [
                        html.Span("RESIDUAL SERIES", className="eyebrow"),
                        html.H4("Model residuals across the estimation window"),
                    ],
                    className="panel-head",
                ),
                dcc.Graph(
                    id="resid-fig",
                    figure=panels(
                        {
                            DIAG_TEXT[m][1]: (d["resid"], color(m), "%{y:.2f}")
                            for m, d in DIAG.items()
                        }
                    ),
                    config={"displaylogo": False},
                    responsive=True,
                ),
            ],
            className="panel chart-panel",
        ),
        html.Div(
            [block for m in DIAG for block in diagnostics_block(m)],
            className="diag-stack",
        ),
        html.Details(
            [
                html.Summary("Diagnostic test definitions"),
                html.P(
                    "Ljung-Box and Breusch-Godfrey: the null is no autocorrelation. Ljung-Box on the "
                    "squared residuals and ARCH-LM: the null is constant variance. Jarque-Bera: the "
                    "null is normality. The result is at the 5% level. GARCH models are tested on "
                    "standardised residuals.",
                    className="hint",
                ),
            ],
            className="method-note",
        ),
    ],
)

app = Dash(__name__, title="Forecasting Horserace")
server = app.server  # gunicorn entry point: gunicorn app:server

tabs = dcc.Tabs(
    mobile_breakpoint=0,  # keep one row of tabs on phones; style.css lets it scroll sideways
    children=[
        dcc.Tab(
            label="Data",
            children=[
                section_intro(
                    "HISTORICAL SERIES",
                    "Greek 10-year government bond yield",
                    "Monthly benchmark yield (% p.a.) from euro entry in Jan 2001 through Oct 2026, showing the out-of-sample evaluation window.",
                ),
                html.Div(
                    [
                        dcc.Graph(
                            id="data-fig", config={"displaylogo": False}, responsive=True
                        ),
                        html.P(
                            "July 2015 is missing in the source (Greek bank holiday and capital controls); "
                            "filled by linear interpolation and marked on the chart.",
                            className="hint chart-footnote",
                        ),
                    ],
                    className="panel chart-panel",
                ),
                html.Div(
                    [
                        html.Div(
                            [
                                html.Span("MACRO REGRESSORS", className="eyebrow"),
                                html.H4("OLS explanatory inputs"),
                            ],
                            className="panel-head",
                        ),
                        dcc.Graph(
                            id="inputs-fig",
                            figure=panels(
                                {
                                    f"{c} (%)": (
                                        INPUTS[c],
                                        ("#5b6ee1", "#009E73", "#d97706")[idx % 3],
                                        "%{y:.2f}%",
                                    )
                                    for idx, c in enumerate(INPUTS.columns[1:])
                                }
                            ),
                            config={"displaylogo": False},
                            responsive=True,
                        ),
                    ],
                    className="panel chart-panel",
                ),
                html.Div(
                    [
                        html.Div(
                            [
                                html.Span("SUMMARY TABLE", className="eyebrow"),
                                html.H4("Descriptive statistics"),
                            ],
                            className="panel-head",
                        ),
                        html.Div(scoreboard(STATS, None), className="scroll"),
                        html.P(
                            f"Full sample, {N} months, in %. A normal distribution has skewness 0 and "
                            "kurtosis 3.",
                            className="hint chart-footnote",
                        ),
                    ],
                    className="panel",
                ),
            ],
        ),
        dcc.Tab(
            label="Mean race",
            children=[
                section_intro(
                    "LEVEL FORECASTS",
                    "Mean forecast race against the naive random walk",
                    "Expanding-window forecasts re-estimated at every monthly origin over the held-out evaluation period.",
                ),
                html.Div(
                    dcc.Graph(
                        id="race-fig",
                        className="race",
                        config={"displaylogo": False},
                        responsive=True,
                    ),
                    className="panel chart-panel",
                ),
                html.Div(
                    [
                        html.Div(
                            dcc.Graph(
                                id="ratio-fig",
                                className="race",
                                config={"displaylogo": False},
                                responsive=True,
                            ),
                            className="panel chart-panel",
                        ),
                        html.Div(
                            dcc.Graph(
                                id="loss-fig",
                                className="race",
                                config={"displaylogo": False},
                                responsive=True,
                            ),
                            className="panel chart-panel",
                        ),
                    ],
                    className="duo",
                ),
                html.Div(
                    [
                        html.Div(
                            [
                                html.Span("OUT-OF-SAMPLE ACCURACY", className="eyebrow"),
                                html.H4("Scoreboard"),
                            ],
                            className="panel-head",
                        ),
                        html.P(id="verdict", className="verdict"),
                        html.Div(id="board"),
                        html.H4("Forecast tests", className="sub-heading"),
                        html.Div(id="tests-board"),
                    ],
                    className="panel",
                ),
                html.Details(
                    [
                        html.Summary("Model specifications & statistical test notes"),
                        html.P(
                            "Ratio: model loss / naive loss, below 1 beats the naive random walk. The "
                            "best RMSE is marked. R² vs naive: 1 - MSE model / MSE naive, above 0 beats "
                            "naive. It is measured against naive because the usual R² is high for any "
                            "slow-moving series. All models are re-estimated on an expanding window at "
                            "every forecast origin.",
                            className="hint",
                        ),
                        html.P(
                            "ARIMA(0,1,1) on the log yield with a March 2020 dummy, identified by the "
                            "Box-Jenkins procedure. OLS: the change in the yield on lagged changes in "
                            "inflation, the German 10-year yield and the Greek interbank rate, lags "
                            "chosen by BIC. OLS-GARCH: the same regression with GARCH(1,1) Student-t "
                            "errors.",
                            className="hint",
                        ),
                        html.P(
                            "DM: Diebold-Mariano test of equal accuracy on squared and absolute errors "
                            "(two-sided). A negative statistic favours the first model. Clark-West: "
                            "one-sided test on squared errors for a benchmark nested in the model, as "
                            "the random walk is here. A small p-value means the model beats naive.",
                            className="hint",
                        ),
                    ],
                    className="method-note",
                    open=True,  # the specs and Clark-West note must be seen
                ),
            ],
        ),
        dcc.Tab(
            label="Volatility race",
            children=[
                section_intro(
                    "CONDITIONAL VARIANCE",
                    "Volatility race: ARIMA-GARCH(1,1)-t vs rolling variance",
                    "Evaluated on QLIKE loss against squared one-step ARIMA forecast errors on a logarithmic variance scale.",
                ),
                html.Div(
                    dcc.Graph(
                        id="vol-fig",
                        className="race",
                        config={"displaylogo": False},
                        responsive=True,
                    ),
                    className="panel chart-panel",
                ),
                html.Div(
                    dcc.Graph(
                        id="vol-loss-fig",
                        className="race",
                        config={"displaylogo": False},
                        responsive=True,
                    ),
                    className="panel chart-panel",
                ),
                html.Div(
                    [
                        html.Div(
                            [
                                html.Span("VOLATILITY ACCURACY", className="eyebrow"),
                                html.H4("Scoreboard"),
                            ],
                            className="panel-head",
                        ),
                        html.P(id="vol-verdict", className="verdict"),
                        html.Div(id="vol-board"),
                    ],
                    className="panel",
                ),
                html.Details(
                    [
                        html.Summary("Volatility model & QLIKE benchmark notes"),
                        html.P(
                            "GARCH forecasts the conditional variance, so it races separately from the "
                            "yield forecasts. Ratio: model loss / benchmark loss, below 1 beats the "
                            "benchmark. The best QLIKE is marked.",
                            className="hint",
                        ),
                        html.P(
                            f"{GARCH_LABEL}: at every origin the ARIMA(0,1,1) on the log yield is "
                            "re-estimated, then a GARCH(1,1) with Student-t errors is fitted to its "
                            "residuals. Benchmark: the mean of the last 60 squared residuals. At h=3 "
                            "both forecast the cumulative variance of the next three months.",
                            className="hint",
                        ),
                        html.P(
                            "Proxy for the realised variance: the squared one-step ARIMA forecast "
                            "errors, summed over the horizon. DM p: two-sided Diebold-Mariano test "
                            "against the benchmark.",
                            className="hint",
                        ),
                    ],
                    className="method-note",
                ),
            ],
        ),
        diagnostics_tab,
        play_tab,
    ]
)

app.layout = html.Div(
    [
        *game_stores,
        html.Header(
            [
                html.Div(
                    [
                        # Crest from ucd.ie (t4media/crest-ucd.svg). For internal coursework use only.
                        html.Img(
                            src=app.get_asset_url("ucd-crest.svg"),
                            alt="University College Dublin",
                            className="crest",
                        ),
                        html.Div(
                            html.Img(
                                src=app.get_asset_url("team-mark.png"),
                                alt="The Trojan Horse Race",
                                className="team-mark",
                            ),
                            className="horse-track",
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
                            ],
                            className="header-titles",
                        ),
                    ],
                    className="header-brand",
                ),
                html.Div(
                    [
                        html.Span("2001 – 2026", className="header-chip"),
                        html.Span(f"{N} obs", className="header-chip"),
                        html.Span("Expanding Window", className="header-chip gold"),
                    ],
                    className="header-meta",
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
                            [html.Div(id="result-summary"), html.Div(id="kpis", className="kpis"), tabs],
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
    Output("result-summary", "children"),
    Output("kpis", "children"),
    Output("data-fig", "figure"),
    Output("race-fig", "figure"),
    Output("ratio-fig", "figure"),
    Output("loss-fig", "figure"),
    Output("verdict", "children"),
    Output("board", "children"),
    Output("tests-board", "children"),
    Output("vol-fig", "figure"),
    Output("vol-loss-fig", "figure"),
    Output("vol-verdict", "children"),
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
    best_model = board["RMSE"].idxmin()
    delta = Y.iloc[-1] - Y.iloc[-2]
    kpis = [
        kpi(
            "Latest yield",
            f"{Y.iloc[-1]:.2f}%",
            f"{delta:+.2f} pp vs {Y.index[-2]:%b}, {Y.index[-1]:%b %Y}",
            sparkline(Y.iloc[-36:]),
            accent="#004377",
        ),
        kpi(
            "Sample",
            f"{N} months",
            f"{N - n_eval} est · {n_eval} eval ({n_eval / N:.0%})",
            accent="#64748b",
        ),
        kpi(
            f"Naive RMSE, h={h}",
            f"{naive['RMSE']:.3f} pp",
            f"MAE {naive['MAE']:.3f} pp",
            accent=COLORS["Naive"],
            badge="Best" if best_model == "Naive" else "Bench",
            badge_cls="win" if best_model == "Naive" else "neutral",
            best=best_model == "Naive",
        ),
        *[
            kpi(
                f"{m} RMSE, h={h}",
                f"{board.loc[m, 'RMSE']:.3f} pp",
                f"{board.loc[m, 'RMSE ratio']:.3f} × naive",
                accent=COLORS[m],
                badge="Best" if best_model == m else f"{(board.loc[m, 'RMSE ratio'] - 1) * 100:+.1f}%",
                badge_cls="win" if best_model == m or board.loc[m, "RMSE ratio"] < 1 else "lose",
                best=best_model == m,
            )
            for m in ("ARIMA", "OLS", "OLS-GARCH")
        ],
    ]
    split_text = [
        html.Div(
            [
                html.Span("Estimation", className="split-k"),
                html.Span(f"{Y.index[0]:%b %Y} – {Y.index[N - n_eval - 1]:%b %Y}", className="split-v"),
            ],
            className="split-row",
        ),
        html.Div(
            [
                html.Span("Evaluation", className="split-k"),
                html.Span(f"{split:%b %Y} – {Y.index[-1]:%b %Y}", className="split-v"),
            ],
            className="split-row",
        ),
    ]
    return (
        result_summary(board, vol_board, h, n_eval),
        kpis,
        data_figure(split, bool(events)),
        race_figure(fc, h),
        ratio_figure(board),
        lossdiff_figure(fc),
        mean_verdict(board),
        scoreboard(board),
        scoreboard(board.attrs["tests"], None),
        vol_figure(vol_fc, h),
        vol_loss_figure(vol_fc),
        vol_verdict(vol_board),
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
    Input("pop-again", "n_clicks"),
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
def play(_start, _again, _pop, _h1, _h2, _h3, _submit, _next, name, drawn, g):
    trig = ctx.triggered_id
    if trig in ("start-btn", "again-btn", "pop-again"):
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
        g["note"] = leader_note(g["name"], game_total(g))
        add_score(g["name"], game_total(g))
        return g, time.time(), None
    raise PreventUpdate


@app.callback(
    Output("start-view", "hidden"),
    Output("round-view", "hidden"),
    Output("end-view", "hidden"),
    Output("round-head", "children"),
    Output("game-fig", "figure"),
    Output("draw-controls", "hidden"),
    Output("hints", "hidden"),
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
    Output("pop-body", "children"),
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
    out += [no_update] * 16
    if phase == "end":
        emojis, text = game.verdict(game_total(g))
        note = g.get("note")
        out[17] = [
            html.H3(f"{g['name']}, final score {game_total(g)}"),
            html.P(text, className="verdict"),
            html.P(note, className="verdict"),
        ]
        out[18] = [
            html.Div(emojis, className="pop-emoji", **{"aria-hidden": "true"}),
            html.Div(game_total(g), className="pop-score"),
            html.P(text, className="pop-text"),
            html.P(note, className="pop-note") if note else None,
        ]
    if phase not in ("draw", "reveal"):
        out[16] = True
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
    out[3:14] = [
        head,
        game_figure(g, drawn),
        phase != "draw",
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
        out[14] = {
            "x": [f"{d:%Y-%m-%d}" for d in dates],
            "y": Y.iloc[c : c + game.STEPS + 1].tolist(),
            "great": g["results"][-1]["total"] >= game.GREAT_ROUND,
        }
        out[15:17] = [0, False]
    else:
        out[16] = True
    return out + boards


# Animations only (draw.js): the horse runs while `update` works, then the cards count.
app.clientside_callback(
    ClientsideFunction("game", "start"),
    Input("n-eval", "value"),
    Input("h", "value"),
)
app.clientside_callback(
    ClientsideFunction("game", "results"),
    Input("kpis", "children"),
    State("n-eval", "value"),
    State("h", "value"),
    prevent_initial_call=True,
)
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
app.clientside_callback(
    ClientsideFunction("game", "finish"),
    Output("end-pop", "className"),
    Input("pop-body", "children"),
    State("leaderboard", "data"),
    prevent_initial_call=True,
)
if __name__ == "__main__":
    app.run()
