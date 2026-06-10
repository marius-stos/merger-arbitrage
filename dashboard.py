"""
Merger Arbitrage Dashboard
==========================
Real-time deal scanner dashboard. Reads output/deals.json and auto-refreshes every 60s.

Run:
    python3 deal_scraper.py --refresh   # populate deals first
    python3 dashboard.py                # then launch dashboard
    # → http://127.0.0.1:8054
"""

import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output
import dash_bootstrap_components as dbc

from deal_scraper import build_portfolio

DEALS_FILE  = Path("output") / "deals.json"
ALERTS_FILE = Path("output") / "alerts.json"

# ── Palette ───────────────────────────────────────────────────────────────────
BG     = "#0d1117"
CARD   = "#161b22"
BORDER = "#30363d"
GREEN  = "#3fb950"
RED    = "#f85149"
BLUE   = "#58a6ff"
AMBER  = "#d29922"
GREY   = "#8b949e"
WHITE  = "#e6edf3"
PURPLE = "#bc8cff"
FONT   = "Inter, sans-serif"

BASE_LAYOUT = dict(
    paper_bgcolor=BG, plot_bgcolor=CARD,
    font=dict(family=FONT, color=WHITE, size=11),
    margin=dict(l=50, r=20, t=40, b=40),
    xaxis=dict(gridcolor=BORDER, linecolor=BORDER, zerolinecolor=BORDER),
    yaxis=dict(gridcolor=BORDER, linecolor=BORDER, zerolinecolor=BORDER),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=BORDER),
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_deals() -> list[dict]:
    if not DEALS_FILE.exists():
        return []
    try:
        return json.loads(DEALS_FILE.read_text())
    except Exception:
        return []


def load_alerts() -> dict:
    if not ALERTS_FILE.exists():
        return {}
    try:
        return json.loads(ALERTS_FILE.read_text())
    except Exception:
        return {}


_ACTION_STYLE = {
    "BUY":   (GREEN,  "🟢"),
    "SELL":  (RED,    "🔴"),
    "WATCH": (AMBER,  "🟡"),
    "HOLD":  (GREY,   "⚪"),
}


def build_signals_section(alerts: dict):
    """Render the actionable BUY/SELL/WATCH/HOLD signal feed."""
    if not alerts:
        return html.P("Run `python3 signals.py` to generate buy/sell alerts.",
                      style={"color": GREY, "fontStyle": "italic"})

    summary = dbc.Row([
        kpi("🟢 Buy",   str(alerts.get("n_buy", 0)),   GREEN),
        kpi("🔴 Sell",  str(alerts.get("n_sell", 0)),  RED),
        kpi("🟡 Watch", str(alerts.get("n_watch", 0)), AMBER),
        kpi("⚪ Hold",  str(alerts.get("n_hold", 0)),  GREY),
        kpi("Open Positions", str(alerts.get("n_open_positions", 0)), WHITE),
    ], className="mb-3")

    items = alerts.get("alerts", [])
    if not items:
        body = html.P(
            f"Scanned {alerts.get('n_deals_scanned', 0)} deals "
            f"({alerts.get('n_active', 0)} active, {alerts.get('n_positive_ev', 0)} positive-EV) — "
            "no deal clears the entry filters and no position is open. "
            "Current spreads are too tight to beat break risk → stay flat.",
            style={"color": GREY, "fontStyle": "italic", "padding": "8px 4px"})
        return html.Div([summary, body])

    rows = []
    for a in items:
        color, icon = _ACTION_STYLE.get(a["action"], (WHITE, "•"))
        extra = ""
        if a["action"] == "BUY" and a.get("notional") is not None:
            extra = f"size {a.get('size_pct', 0):.0f}%  (${a['notional']:,.0f})"
        elif a["action"] == "SELL" and a.get("pnl_pct") is not None:
            pnl_c = GREEN if a["pnl_pct"] >= 0 else RED
            extra = html.Span(f"P&L {a['pnl_pct']:+.1f}%", style={"color": pnl_c, "fontWeight": 700})
        rows.append(html.Tr([
            html.Td(f"{icon} {a['action']}", style={"color": color, "fontWeight": 700, "padding": "5px 10px"}),
            html.Td(a.get("ticker", ""), style={"fontWeight": 700, "color": WHITE, "padding": "5px 10px"}),
            html.Td(a.get("target_name", "")[:30], style={"color": GREY, "fontSize": "0.8rem", "padding": "5px 10px"}),
            html.Td(a.get("reason", ""), style={"color": WHITE, "fontSize": "0.82rem", "padding": "5px 10px"}),
            html.Td(extra, style={"padding": "5px 10px", "whiteSpace": "nowrap"}),
        ]))

    table = dbc.Table(
        [html.Thead(html.Tr([html.Th(h, style={"color": GREY, "fontSize": "0.72rem", "padding": "5px 10px"})
                             for h in ["Signal", "Ticker", "Target", "Reason", ""]])),
         html.Tbody(rows)],
        bordered=False, hover=True, size="sm",
        style={"color": WHITE, "marginBottom": 0},
    )
    card = dbc.Card(dbc.CardBody(table, style={"padding": 8}),
                    style={"background": CARD, "border": f"1px solid {BORDER}"})
    return html.Div([summary, card])


def kpi(label: str, value: str, color: str = WHITE, subtitle: str = "") -> dbc.Col:
    body = [
        html.P(label, style={"fontSize": "0.68rem", "color": GREY,
                              "letterSpacing": "0.07em", "textTransform": "uppercase",
                              "marginBottom": 2}),
        html.H4(value, style={"color": color, "fontWeight": 700, "margin": 0}),
    ]
    if subtitle:
        body.append(html.P(subtitle, style={"fontSize": "0.7rem", "color": GREY,
                                             "margin": 0}))
    return dbc.Col(
        dbc.Card(dbc.CardBody(body),
                 style={"background": CARD, "border": f"1px solid {BORDER}",
                        "borderRadius": 8}),
        xs=6, sm=4, md=3, lg=2, className="mb-3",
    )


def risk_badge(flag: str) -> html.Span:
    colors = {
        "hostile":              RED,
        "antitrust_mentioned":  AMBER,
        "antitrust_sector":     AMBER,
        "financing_condition":  BLUE,
        "cfius_risk":           PURPLE,
        "regulatory_approval":  BLUE,
        "high_spread_deal_risk":RED,
    }
    c = colors.get(flag, GREY)
    label = flag.replace("_", " ").replace("antitrust mentioned", "antitrust")
    return html.Span(label, style={
        "background": f"{c}22", "color": c, "border": f"1px solid {c}44",
        "borderRadius": 4, "padding": "1px 6px", "fontSize": "0.68rem",
        "marginRight": 4, "display": "inline-block", "whiteSpace": "nowrap",
    })


def deal_row(d: dict) -> html.Tr:
    spread = d.get("spread_pct") or 0
    ev_ann = d.get("ev_annualized_pct") or 0
    p_cls  = d.get("p_close") or 0
    flags  = d.get("risk_flags", [])

    spread_color = GREEN if spread > 0 else RED
    ev_color     = GREEN if ev_ann > 3 else (AMBER if ev_ann > 0 else RED)
    p_color      = GREEN if p_cls > 0.88 else (AMBER if p_cls > 0.75 else RED)

    offer   = d.get("offer_price")
    current = d.get("current_price")

    return html.Tr([
        html.Td(html.Strong(d["ticker"], style={"color": BLUE}),
                style={"padding": "6px 10px"}),
        html.Td(d["target_name"][:28], style={"fontSize": "0.78rem", "padding": "6px 8px"}),
        html.Td(d.get("acquirer", "—")[:22], style={"fontSize": "0.75rem",
                                                      "color": GREY, "padding": "6px 8px"}),
        html.Td(d.get("deal_type", "—").replace("_", " "),
                style={"fontSize": "0.75rem", "padding": "6px 8px"}),
        html.Td(f"${offer:.2f}" if offer else "—",
                style={"textAlign": "right", "padding": "6px 10px"}),
        html.Td(f"${current:.2f}" if current else "—",
                style={"textAlign": "right", "padding": "6px 10px"}),
        html.Td(f"{spread:+.2f}%",
                style={"textAlign": "right", "color": spread_color,
                       "fontWeight": 600, "padding": "6px 10px"}),
        html.Td(f"{d.get('annualized_pct') or 0:.1f}%",
                style={"textAlign": "right", "color": spread_color, "padding": "6px 10px"}),
        html.Td(f"{p_cls:.0%}",
                style={"textAlign": "right", "color": p_color,
                       "fontWeight": 600, "padding": "6px 10px"}),
        html.Td(f"{ev_ann:+.1f}%",
                style={"textAlign": "right", "color": ev_color,
                       "fontWeight": 700, "padding": "6px 10px"}),
        html.Td(str(d.get("days_to_close_est", "—")),
                style={"textAlign": "right", "padding": "6px 10px"}),
        html.Td([risk_badge(f) for f in flags] if flags else html.Span("—", style={"color": GREEN}),
                style={"padding": "6px 8px"}),
        html.Td(d.get("file_date", "—"),
                style={"fontSize": "0.72rem", "color": GREY, "padding": "6px 8px"}),
    ], style={"borderBottom": f"1px solid {BORDER}"})


def empty_fig(msg="No data") -> go.Figure:
    fig = go.Figure(layout={**BASE_LAYOUT})
    fig.add_annotation(text=msg, xref="paper", yref="paper",
                       x=0.5, y=0.5, showarrow=False,
                       font=dict(color=GREY, size=13))
    return fig


# ── App layout ─────────────────────────────────────────────────────────────────

app = Dash(__name__, external_stylesheets=[dbc.themes.DARKLY],
           title="Merger Arb Scanner", suppress_callback_exceptions=True)

app.layout = dbc.Container(fluid=True,
    style={"backgroundColor": BG, "minHeight": "100vh", "padding": "24px"},
    children=[
        # Header
        dbc.Row([
            dbc.Col(html.H3("⚖️ Merger Arbitrage Scanner",
                            style={"color": WHITE, "fontWeight": 700})),
            dbc.Col(html.Small(id="ts-label", style={"color": GREY}),
                    width="auto", className="d-flex align-items-center"),
        ], className="mb-4"),

        # KPI strip
        dbc.Row(id="kpi-row", className="mb-3"),

        # ── Actionable signal feed (BUY / SELL / WATCH / HOLD) ──────────────
        dbc.Row([
            dbc.Col(html.H5("📍 Today's Signals — Buy / Sell Alerts",
                            style={"color": WHITE, "fontWeight": 700, "marginBottom": 12})),
        ]),
        dbc.Row([dbc.Col(html.Div(id="signals-section"))], className="mb-4"),
        html.Hr(style={"borderColor": BORDER, "margin": "8px 0 20px"}),

        # Charts row
        dbc.Row([
            dbc.Col(dcc.Graph(id="fig-ev-dist",  config={"displayModeBar": False}), md=4),
            dbc.Col(dcc.Graph(id="fig-spread",   config={"displayModeBar": False}), md=4),
            dbc.Col(dcc.Graph(id="fig-risk",     config={"displayModeBar": False}), md=4),
        ], className="mb-3"),

        # Portfolio summary
        dbc.Row([dbc.Col(html.Div(id="portfolio-section"))], className="mb-3"),

        # Deals table
        dbc.Row([dbc.Col(html.Div(id="deals-table"))], className="mb-3"),

        dcc.Interval(id="tick", interval=60_000, n_intervals=0),
    ],
)


# ── Callback ──────────────────────────────────────────────────────────────────

@app.callback(
    Output("kpi-row",          "children"),
    Output("signals-section",  "children"),
    Output("fig-ev-dist",      "figure"),
    Output("fig-spread",       "figure"),
    Output("fig-risk",         "figure"),
    Output("portfolio-section","children"),
    Output("deals-table",      "children"),
    Output("ts-label",         "children"),
    Input("tick",              "n_intervals"),
)
def refresh(_n):
    deals   = load_deals()
    signals = build_signals_section(load_alerts())
    ts      = f"Updated {datetime.now().strftime('%H:%M:%S')}"
    active  = [d for d in deals if d.get("status") == "active"]
    pos_ev  = [d for d in active if (d.get("ev_annualized_pct") or 0) > 0]

    if not deals:
        empty = html.P("Run deal_scraper.py to populate deals.",
                       style={"color": GREY, "fontStyle": "italic"})
        ef    = empty_fig()
        kpis  = [kpi("Status", "No data", AMBER)]
        return kpis, signals, ef, ef, ef, empty, empty, ts

    # ── KPIs ─────────────────────────────────────────────────────────────────
    avg_ev  = np.mean([d["ev_annualized_pct"] for d in pos_ev]) if pos_ev else 0
    avg_spr = np.mean([d["spread_pct"] for d in active]) if active else 0
    avg_p   = np.mean([d["p_close"] for d in active]) if active else 0

    kpis = dbc.Row([
        kpi("Filings Scanned",  str(len(deals)),           WHITE),
        kpi("Active Spreads",   str(len(active)),           BLUE),
        kpi("Positive EV",      str(len(pos_ev)),           GREEN),
        kpi("Avg Spread",       f"{avg_spr:.2f}%",          GREEN if avg_spr > 0 else RED),
        kpi("Avg p(close)",     f"{avg_p:.0%}",             GREEN if avg_p > 0.85 else AMBER),
        kpi("Avg EV Ann.",      f"{avg_ev:.1f}%",           GREEN if avg_ev > 2 else AMBER,
            subtitle="risk-adjusted"),
    ])

    # ── EV distribution ───────────────────────────────────────────────────────
    fig_ev = empty_fig("No active deals")
    if active:
        ev_vals = [d.get("ev_annualized_pct") or 0 for d in active]
        fig_ev  = go.Figure(layout={**BASE_LAYOUT,
                                    "title": {"text": "EV Annualised Distribution (active deals)"}})
        fig_ev.add_trace(go.Histogram(
            x=ev_vals, nbinsx=20,
            marker_color=[GREEN if v > 0 else RED for v in ev_vals],
            opacity=0.8, name="EV ann %",
        ))
        fig_ev.add_vline(x=0, line_color=WHITE, line_width=1, line_dash="dot")
        fig_ev.update_xaxes(title="EV Annualised (%)", ticksuffix="%")
        fig_ev.update_yaxes(title="# deals")

    # ── Spread vs p(close) scatter ────────────────────────────────────────────
    fig_spread = empty_fig("No active deals")
    if active:
        x_spr = [d.get("spread_pct") or 0 for d in active]
        y_p   = [(d.get("p_close") or 0) * 100 for d in active]
        ev_sz = [max(4, abs(d.get("ev_annualized_pct") or 0) * 2) for d in active]
        cols  = [GREEN if (d.get("ev_annualized_pct") or 0) > 0 else RED for d in active]
        ticks = [d["ticker"] for d in active]

        fig_spread = go.Figure(layout={**BASE_LAYOUT,
                                       "title": {"text": "Spread % vs p(close)  [size = |EV|]"}})
        fig_spread.add_trace(go.Scatter(
            x=x_spr, y=y_p, mode="markers+text",
            text=ticks, textposition="top center",
            marker=dict(color=cols, size=ev_sz, opacity=0.85,
                        line=dict(color=BORDER, width=1)),
            name="deals",
        ))
        fig_spread.update_xaxes(title="Gross Spread (%)", ticksuffix="%")
        fig_spread.update_yaxes(title="p(close) (%)", ticksuffix="%")
        fig_spread.add_hline(y=88, line_color=GREY, line_dash="dot", line_width=1,
                             annotation_text="base rate", annotation_position="right")

    # ── Risk flag breakdown ───────────────────────────────────────────────────
    fig_risk = empty_fig("No risk data")
    if active:
        all_flags = [f for d in active for f in d.get("risk_flags", [])]
        if all_flags:
            from collections import Counter
            counts = Counter(all_flags)
            labels = [k.replace("_", " ") for k in counts.keys()]
            vals   = list(counts.values())
            fig_risk = go.Figure(layout={**BASE_LAYOUT,
                                         "title": {"text": "Risk Flag Frequency"}})
            fig_risk.add_trace(go.Bar(
                x=vals, y=labels, orientation="h",
                marker_color=AMBER, opacity=0.8,
            ))
            fig_risk.update_xaxes(title="# deals")

    # ── Portfolio section ─────────────────────────────────────────────────────
    portfolio    = build_portfolio(deals)
    portfolio_div = build_portfolio_card(portfolio)

    # ── Deals table ───────────────────────────────────────────────────────────
    deals_div = build_deals_table(active, deals)

    return kpis, signals, fig_ev, fig_spread, fig_risk, portfolio_div, deals_div, ts


def build_portfolio_card(portfolio: dict) -> html.Div:
    if "error" in portfolio:
        return dbc.Card(
            dbc.CardBody(html.P("No investable deals right now — need positive EV + no hostile flag.",
                                style={"color": GREY, "fontStyle": "italic"})),
            style={"background": CARD, "border": f"1px solid {BORDER}"},
        )

    positions = portfolio.get("positions", [])
    rows = []
    for p in positions:
        ev_c  = GREEN if (p.get("ev_annualized_pct") or 0) > 3 else AMBER
        flags = ", ".join(p.get("risk_flags", [])) or "clean"
        rows.append(html.Tr([
            html.Td(html.Strong(p["ticker"], style={"color": BLUE}),
                    style={"padding": "5px 10px"}),
            html.Td(p["target"][:28],   style={"fontSize": "0.8rem", "padding": "5px 8px"}),
            html.Td(f"{p['shares']} sh",style={"padding": "5px 8px"}),
            html.Td(f"${p['notional']:,.0f}", style={"padding": "5px 8px"}),
            html.Td(f"{p.get('spread_pct') or 0:.2f}%",
                    style={"color": GREEN, "padding": "5px 8px"}),
            html.Td(f"{(p.get('p_close') or 0):.0%}",
                    style={"color": GREEN, "padding": "5px 8px"}),
            html.Td(f"{p.get('ev_annualized_pct') or 0:+.1f}%",
                    style={"color": ev_c, "fontWeight": 700, "padding": "5px 8px"}),
            html.Td(f"{p.get('days_to_close_est', '—')}d",
                    style={"color": GREY, "padding": "5px 8px"}),
            html.Td(flags[:40], style={"fontSize": "0.72rem", "color": GREY,
                                        "padding": "5px 8px"}),
        ], style={"borderBottom": f"1px solid {BORDER}"}))

    table = dbc.Table(
        [html.Thead(html.Tr([
            html.Th(h, style={"color": GREY, "fontSize": "0.72rem", "padding": "5px 10px"})
            for h in ["Ticker", "Target", "Shares", "Notional", "Spread", "p(close)",
                      "EV ann. ←", "Est. days", "Flags"]
        ])), html.Tbody(rows)],
        bordered=False, hover=True, size="sm",
        style={"color": WHITE, "fontSize": "0.82rem", "marginBottom": 0},
    )

    header_stats = [
        html.Span(f"{portfolio['n_positions']} positions", style={"color": WHITE, "marginRight": 16}),
        html.Span(f"Capital deployed: ${portfolio['capital_deployed']:,.0f}",
                  style={"color": GREY, "marginRight": 16}),
        html.Span(f"Avg gross spread: {portfolio['avg_gross_spread_pct']:.2f}%",
                  style={"color": GREEN, "marginRight": 16}),
        html.Span(f"Avg p(close): {portfolio['avg_p_close']:.0%}",
                  style={"color": GREEN, "marginRight": 16}),
        html.Span(f"Avg EV ann.: {portfolio['avg_ev_annualized_pct']:.1f}%",
                  style={"color": GREEN, "fontWeight": 700}),
    ]

    return dbc.Card([
        dbc.CardHeader(
            html.Div([
                html.Strong("📊 Recommended Portfolio", style={"color": WHITE, "marginRight": 20}),
                *header_stats,
            ]),
            style={"background": CARD, "borderColor": BORDER},
        ),
        dbc.CardBody(table, style={"padding": "0 8px 8px 8px"}),
    ], style={"background": CARD, "border": f"1px solid {BORDER}"})


def build_deals_table(active: list[dict], all_deals: list[dict]) -> html.Div:
    neg_ev  = [d for d in active if (d.get("ev_annualized_pct") or 0) <= 0]
    other   = [d for d in all_deals if d.get("status") not in ("active",)]
    no_px   = [d for d in other if d["status"] == "no_price_data"]
    broken  = [d for d in other if d["status"] in ("broken_or_bump", "trading_through")]

    col_headers = ["Ticker", "Target", "Acquirer", "Type", "Offer", "Price",
                   "Spread", "Ann%", "p(close)", "EV ann. ←", "Days", "Risk flags", "Filed"]

    def section(title: str, color: str, deals_list: list[dict]) -> html.Div:
        if not deals_list:
            return html.Div()
        return html.Div([
            html.H6(title, style={"color": color, "marginTop": 16, "marginBottom": 8,
                                   "fontWeight": 700}),
            dbc.Card(
                dbc.CardBody(
                    dbc.Table(
                        [html.Thead(html.Tr([
                            html.Th(h, style={"color": GREY, "fontSize": "0.7rem",
                                              "padding": "4px 8px"})
                            for h in col_headers
                        ])),
                         html.Tbody([deal_row(d) for d in deals_list])],
                        bordered=False, hover=True, size="sm",
                        style={"color": WHITE, "fontSize": "0.78rem", "marginBottom": 0},
                    ),
                    style={"padding": "0 8px 8px 8px"},
                ),
                style={"background": CARD, "border": f"1px solid {BORDER}"},
            ),
        ])

    pos_ev = [d for d in active if (d.get("ev_annualized_pct") or 0) > 0]

    return html.Div([
        section(f"✅ Positive EV — {len(pos_ev)} deals", GREEN, pos_ev),
        section(f"⚠️  Negative EV (wide spread, high risk) — {len(neg_ev)} deals", AMBER, neg_ev),
        html.Div([
            html.P(f"Already closed / delisted: {len(no_px)}  |  "
                   f"Broken / trading through: {len(broken)}",
                   style={"color": GREY, "fontSize": "0.78rem", "marginTop": 12}),
        ]),
    ])


if __name__ == "__main__":
    import os
    app.run(host="0.0.0.0", port=int(os.environ.get("DASH_PORT", 8054)), debug=False)
