"""
Merger-Arbitrage Signal Engine
==============================
Turns the passive deal scanner into an actionable alert system.

On each run it compares today's deal snapshot against the positions it is
already tracking and emits one of four signals per name:

    🟢 BUY     — a new, positive-EV deal that clears the entry filters
    🔴 SELL    — an open position that hit an exit rule (with the reason)
    🟡 WATCH   — an open position whose risk is rising but not yet a sell
    ⚪ HOLD    — an open position still on track

The tracked book is a paper portfolio persisted in output/positions.json, so
running this periodically (e.g. daily via cron) gives a running "buy this one
now / sell that one now" feed — exactly like a discretionary arb desk's
morning checklist, but rules-based.

Usage:
    python3 signals.py                 # use cached deals.json
    python3 signals.py --refresh       # re-scrape EDGAR first
    python3 signals.py --capital 50000 # size BUY alerts to a 50k book
    python3 signals.py --reset         # clear the tracked paper book
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from deal_scraper import (
    scrape_deals, DEALS_FILE, OUTPUT_DIR, DOWNSIDE_ON_BREAK,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

POSITIONS_FILE = OUTPUT_DIR / "positions.json"
ALERTS_FILE    = OUTPUT_DIR / "alerts.json"

# ── Entry filters (all must pass to BUY) ──────────────────────────────────────
MIN_EV_ENTRY      = 1.0    # expected value (%) must clear this margin
MIN_PCLOSE_ENTRY  = 0.80   # minimum modelled probability the deal closes
MIN_SPREAD_ENTRY  = 1.0    # need a real premium to capture
MAX_SPREAD_ENTRY  = 12.0   # wider than this = market already pricing a break
MIN_EV_ANN_ENTRY  = 8.0    # annualised EV floor (%) — capital-efficiency hurdle
MAX_PER_DEAL_PCT  = 8.0    # position cap, % of capital

# ── Exit rules (checked in priority order on open positions) ──────────────────
TAKE_PROFIT_SPREAD = 0.5   # spread compressed below this → deal closing, collect
SPREAD_WIDEN_STOP  = 5.0   # spread rose this many pp above entry → cut the loss
MIN_PCLOSE_HOLD    = 0.70  # p_close fell below this → thesis weakening, exit
TIME_STOP_BUFFER   = 60    # held this many days past est. close → deal dragging
WATCH_WIDEN_PP     = 2.0   # spread up this many pp (but < stop) → WATCH, not sell


# ── Persistence ───────────────────────────────────────────────────────────────

def load_positions() -> dict:
    if POSITIONS_FILE.exists():
        try:
            return json.loads(POSITIONS_FILE.read_text())
        except Exception:
            return {}
    return {}


def save_positions(positions: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    POSITIONS_FILE.write_text(json.dumps(positions, indent=2, default=str))


def _days_held(entry_date: str) -> int:
    try:
        return (datetime.now() - datetime.fromisoformat(entry_date)).days
    except Exception:
        return 0


# ── Entry / exit logic ────────────────────────────────────────────────────────

def passes_entry(deal: dict) -> bool:
    """True if a not-yet-held deal clears every entry filter."""
    if deal.get("status") != "active":
        return False
    if "hostile" in deal.get("risk_flags", []):
        return False
    ev      = deal.get("ev_pct")
    ev_ann  = deal.get("ev_annualized_pct")
    pclose  = deal.get("p_close")
    spread  = deal.get("spread_pct")
    if None in (ev, ev_ann, pclose, spread):
        return False
    return (
        ev     >= MIN_EV_ENTRY     and
        ev_ann >= MIN_EV_ANN_ENTRY and
        pclose >= MIN_PCLOSE_ENTRY and
        MIN_SPREAD_ENTRY <= spread <= MAX_SPREAD_ENTRY
    )


def check_exit(pos: dict, deal: Optional[dict]) -> Optional[tuple[str, str]]:
    """
    Return (reason_code, human_reason) if the open position should be SOLD,
    else None.  `deal` is today's matching deal, or None if it vanished.
    """
    # Deal disappeared from the EDGAR scan → almost always means it closed
    if deal is None:
        return ("SETTLED", "Deal no longer in EDGAR scan — likely closed; collect spread")

    spread = deal.get("spread_pct")
    pclose = deal.get("p_close")
    ev     = deal.get("ev_pct")
    status = deal.get("status")
    entry_spread = pos.get("entry_spread_pct", spread)

    # 1. Deal break — highest priority, cut immediately
    if status == "broken_or_bump":
        return ("DEAL_BREAK", "Price collapsed below offer — deal break risk, cut now")
    if spread is not None and entry_spread is not None and spread > entry_spread + SPREAD_WIDEN_STOP:
        return ("SPREAD_BLOWOUT",
                f"Spread widened {spread - entry_spread:+.1f}pp since entry — market pricing trouble")

    # 2. Risk spike
    new_flags = set(deal.get("risk_flags", [])) - set(pos.get("entry_risk_flags", []))
    if new_flags:
        return ("RISK_SPIKE", f"New risk flag(s): {', '.join(sorted(new_flags))} — reassess / exit")
    if pclose is not None and pclose < MIN_PCLOSE_HOLD:
        return ("PCLOSE_DROP", f"Close probability fell to {pclose:.0%} — thesis weakening")

    # 3. EV gone negative
    if ev is not None and ev < 0:
        return ("EV_NEGATIVE", "Expected value turned negative — edge gone")

    # 4. Target reached — spread captured, redeploy
    if spread is not None and spread < TAKE_PROFIT_SPREAD:
        return ("TARGET_REACHED", f"Spread compressed to {spread:.1f}% — deal closing, take profit")

    # 5. Time stop
    held = _days_held(pos.get("entry_date", ""))
    est  = pos.get("days_to_close_est", 110)
    if held > est + TIME_STOP_BUFFER:
        return ("TIME_STOP", f"Held {held}d vs {est}d estimate — deal dragging, redeploy capital")

    return None


# ── Main engine ───────────────────────────────────────────────────────────────

def generate_signals(deals: list[dict], capital: float = 100_000) -> dict:
    positions = load_positions()
    by_ticker = {d["ticker"]: d for d in deals if d.get("ticker")}

    alerts: list[dict] = []
    open_book = {t: p for t, p in positions.items() if p.get("status") == "OPEN"}

    # ── 1. Evaluate exits on currently held positions ────────────────────────
    for ticker, pos in open_book.items():
        deal = by_ticker.get(ticker)
        exit_sig = check_exit(pos, deal)
        if exit_sig:
            code, reason = exit_sig
            cur   = (deal or {}).get("current_price")
            entry = pos.get("entry_price")
            pnl   = round((cur - entry) / entry * 100, 2) if (cur and entry) else None
            # On a confirmed break we model the historical downside, not last tick
            if code == "DEAL_BREAK" and pnl is None:
                pnl = DOWNSIDE_ON_BREAK * 100
            urgency = "high" if code in ("DEAL_BREAK", "SPREAD_BLOWOUT", "RISK_SPIKE") else "medium"
            alerts.append({
                "action": "SELL", "code": code, "ticker": ticker,
                "target_name": pos.get("target_name", ""),
                "acquirer": pos.get("acquirer", ""),
                "reason": reason, "pnl_pct": pnl,
                "current_price": cur, "offer_price": pos.get("offer_price"),
                "entry_date": pos.get("entry_date"), "urgency": urgency,
            })
            positions[ticker]["status"] = "CLOSED"
            positions[ticker]["exit_date"] = datetime.now().date().isoformat()
            positions[ticker]["exit_reason"] = code
            positions[ticker]["realized_pnl_pct"] = pnl
        else:
            deal = by_ticker[ticker]
            spread = deal.get("spread_pct")
            entry_spread = pos.get("entry_spread_pct", spread)
            widening = (spread is not None and entry_spread is not None
                        and spread > entry_spread + WATCH_WIDEN_PP)
            alerts.append({
                "action": "WATCH" if widening else "HOLD",
                "code": "SPREAD_WIDENING" if widening else "ON_TRACK",
                "ticker": ticker, "target_name": pos.get("target_name", ""),
                "acquirer": pos.get("acquirer", ""),
                "reason": (f"Spread {spread:.1f}% vs {entry_spread:.1f}% at entry — monitor"
                           if widening else f"On track — spread {spread:.1f}%, p(close) {deal.get('p_close',0):.0%}"),
                "spread_pct": spread, "ev_pct": deal.get("ev_pct"),
                "p_close": deal.get("p_close"), "current_price": deal.get("current_price"),
                "offer_price": pos.get("offer_price"),
                "days_held": _days_held(pos.get("entry_date", "")),
                "urgency": "medium" if widening else "low",
            })

    # ── 2. Evaluate entries on new deals we don't hold ───────────────────────
    held_tickers = set(open_book.keys())
    n_open = len(held_tickers)
    size_pct = min(MAX_PER_DEAL_PCT, 100.0 / max(n_open + 1, 12))  # diversification-aware

    for ticker, deal in by_ticker.items():
        if ticker in positions and positions[ticker].get("status") == "OPEN":
            continue  # already held
        if ticker in positions and positions[ticker].get("status") == "CLOSED":
            continue  # already traded this deal — don't re-enter the same one
        if passes_entry(deal):
            notional = round(capital * size_pct / 100, 0)
            alerts.append({
                "action": "BUY", "code": "NEW_POSITIVE_EV", "ticker": ticker,
                "target_name": deal.get("target_name", ""),
                "acquirer": deal.get("acquirer", ""),
                "reason": (f"Active deal, +{deal['ev_pct']:.1f}% EV "
                           f"({deal.get('ev_annualized_pct',0):.0f}% ann.), "
                           f"p(close) {deal['p_close']:.0%}"),
                "spread_pct": deal.get("spread_pct"), "ev_pct": deal.get("ev_pct"),
                "ev_annualized_pct": deal.get("ev_annualized_pct"),
                "p_close": deal.get("p_close"), "current_price": deal.get("current_price"),
                "offer_price": deal.get("offer_price"),
                "size_pct": round(size_pct, 1), "notional": notional,
                "days_to_close_est": deal.get("days_to_close_est"),
                "urgency": "high",
            })
            # Open the paper position
            positions[ticker] = {
                "ticker": ticker, "target_name": deal.get("target_name", ""),
                "acquirer": deal.get("acquirer", ""),
                "entry_date": datetime.now().date().isoformat(),
                "entry_price": deal.get("current_price"),
                "offer_price": deal.get("offer_price"),
                "entry_spread_pct": deal.get("spread_pct"),
                "entry_ev_pct": deal.get("ev_pct"),
                "entry_pclose": deal.get("p_close"),
                "entry_risk_flags": deal.get("risk_flags", []),
                "days_to_close_est": deal.get("days_to_close_est", 110),
                "size_pct": round(size_pct, 1), "status": "OPEN",
            }

    save_positions(positions)

    # ── 3. Order alerts by urgency, build payload ────────────────────────────
    order = {"high": 0, "medium": 1, "low": 2}
    action_order = {"SELL": 0, "BUY": 1, "WATCH": 2, "HOLD": 3}
    alerts.sort(key=lambda a: (action_order.get(a["action"], 9), order.get(a["urgency"], 9)))

    n_active = sum(1 for d in deals if d.get("status") == "active")
    n_pos_ev = sum(1 for d in deals if (d.get("ev_pct") or -1) > 0)
    result = {
        "as_of": datetime.now().isoformat(timespec="seconds"),
        "n_buy":   sum(1 for a in alerts if a["action"] == "BUY"),
        "n_sell":  sum(1 for a in alerts if a["action"] == "SELL"),
        "n_watch": sum(1 for a in alerts if a["action"] == "WATCH"),
        "n_hold":  sum(1 for a in alerts if a["action"] == "HOLD"),
        "n_open_positions": sum(1 for p in positions.values() if p.get("status") == "OPEN"),
        "n_deals_scanned": len(deals),
        "n_active": n_active,
        "n_positive_ev": n_pos_ev,
        "alerts": alerts,
    }
    ALERTS_FILE.write_text(json.dumps(result, indent=2, default=str))
    return result


# ── Console report ────────────────────────────────────────────────────────────

ICON = {"BUY": "🟢", "SELL": "🔴", "WATCH": "🟡", "HOLD": "⚪"}

def print_report(result: dict) -> None:
    print("\n" + "=" * 72)
    print(f"  MERGER-ARB SIGNALS  —  {result['as_of']}")
    print(f"  {result['n_buy']} BUY   {result['n_sell']} SELL   "
          f"{result['n_watch']} WATCH   {result['n_hold']} HOLD   "
          f"({result['n_open_positions']} open positions)")
    print("=" * 72)
    if not result["alerts"]:
        if result.get("n_deals_scanned", 0) == 0:
            print("  No deals in scan. Run `python3 signals.py --refresh`.")
        else:
            print(f"  Scanned {result['n_deals_scanned']} deals "
                  f"({result['n_active']} active, {result['n_positive_ev']} positive-EV).")
            print("  No actionable signal: no held positions and no deal clears the")
            print(f"  entry filters (EV ≥ {MIN_EV_ENTRY:.0f}%, p(close) ≥ {MIN_PCLOSE_ENTRY:.0%}, "
                  f"spread {MIN_SPREAD_ENTRY:.0f}–{MAX_SPREAD_ENTRY:.0f}%).")
            print("  → Current market spreads are too tight to beat break risk. Stay flat.")
        return
    for a in result["alerts"]:
        icon = ICON.get(a["action"], "•")
        head = f"{icon} {a['action']:5s} {a['ticker']:6s} {a.get('target_name','')[:28]:28s}"
        extra = ""
        if a["action"] == "BUY":
            extra = f"size {a['size_pct']:.0f}% (${a['notional']:,.0f})"
        elif a["action"] == "SELL" and a.get("pnl_pct") is not None:
            extra = f"P&L {a['pnl_pct']:+.1f}%"
        print(f"{head}  {extra}")
        print(f"        ↳ {a['reason']}")
    print("=" * 72 + "\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description="Merger-arb buy/sell signal engine")
    ap.add_argument("--capital", type=float, default=100_000)
    ap.add_argument("--refresh", action="store_true", help="re-scrape EDGAR before signalling")
    ap.add_argument("--days",    type=int, default=60, help="EDGAR lookback window (with --refresh)")
    ap.add_argument("--reset",   action="store_true", help="clear the tracked paper book first")
    args = ap.parse_args()

    if args.reset and POSITIONS_FILE.exists():
        POSITIONS_FILE.unlink()
        logger.info("Paper book reset.")

    if args.refresh or not DEALS_FILE.exists():
        deals = scrape_deals(days_back=args.days)
    else:
        deals = json.loads(DEALS_FILE.read_text())

    result = generate_signals(deals, capital=args.capital)
    print_report(result)


if __name__ == "__main__":
    main()
