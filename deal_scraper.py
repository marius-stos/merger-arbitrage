"""
Merger Arbitrage Deal Scraper
=============================
Scrapes SEC EDGAR for recent M&A filings (SC TO-T tender offers + DEFM14A merger proxies).
For each deal, computes:
  - Gross spread and annualised gross return
  - Probability of completion (p_close) based on risk factors
  - Expected value (EV) = p_close × spread + (1-p_close) × downside
  - EV-adjusted annualised return — the number that actually matters

Historical base rates (academic literature):
  - Cash deals complete ~92% of the time
  - Stock/mixed deals ~88%
  - Hostile bids ~70%
  - Deals with serious antitrust risk ~78%

Usage:
    python3 deal_scraper.py [--days 60] [--capital 100000] [--refresh]
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import requests
import yfinance as yf
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR    = Path("output")
DEALS_FILE    = OUTPUT_DIR / "deals.json"
CACHE_DIR     = OUTPUT_DIR / "merger_cache"
TICKER_MAP_F  = CACHE_DIR  / "cik_ticker_map.json"

HEADERS = {
    "User-Agent": "merger-arb-research research@example.com",
    "Accept-Encoding": "gzip, deflate",
}

EDGAR_SEARCH   = "https://efts.sec.gov/LATEST/search-index"
EDGAR_ARCHIVE  = "https://www.sec.gov/Archives/edgar/data"
TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"

# Days to close estimates by deal type + complexity
# Source: academic studies on M&A deal timelines (Schwert 2000, Mitchell & Pulvino 2001)
DAYS_EST = {
    "cash_tender":  75,    # Tender offers are fastest (no shareholder vote needed)
    "stock_merger": 160,   # Proxy vote required → longer
    "mixed":        130,
    "unknown":      110,
}

# Base probability of deal completion by type
# Source: SDC M&A database studies, ~1990-2023
P_BASE = {
    "cash_tender":  0.93,
    "stock_merger": 0.88,
    "mixed":        0.90,
    "unknown":      0.88,
}

# Risk flag probability penalties (each flag reduces p_close independently)
RISK_PENALTIES = {
    "hostile":              -0.15,
    "antitrust_mentioned":  -0.07,
    "antitrust_sector":     -0.05,
    "financing_condition":  -0.06,
    "cfius_risk":           -0.10,
    "high_spread_deal_risk":-0.08,  # market already pricing uncertainty
    "regulatory_approval":  -0.04,
}

# Average price drop back toward pre-announcement level on deal break
# Historically: target drops to ~85% of deal-price level after break
# i.e. if deal price is $40, market was at $38, breaks → falls to ~$30-32
# Conservative estimate: -22% from current (post-announcement) price
DOWNSIDE_ON_BREAK = -0.22


# ── EDGAR helpers ──────────────────────────────────────────────────────────────

def load_cik_ticker_map(force_refresh: bool = False) -> dict[str, str]:
    """Download CIK → ticker mapping from EDGAR (cached 7 days)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if TICKER_MAP_F.exists() and not force_refresh:
        age_days = (time.time() - TICKER_MAP_F.stat().st_mtime) / 86400
        if age_days < 7:
            return json.loads(TICKER_MAP_F.read_text())

    logger.info("Downloading CIK→ticker map from EDGAR…")
    resp = requests.get(TICKER_MAP_URL, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    raw     = resp.json()
    mapping = {str(v["cik_str"]): v["ticker"].upper() for v in raw.values()}
    TICKER_MAP_F.write_text(json.dumps(mapping))
    logger.info("  %d tickers cached", len(mapping))
    return mapping


def search_edgar_filings(forms: list[str], days_back: int = 60) -> list[dict]:
    """Full-text search EDGAR for recent filings. Returns raw hit list."""
    start_dt = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")
    end_dt   = datetime.now().strftime("%Y-%m-%d")
    hits_all = []

    for form in forms:
        params = {
            "forms":     form,
            "dateRange": "custom",
            "startdt":   start_dt,
            "enddt":     end_dt,
        }
        try:
            resp = requests.get(EDGAR_SEARCH, params=params, headers=HEADERS, timeout=20)
            resp.raise_for_status()
            hits = resp.json().get("hits", {}).get("hits", [])
            logger.info("  EDGAR %s: %d filings", form, len(hits))
            hits_all.extend(hits)
            time.sleep(0.3)
        except Exception as e:
            logger.warning("EDGAR search failed for %s: %s", form, e)

    return hits_all


def parse_hit(hit: dict) -> Optional[dict]:
    """Parse a raw EDGAR hit into a deal skeleton."""
    src       = hit.get("_source", {})
    adsh      = src.get("adsh", "")
    ciks      = src.get("ciks", [])
    names     = src.get("display_names", [])
    sics      = src.get("sics", [])
    file_date = src.get("file_date", "")
    form_type = src.get("form", "")

    if not adsh or not ciks:
        return None

    target_ticker = None
    target_name   = None
    target_cik    = None

    for i, name_str in enumerate(names):
        m = re.search(r'\(([A-Z]{1,5})\)', name_str)
        if m:
            target_ticker = m.group(1)
            target_name   = re.split(r'\s{2,}\(', name_str)[0].strip()
            target_cik    = ciks[i].lstrip("0") if i < len(ciks) else ciks[0].lstrip("0")
            break

    return {
        "adsh":        adsh,
        "cik":         target_cik or (ciks[0].lstrip("0") if ciks else ""),
        "all_ciks":    [c.lstrip("0") for c in ciks],
        "ticker":      target_ticker,
        "target_name": target_name or "Unknown",
        "sic":         sics[0] if sics else "",
        "form_type":   form_type,
        "file_date":   file_date,
    }


def fetch_filing_text(cik: str, adsh: str) -> str:
    """Download and strip HTML from a filing's primary document."""
    acc_clean = adsh.replace("-", "")
    index_url = f"{EDGAR_ARCHIVE}/{cik}/{acc_clean}/{adsh}-index.htm"
    try:
        resp = requests.get(index_url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        doc_match = re.search(
            r'href="(/Archives/edgar/data/[^"]+\.(?:htm|html|txt))"',
            resp.text, re.IGNORECASE
        )
        if not doc_match:
            return ""
        doc_url  = "https://www.sec.gov" + doc_match.group(1)
        doc_resp = requests.get(doc_url, headers=HEADERS, timeout=20)
        doc_resp.raise_for_status()
        text = re.sub(r"<[^>]+>", " ", doc_resp.text)
        text = re.sub(r"\s+", " ", text)
        return text[:60_000]
    except Exception as e:
        logger.debug("Filing text fetch failed CIK %s / %s: %s", cik, adsh, e)
        return ""


# ── Price & deal info extraction ───────────────────────────────────────────────

PRICE_PATTERNS = [
    r'\$\s*([\d,]+\.?\d*)\s+per\s+(?:common\s+)?share',
    r'consideration\s+of\s+\$\s*([\d,]+\.?\d*)',
    r'price\s+of\s+\$\s*([\d,]+\.?\d*)\s+per',
    r'([\d,]+\.?\d*)\s+per\s+share\s+in\s+cash',
    r'merger\s+consideration\s+of\s+\$\s*([\d,]+\.?\d*)',
    r'aggregate\s+(?:cash\s+)?consideration\s+of\s+\$\s*([\d,]+\.?\d*)',
    r'purchase\s+price\s+of\s+\$\s*([\d,]+\.?\d*)',
    r'offer\s+price\s+of\s+\$\s*([\d,]+\.?\d*)',
]

def extract_offer_price(text: str) -> Optional[float]:
    """Extract the per-share cash offer price (mode of all pattern matches)."""
    candidates = []
    for pat in PRICE_PATTERNS:
        for m in re.finditer(pat, text, re.IGNORECASE):
            try:
                val = float(m.group(1).replace(",", ""))
                if 1.0 < val < 2000.0:
                    candidates.append(round(val, 2))
            except ValueError:
                pass
    if not candidates:
        return None
    from collections import Counter
    return Counter(candidates).most_common(1)[0][0]


def detect_deal_type(text: str) -> str:
    text_l = text.lower()
    has_cash  = bool(re.search(r'\bcash\b', text_l))
    has_stock = bool(re.search(r'\bshares?\s+of\s+(?:common\s+)?stock\b', text_l))
    if has_cash and has_stock:
        return "mixed"
    if has_cash:
        return "cash_tender"
    if has_stock:
        return "stock_merger"
    return "unknown"


def extract_acquirer_name(text: str, target_name: str) -> str:
    patterns = [
        r'(?:by|from)\s+([A-Z][A-Za-z\s&,\.]+(?:Inc|Corp|LLC|Ltd|LP|PLC|SE|AG|NV)\.?)',
        r'([A-Z][A-Za-z\s&,\.]+(?:Inc|Corp|LLC|Ltd|LP|PLC|SE|AG|NV)\.?)\s+(?:intends|plans|proposes|has agreed)\s+to\s+acquire',
        r'acquisition\s+by\s+([A-Z][A-Za-z\s&,\.]+)',
    ]
    for pat in patterns:
        m = re.search(pat, text[:10_000])
        if m:
            name = m.group(1).strip()
            if len(name) > 3 and name.lower() != target_name.lower():
                return name[:60]
    return "Undisclosed"


# ── Risk scoring ───────────────────────────────────────────────────────────────

ANTITRUST_SECTORS = {"7372", "7371", "4813", "4812", "2830", "2836", "6021", "6022"}

def compute_risk_flags(text: str, sic: str = "") -> list[str]:
    flags = []
    text_l = text.lower()
    if sic in ANTITRUST_SECTORS:
        flags.append("antitrust_sector")
    if re.search(r'\b(doj|department of justice|ftc|federal trade|antitrust|competition authority)\b', text_l):
        flags.append("antitrust_mentioned")
    if re.search(r'\b(hostile|unsolicited|rejected|oppose|not in the best interest)\b', text_l):
        flags.append("hostile")
    if re.search(r'\b(financing\s+condition|debt\s+financing|committed\s+financing)\b', text_l):
        flags.append("financing_condition")
    if re.search(r'\b(cfius|national\s+security\s+review|chinese|china\s+regulat)\b', text_l):
        flags.append("cfius_risk")
    if re.search(r'\b(eu\s+commission|european\s+commission|regulatory\s+approval|government\s+approval)\b', text_l):
        flags.append("regulatory_approval")
    return flags


def compute_p_close(deal_type: str, risk_flags: list[str], spread_pct: float) -> float:
    """
    Estimate probability of deal completion.
    Base rate from academic literature, adjusted for risk factors.
    """
    p = P_BASE.get(deal_type, 0.88)
    for flag in risk_flags:
        p += RISK_PENALTIES.get(flag, 0)
    # Market-implied adjustment: very wide spreads signal low p_close
    if spread_pct > 15:
        p -= 0.12
    elif spread_pct > 10:
        p -= 0.06
    return round(max(0.35, min(0.97, p)), 3)


def compute_ev(spread_pct: float, p_close: float,
               downside_pct: float = DOWNSIDE_ON_BREAK) -> float:
    """
    Expected value of the trade.
    EV = p_close × spread + (1 - p_close) × downside
    All in % terms.
    """
    return round(p_close * spread_pct + (1 - p_close) * downside_pct * 100, 3)


# ── Market data enrichment ─────────────────────────────────────────────────────

def enrich_with_market_data(deal: dict) -> dict:
    """Fetch current price and compute all spread / EV metrics."""
    ticker = deal.get("ticker")
    offer  = deal.get("offer_price")

    if not ticker or not offer:
        deal.update({"current_price": None, "spread_pct": None,
                     "annualized_pct": None, "p_close": None,
                     "ev_pct": None, "ev_annualized_pct": None,
                     "status": "incomplete"})
        return deal

    try:
        hist = yf.Ticker(ticker).history(period="5d")
        if hist.empty:
            raise ValueError("no price data")
        current = round(float(hist["Close"].iloc[-1]), 2)
        if current <= 0:
            raise ValueError("invalid price")

        deal["current_price"] = current
        spread_pct = (offer - current) / current * 100
        deal["spread_pct"] = round(spread_pct, 2)

        deal_type = deal.get("deal_type", "unknown")
        days_est  = DAYS_EST.get(deal_type, 110)
        deal["days_to_close_est"] = days_est

        # Gross annualised
        if spread_pct > 0:
            deal["annualized_pct"] = round(
                ((1 + spread_pct / 100) ** (365 / days_est) - 1) * 100, 2)
        else:
            deal["annualized_pct"] = round(spread_pct * 365 / days_est, 2)

        # Risk-adjusted metrics
        if spread_pct > 15:
            deal["risk_flags"].append("high_spread_deal_risk")

        p_close   = compute_p_close(deal_type, deal["risk_flags"], spread_pct)
        ev_pct    = compute_ev(spread_pct, p_close)
        deal["p_close"]  = p_close

        deal["ev_pct"] = ev_pct
        if ev_pct > 0:
            deal["ev_annualized_pct"] = round(
                ((1 + ev_pct / 100) ** (365 / days_est) - 1) * 100, 2)
        else:
            deal["ev_annualized_pct"] = round(ev_pct * 365 / days_est, 2)

        # Status
        if spread_pct < -3:
            deal["status"] = "broken_or_bump"
        elif spread_pct < 0:
            deal["status"] = "trading_through"   # market expects bump
        elif spread_pct < 20:
            deal["status"] = "active"            # EV may be positive or negative
        else:
            deal["status"] = "wide_spread_risk"

    except Exception as e:
        logger.debug("Price fetch failed for %s: %s", ticker, e)
        deal.update({"current_price": None, "spread_pct": None,
                     "annualized_pct": None, "p_close": None,
                     "ev_pct": None, "ev_annualized_pct": None,
                     "status": "no_price_data"})
    return deal


# ── Main pipeline ──────────────────────────────────────────────────────────────

def scrape_deals(days_back: int = 60, force_refresh: bool = False) -> list[dict]:
    """Full pipeline: EDGAR → parse → enrich → EV metrics. Cached 6 hours."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if DEALS_FILE.exists() and not force_refresh:
        age_h = (time.time() - DEALS_FILE.stat().st_mtime) / 3600
        if age_h < 6:
            logger.info("Using cached deals (%.1f h old)", age_h)
            return json.loads(DEALS_FILE.read_text())

    cik_ticker = load_cik_ticker_map()
    raw_hits   = search_edgar_filings(["SC TO-T", "DEFM14A"], days_back=days_back)

    deals        = []
    seen_tickers = set()

    for hit in raw_hits:
        skeleton = parse_hit(hit)
        if not skeleton:
            continue

        ticker = skeleton.get("ticker")
        if not ticker:
            for cik_try in skeleton["all_ciks"]:
                t = cik_ticker.get(cik_try)
                if t:
                    ticker = t
                    skeleton["ticker"] = t
                    break

        if not ticker or ticker in seen_tickers:
            continue
        seen_tickers.add(ticker)

        logger.info("  %s (%s) — %s", skeleton["target_name"], ticker, skeleton["file_date"])

        text = fetch_filing_text(skeleton["cik"], skeleton["adsh"])
        time.sleep(0.25)

        offer_price = extract_offer_price(text)
        deal_type   = detect_deal_type(text) if text else "unknown"
        acquirer    = extract_acquirer_name(text, skeleton["target_name"]) if text else "Undisclosed"
        risk_flags  = compute_risk_flags(text, sic=skeleton["sic"])

        deal = {
            "ticker":       ticker,
            "target_name":  skeleton["target_name"],
            "acquirer":     acquirer,
            "cik":          skeleton["cik"],
            "form_type":    skeleton["form_type"],
            "file_date":    skeleton["file_date"],
            "offer_price":  offer_price,
            "deal_type":    deal_type,
            "risk_flags":   risk_flags,
            "sic":          skeleton["sic"],
        }
        deal = enrich_with_market_data(deal)
        deals.append(deal)
        time.sleep(0.1)

    # Sort: active positive-EV deals first, then by EV descending
    def sort_key(d):
        if d.get("status") == "active":
            return (0, -(d.get("ev_annualized_pct") or -99))
        return (1, 0)

    deals.sort(key=sort_key)
    DEALS_FILE.write_text(json.dumps(deals, indent=2, default=str))
    logger.info("Saved %d deals → %s", len(deals), DEALS_FILE)
    return deals


# ── Portfolio construction ─────────────────────────────────────────────────────

def build_portfolio(deals: list[dict], capital: float = 100_000,
                    max_weight: float = 0.08) -> dict:
    """
    Select investable deals and compute position sizes.
    Only includes deals with positive EV and no hostile flag.
    """
    investable = [
        d for d in deals
        if d.get("status") == "active"
        and (d.get("ev_annualized_pct") or 0) > 0
        and "hostile" not in d.get("risk_flags", [])
        and d.get("offer_price") is not None
    ]

    if not investable:
        return {"error": "no investable deals", "positions": []}

    n       = min(len(investable), int(1 / max_weight))
    sel     = investable[:n]
    weight  = min(1 / len(sel), max_weight)
    notional = capital * weight

    positions = []
    for d in sel:
        # Shares to buy
        shares = int(notional / d["current_price"]) if d.get("current_price") else 0
        positions.append({
            "ticker":           d["ticker"],
            "target":           d["target_name"][:35],
            "acquirer":         d.get("acquirer", "")[:30],
            "notional":         round(notional, 0),
            "shares":           shares,
            "weight_pct":       round(weight * 100, 1),
            "offer_price":      d.get("offer_price"),
            "current_price":    d.get("current_price"),
            "spread_pct":       d.get("spread_pct"),
            "annualized_pct":   d.get("annualized_pct"),
            "p_close":          d.get("p_close"),
            "ev_pct":           d.get("ev_pct"),
            "ev_annualized_pct":d.get("ev_annualized_pct"),
            "days_to_close_est":d.get("days_to_close_est"),
            "deal_type":        d.get("deal_type"),
            "risk_flags":       d.get("risk_flags", []),
            "file_date":        d.get("file_date"),
        })

    avg_ev_ann  = np.mean([p["ev_annualized_pct"] for p in positions])
    avg_spread  = np.mean([p["spread_pct"] for p in positions])
    avg_p_close = np.mean([p["p_close"] for p in positions])

    return {
        "n_positions":         len(positions),
        "capital_deployed":    round(notional * len(positions), 0),
        "cash_residual":       round(capital - notional * len(positions), 0),
        "weight_per_deal_pct": round(weight * 100, 1),
        "avg_gross_spread_pct": round(avg_spread, 2),
        "avg_p_close":         round(avg_p_close, 3),
        "avg_ev_annualized_pct": round(avg_ev_ann, 2),
        "capital":             capital,
        "as_of":               datetime.now().strftime("%Y-%m-%d %H:%M"),
        "positions":           positions,
    }


# ── Pretty printer ─────────────────────────────────────────────────────────────

def print_deals(deals: list[dict]) -> None:
    active   = [d for d in deals if d.get("status") == "active"]
    pos_ev   = [d for d in active if (d.get("ev_annualized_pct") or 0) > 0]
    other    = [d for d in deals if d.get("status") != "active"]

    print(f"\n{'='*100}")
    print(f"  MERGER ARBITRAGE SCANNER  —  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"  {len(deals)} filings scanned  |  {len(active)} active spreads  |  "
          f"{len(pos_ev)} positive-EV deals")
    print(f"{'='*100}\n")

    if active:
        print(f"  {'Ticker':<7} {'Target':<28} {'Acquirer':<22} "
              f"{'Offer':>7} {'Px':>7} {'Sprd%':>6} {'Ann%':>7} "
              f"{'p(close)':>9} {'EV%':>6} {'EVann%':>8} "
              f"{'Days':>5}  Flags")
        print(f"  {'-'*130}")
        for d in active:
            ev_ann  = d.get("ev_annualized_pct") or 0
            ev_col  = "✅" if ev_ann > 3 else ("⚠️ " if ev_ann > 0 else "❌")
            flags   = ",".join(d.get("risk_flags", [])) or "—"
            print(
                f"  {d['ticker']:<7} {d['target_name'][:27]:<28} "
                f"{d.get('acquirer','?')[:21]:<22} "
                f"${d.get('offer_price') or 0:>6.2f} "
                f"${d.get('current_price') or 0:>6.2f} "
                f"{d.get('spread_pct') or 0:>5.1f}% "
                f"{d.get('annualized_pct') or 0:>6.1f}% "
                f"{d.get('p_close') or 0:>8.0%} "
                f"{d.get('ev_pct') or 0:>5.1f}% "
                f"{ev_ann:>7.1f}% {ev_col} "
                f"{d.get('days_to_close_est') or 0:>4}d  "
                f"{flags[:35]}"
            )

    if other:
        no_price = [d for d in other if d["status"] == "no_price_data"]
        broken   = [d for d in other if d["status"] == "broken_or_bump"]
        print(f"\n  Already closed / no price: {len(no_price)}  |  "
              f"Broken / trading through: {len(broken)}")
    print()


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Merger arb deal scanner + portfolio builder")
    parser.add_argument("--days",    type=int,   default=60)
    parser.add_argument("--capital", type=float, default=100_000)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    deals = scrape_deals(days_back=args.days, force_refresh=args.refresh)
    print_deals(deals)

    portfolio = build_portfolio(deals, capital=args.capital)
    if "error" not in portfolio:
        print(f"\n{'='*70}")
        print(f"  PORTFOLIO  —  ${portfolio['capital']:,.0f} capital")
        print(f"{'='*70}")
        print(f"  Positions        : {portfolio['n_positions']}")
        print(f"  Capital deployed : ${portfolio['capital_deployed']:,.0f}  "
              f"(cash residual ${portfolio['cash_residual']:,.0f})")
        print(f"  Weight / deal    : {portfolio['weight_per_deal_pct']}%")
        print(f"  Avg gross spread : {portfolio['avg_gross_spread_pct']:.2f}%")
        print(f"  Avg p(close)     : {portfolio['avg_p_close']:.0%}")
        print(f"  Avg EV ann.      : {portfolio['avg_ev_annualized_pct']:.1f}%  ← risk-adjusted")
        print(f"\n  {'Ticker':<8} {'Shares':>6} {'Notional':>10} "
              f"{'Sprd':>6} {'p(cls)':>7} {'EV ann':>8}  Flags")
        print(f"  {'-'*65}")
        for p in portfolio["positions"]:
            flags = ",".join(p["risk_flags"]) or "clean"
            print(f"  {p['ticker']:<8} {p['shares']:>6} "
                  f"${p['notional']:>9,.0f} "
                  f"{p['spread_pct']:>5.1f}% "
                  f"{p['p_close']:>6.0%} "
                  f"{p['ev_annualized_pct']:>7.1f}%  [{flags}]")
        print()
