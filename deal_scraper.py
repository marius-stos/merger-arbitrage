"""
Merger Arbitrage Deal Scraper
=============================
Scrapes SEC EDGAR for recent M&A filings (SC TO-T tender offers + DEFM14A merger proxies),
extracts offer price, maps to ticker, fetches live market price and computes spread metrics.

Usage:
    python3 deal_scraper.py [--days 60] [--output output/deals.json]

Output JSON: list of deals with keys:
    ticker, target_name, acquirer, form_type, file_date,
    offer_price, current_price, spread_pct, annualized_pct,
    days_to_close_est, deal_type, risk_flags, status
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

OUTPUT_DIR   = Path("output")
DEALS_FILE   = OUTPUT_DIR / "deals.json"
CACHE_DIR    = OUTPUT_DIR / "merger_cache"
TICKER_MAP_F = CACHE_DIR  / "cik_ticker_map.json"

HEADERS = {
    "User-Agent": "merger-arb-research research@example.com",
    "Accept-Encoding": "gzip, deflate",
}

EDGAR_SEARCH  = "https://efts.sec.gov/LATEST/search-index"
EDGAR_ARCHIVE = "https://www.sec.gov/Archives/edgar/data"
TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"

# Typical days to close by deal type (for annualisation)
DAYS_EST = {
    "cash_tender":  90,
    "stock_merger": 180,
    "mixed":        150,
    "unknown":      120,
}


# ── EDGAR helpers ──────────────────────────────────────────────────────────────

def load_cik_ticker_map(force_refresh: bool = False) -> dict[str, str]:
    """
    Download CIK → ticker mapping from EDGAR (cached locally).
    Returns {cik_str: ticker}.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if TICKER_MAP_F.exists() and not force_refresh:
        age_days = (time.time() - TICKER_MAP_F.stat().st_mtime) / 86400
        if age_days < 7:
            return json.loads(TICKER_MAP_F.read_text())

    logger.info("Downloading CIK→ticker map from EDGAR…")
    resp = requests.get(TICKER_MAP_URL, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    raw = resp.json()   # {idx: {cik_str, ticker, title}}
    mapping = {str(v["cik_str"]): v["ticker"].upper() for v in raw.values()}
    TICKER_MAP_F.write_text(json.dumps(mapping))
    logger.info("  %d tickers cached", len(mapping))
    return mapping


def search_edgar_filings(forms: list[str], days_back: int = 60) -> list[dict]:
    """
    Full-text search EDGAR for recent filings of given form types.
    Returns list of raw hit dicts from EDGAR search API.
    """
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
            data = resp.json()
            hits = data.get("hits", {}).get("hits", [])
            logger.info("  EDGAR %s: %d filings found", form, len(hits))
            hits_all.extend(hits)
            time.sleep(0.3)
        except Exception as e:
            logger.warning("EDGAR search failed for %s: %s", form, e)

    return hits_all


def parse_hit(hit: dict) -> Optional[dict]:
    """
    Parse a raw EDGAR search hit into a structured deal skeleton.
    Returns None if insufficient data.
    """
    src   = hit.get("_source", {})
    adsh  = src.get("adsh", "")            # accession: "0001493152-26-025398"
    ciks  = src.get("ciks", [])
    names = src.get("display_names", [])
    sics  = src.get("sics", [])
    file_date = src.get("file_date", "")
    form_type = src.get("form", "")

    if not adsh or not ciks:
        return None

    # Extract ticker + name from display_names
    # Format: "DESTINATION XL GROUP, INC.  (DXLG)  (CIK 0000813298)"
    target_ticker = None
    target_name   = None
    target_cik    = None

    for i, name_str in enumerate(names):
        # Look for (TICKER) pattern — must be 1-5 uppercase letters
        m = re.search(r'\(([A-Z]{1,5})\)', name_str)
        if m:
            target_ticker = m.group(1)
            # Clean company name: everything before the first  (
            target_name = re.split(r'\s{2,}\(', name_str)[0].strip()
            # Get matching CIK
            if i < len(ciks):
                target_cik = ciks[i].lstrip("0")
            else:
                target_cik = ciks[0].lstrip("0")
            break

    if not target_ticker:
        # Fallback: use first CIK for ticker lookup (done later)
        target_cik = ciks[0].lstrip("0") if ciks else None
        target_name = names[0] if names else "Unknown"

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
    """
    Download the primary document text for a filing.
    adsh format: "0001493152-26-025398"
    Returns plain text (first 60k chars).
    """
    acc_clean = adsh.replace("-", "")          # "000149315226025398"
    index_url = f"{EDGAR_ARCHIVE}/{cik}/{acc_clean}/{adsh}-index.htm"
    try:
        resp = requests.get(index_url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        # Find primary document (.htm / .html / .txt)
        doc_match = re.search(
            r'href="(/Archives/edgar/data/[^"]+\.(?:htm|html|txt))"',
            resp.text, re.IGNORECASE
        )
        if not doc_match:
            # Try JSON index
            json_url = f"https://data.sec.gov/submissions/CIK{cik.zfill(10)}.json"
            return ""
        doc_url  = "https://www.sec.gov" + doc_match.group(1)
        doc_resp = requests.get(doc_url, headers=HEADERS, timeout=20)
        doc_resp.raise_for_status()
        text = re.sub(r"<[^>]+>", " ", doc_resp.text)
        text = re.sub(r"\s+", " ", text)
        return text[:60_000]
    except Exception as e:
        logger.debug("Could not fetch filing text for CIK %s / %s: %s", cik, adsh, e)
        return ""


# ── Price extraction ───────────────────────────────────────────────────────────

PRICE_PATTERNS = [
    # "$95.00 per share"
    r'\$\s*([\d,]+\.?\d*)\s+per\s+(?:common\s+)?share',
    # "consideration of $95.00"
    r'consideration\s+of\s+\$\s*([\d,]+\.?\d*)',
    # "price of $95.00 per share"
    r'price\s+of\s+\$\s*([\d,]+\.?\d*)\s+per',
    # "95.00 per share in cash"
    r'([\d,]+\.?\d*)\s+per\s+share\s+in\s+cash',
    # "merger consideration of $95.00"
    r'merger\s+consideration\s+of\s+\$\s*([\d,]+\.?\d*)',
    # "aggregate consideration of $X per share"
    r'aggregate\s+(?:cash\s+)?consideration\s+of\s+\$\s*([\d,]+\.?\d*)',
    # "purchase price of $95.00"
    r'purchase\s+price\s+of\s+\$\s*([\d,]+\.?\d*)',
    # "offer price of $95.00"
    r'offer\s+price\s+of\s+\$\s*([\d,]+\.?\d*)',
]

def extract_offer_price(text: str) -> Optional[float]:
    """
    Extract the per-share cash offer price from filing text.
    Returns the most frequently matched reasonable price, or None.
    """
    candidates = []
    for pat in PRICE_PATTERNS:
        for m in re.finditer(pat, text, re.IGNORECASE):
            try:
                val = float(m.group(1).replace(",", ""))
                if 1.0 < val < 2000.0:   # sanity range
                    candidates.append(val)
            except ValueError:
                pass

    if not candidates:
        return None

    # Return the most common price (mode)
    from collections import Counter
    rounded = [round(v, 2) for v in candidates]
    most_common = Counter(rounded).most_common(1)[0][0]
    return most_common


def detect_deal_type(text: str) -> str:
    """Classify deal as cash_tender / stock_merger / mixed / unknown."""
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
    """Best-effort acquirer name extraction."""
    patterns = [
        r'(?:by|from)\s+([A-Z][A-Za-z\s&,\.]+(?:Inc|Corp|LLC|Ltd|LP|PLC|SE|AG|NV)\.?)',
        r'([A-Z][A-Za-z\s&,\.]+(?:Inc|Corp|LLC|Ltd|LP|PLC|SE|AG|NV)\.?)\s+(?:intends|plans|proposes|has agreed)\s+to\s+acquire',
        r'acquisition\s+of\s+' + re.escape(target_name[:15]) + r'.{0,30}by\s+([A-Z][A-Za-z\s&,\.]+)',
    ]
    for pat in patterns:
        m = re.search(pat, text[:10_000])
        if m:
            name = m.group(1).strip()
            if len(name) > 3 and name.lower() != target_name.lower():
                return name[:60]
    return "Unknown Acquirer"


# ── Risk flags ─────────────────────────────────────────────────────────────────

ANTITRUST_SECTORS = {
    "7372", "7371", "4813", "4812",  # Software, telecom
    "2830", "2836",                   # Pharma
    "6021", "6022",                   # Banks
}

def compute_risk_flags(text: str, sic: str = "", spread_pct: float = 0.0) -> list[str]:
    """Return list of risk flag strings."""
    flags = []
    text_l = text.lower()

    if sic in ANTITRUST_SECTORS:
        flags.append("antitrust_sector")
    if re.search(r'\b(doj|department of justice|ftc|federal trade|antitrust|competition)\b', text_l):
        flags.append("antitrust_mentioned")
    if re.search(r'\b(hostile|unsolicited|rejected|oppose|not in the best interest)\b', text_l):
        flags.append("hostile")
    if re.search(r'\b(financing\s+condition|debt\s+financing|committed\s+financing)\b', text_l):
        flags.append("financing_condition")
    if re.search(r'\b(chinese|china|cfius|national\s+security\s+review)\b', text_l):
        flags.append("cfius_risk")
    if re.search(r'\b(regulatory\s+approval|government\s+approval|eu\s+commission)\b', text_l):
        flags.append("regulatory_approval")
    if spread_pct > 12.0:
        flags.append("high_spread_deal_risk")

    return flags


# ── Market data enrichment ─────────────────────────────────────────────────────

def enrich_with_market_data(deal: dict) -> dict:
    """Fetch current price and compute spread metrics."""
    ticker = deal.get("ticker")
    offer  = deal.get("offer_price")

    if not ticker or not offer:
        deal["current_price"]    = None
        deal["spread_pct"]       = None
        deal["annualized_pct"]   = None
        deal["status"]           = "incomplete"
        return deal

    try:
        info = yf.Ticker(ticker)
        hist = info.history(period="5d")
        if hist.empty:
            raise ValueError("No price data")
        current = float(hist["Close"].iloc[-1])
        deal["current_price"] = round(current, 2)

        if current <= 0:
            raise ValueError("Invalid price")

        spread = (offer - current) / current * 100
        deal["spread_pct"] = round(spread, 2)

        days_est = DAYS_EST.get(deal.get("deal_type", "unknown"), 120)
        deal["days_to_close_est"] = days_est
        if spread > 0:
            annualised = (1 + spread / 100) ** (365 / days_est) - 1
            deal["annualized_pct"] = round(annualised * 100, 2)
        else:
            deal["annualized_pct"] = round(spread * 365 / days_est, 2)

        # Status logic
        if spread < -3:
            deal["status"] = "broken_or_bump_expected"
        elif spread < 0:
            deal["status"] = "trading_through"  # market expects sweetened bid
        elif spread < 15:
            deal["status"] = "active"
        else:
            deal["status"] = "wide_spread_risk"

    except Exception as e:
        logger.debug("Price fetch failed for %s: %s", ticker, e)
        deal["current_price"]  = None
        deal["spread_pct"]     = None
        deal["annualized_pct"] = None
        deal["status"]         = "no_price_data"

    return deal


# ── Main pipeline ──────────────────────────────────────────────────────────────

def scrape_deals(days_back: int = 60, force_refresh: bool = False) -> list[dict]:
    """
    Full pipeline: EDGAR search → filing parse → price enrich → risk flags.
    Returns list of deal dicts, sorted by annualized return descending.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Check cache (re-use if < 6 hours old)
    if DEALS_FILE.exists() and not force_refresh:
        age_h = (time.time() - DEALS_FILE.stat().st_mtime) / 3600
        if age_h < 6:
            logger.info("Loading deals from cache (%.1f h old)", age_h)
            return json.loads(DEALS_FILE.read_text())

    cik_ticker = load_cik_ticker_map()

    # SC TO-T = tender offer  |  DEFM14A = definitive merger proxy
    raw_hits = search_edgar_filings(["SC TO-T", "DEFM14A"], days_back=days_back)

    deals      = []
    seen_tickers = set()

    for hit in raw_hits:
        skeleton = parse_hit(hit)
        if not skeleton:
            continue

        ticker = skeleton.get("ticker")

        # Fallback: resolve ticker from CIK map if not found in display_names
        if not ticker:
            for cik_try in skeleton["all_ciks"]:
                t = cik_ticker.get(cik_try)
                if t:
                    ticker = t
                    skeleton["ticker"] = t
                    break

        if not ticker:
            logger.debug("No ticker for %s — skipping", skeleton["target_name"])
            continue

        # De-duplicate: keep only the most recent filing per ticker
        if ticker in seen_tickers:
            continue
        seen_tickers.add(ticker)

        logger.info("Processing %s (%s) filed %s",
                    skeleton["target_name"], ticker, skeleton["file_date"])

        # Fetch filing text for price / acquirer extraction
        text = fetch_filing_text(skeleton["cik"], skeleton["adsh"])
        time.sleep(0.25)

        offer_price = extract_offer_price(text)
        deal_type   = detect_deal_type(text) if text else "unknown"
        acquirer    = extract_acquirer_name(text, skeleton["target_name"]) if text else "Unknown Acquirer"
        risk_flags  = compute_risk_flags(text, sic=skeleton["sic"],
                                         spread_pct=0)   # recomputed after price enrich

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
        # Re-evaluate high_spread flag now that we have the spread
        if deal.get("spread_pct") and deal["spread_pct"] > 12:
            if "high_spread_deal_risk" not in deal["risk_flags"]:
                deal["risk_flags"].append("high_spread_deal_risk")

        deals.append(deal)
        time.sleep(0.1)

    # Sort by annualised return (active deals first, highest return first)
    def sort_key(d):
        if d.get("status") != "active":
            return -999
        return d.get("annualized_pct") or -999

    deals.sort(key=sort_key, reverse=True)

    DEALS_FILE.write_text(json.dumps(deals, indent=2, default=str))
    logger.info("Saved %d deals → %s", len(deals), DEALS_FILE)
    return deals


# ── Pretty printer ─────────────────────────────────────────────────────────────

def print_deals(deals: list[dict]) -> None:
    active = [d for d in deals if d.get("status") == "active"]
    other  = [d for d in deals if d.get("status") != "active"]

    print(f"\n{'='*80}")
    print(f"  MERGER ARBITRAGE — {len(deals)} deals found  ({len(active)} active)")
    print(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} UTC")
    print(f"{'='*80}\n")

    if active:
        print(f"{'Ticker':<8} {'Target':<28} {'Acquirer':<25} "
              f"{'Offer':>7} {'Px':>7} {'Sprd':>6} {'Ann%':>7} "
              f"{'Days':>5} {'Type':<14} {'Flags'}")
        print("-" * 115)
        for d in active:
            flags_str = ",".join(d.get("risk_flags", [])) or "—"
            print(
                f"  {d['ticker']:<6} {d['target_name'][:27]:<28} "
                f"{d.get('acquirer','?')[:24]:<25} "
                f"${d.get('offer_price') or 0:>6.2f} "
                f"${d.get('current_price') or 0:>6.2f} "
                f"{d.get('spread_pct') or 0:>5.1f}% "
                f"{d.get('annualized_pct') or 0:>6.1f}% "
                f"{d.get('days_to_close_est') or 0:>5} "
                f"{d.get('deal_type','?'):<14} "
                f"{flags_str[:40]}"
            )

    if other:
        print(f"\n{'—'*40}")
        print(f"  Other / incomplete ({len(other)} deals):")
        for d in other[:10]:
            print(f"  {d['ticker']:<8} {d['target_name'][:30]:<32} "
                  f"status={d.get('status','?')}  "
                  f"offer={d.get('offer_price','?')}  "
                  f"flags={d.get('risk_flags',[])}")
    print()


# ── Portfolio summary ──────────────────────────────────────────────────────────

def portfolio_summary(deals: list[dict], capital: float = 100_000,
                       max_per_deal: float = 0.08) -> dict:
    """
    Given a list of active deals, compute equal-weight portfolio metrics.
    max_per_deal = max allocation per position (8% default).
    """
    active = [d for d in deals if d.get("status") == "active"
              and d.get("annualized_pct") is not None
              and not any(f in d.get("risk_flags", []) for f in ["hostile", "high_spread_deal_risk"])]

    if not active:
        return {"error": "no active deals"}

    n         = min(len(active), int(1 / max_per_deal))
    selected  = active[:n]
    weight    = min(1 / len(selected), max_per_deal)
    notional  = capital * weight

    avg_spread  = np.mean([d["spread_pct"]     for d in selected])
    avg_annual  = np.mean([d["annualized_pct"]  for d in selected])
    avg_days    = np.mean([d["days_to_close_est"] for d in selected])

    return {
        "n_positions":       len(selected),
        "weight_per_deal":   round(weight * 100, 1),
        "notional_per_deal": round(notional, 0),
        "avg_spread_pct":    round(avg_spread, 2),
        "avg_annualized_pct":round(avg_annual, 2),
        "avg_days_to_close": round(avg_days, 0),
        "capital":           capital,
        "positions": [
            {
                "ticker":   d["ticker"],
                "target":   d["target_name"],
                "notional": round(notional, 0),
                "spread_pct":     d["spread_pct"],
                "annualized_pct": d["annualized_pct"],
                "risk_flags":     d["risk_flags"],
            }
            for d in selected
        ],
    }


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Scrape SEC EDGAR for M&A deals")
    parser.add_argument("--days",    type=int,   default=60,
                        help="Look-back window in days (default: 60)")
    parser.add_argument("--capital", type=float, default=100_000,
                        help="Reference capital for portfolio sizing (default: 100000)")
    parser.add_argument("--refresh", action="store_true",
                        help="Force refresh, ignore cache")
    parser.add_argument("--output",  type=str,   default=None,
                        help="Override output JSON path")
    args = parser.parse_args()

    if args.output:
        DEALS_FILE = Path(args.output)

    deals = scrape_deals(days_back=args.days, force_refresh=args.refresh)
    print_deals(deals)

    if deals:
        summ = portfolio_summary(deals, capital=args.capital)
        print(f"\n{'='*60}")
        print(f"  PORTFOLIO SUMMARY  —  ${summ.get('capital',0):,.0f} capital")
        print(f"{'='*60}")
        if "error" not in summ:
            print(f"  Positions       : {summ['n_positions']}")
            print(f"  Weight/deal     : {summ['weight_per_deal']}%  "
                  f"(${summ['notional_per_deal']:,.0f} per position)")
            print(f"  Avg spread      : {summ['avg_spread_pct']:.2f}%")
            print(f"  Avg annualised  : {summ['avg_annualized_pct']:.1f}%")
            print(f"  Avg days close  : {summ['avg_days_to_close']:.0f} days")
            print()
            for p in summ["positions"]:
                flags = ",".join(p["risk_flags"]) or "clean"
                print(f"  {p['ticker']:<8} ${p['notional']:>8,.0f}  "
                      f"sprd={p['spread_pct']:.1f}%  "
                      f"ann={p['annualized_pct']:.1f}%  [{flags}]")
        else:
            print(f"  {summ['error']}")
        print()
