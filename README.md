# Merger Arbitrage Strategy

Systematic event-driven strategy that detects M&A deals via SEC EDGAR filings, computes the spread between market price and announced offer price, and sizes positions based on risk-adjusted return.

---

## How it works

When an acquisition is announced, the target stock trades at a discount to the offer price — the market charges a **deal risk premium**. This strategy systematically buys that discount and collects it at deal close.

```
Offer price:   $40.00
Market price:  $38.50  →  spread = 3.9%
Holding period: ~3 months  →  annualised ≈ 16%
```

---

## Pipeline

1. **Scrape SEC EDGAR** daily for SC TO-T (tender offers) and DEFM14A (merger proxies)
2. **Extract offer price** from filing text using regex patterns
3. **Fetch live market prices** via yfinance
4. **Compute spread** and annualised return per deal
5. **Flag risks**: antitrust, hostile bid, financing condition, CFIUS
6. **Size portfolio**: max 8% per deal, 10–15 simultaneous positions

---

## Risk management

| Rule | Detail |
|------|--------|
| Max per deal | 8% of capital |
| Min positions | 10 simultaneous deals |
| Stop-loss | -8% per position |
| Avoid | Hostile bids, high-spread deals (>12% = market pricing break risk) |
| Deal types | Cash deals only to start (fixed spread) |

---

## Files

| File | Description |
|------|-------------|
| `deal_scraper.py` | Full pipeline: EDGAR scrape → price enrich → EV calculation → portfolio sizing |
| `signals.py` | **Buy/sell signal engine** — tracks positions over time, emits actionable alerts |
| `dashboard.py` | Real-time Dash dashboard — signal feed, deal table, EV distribution, risk flags |

---

## Signal engine (`signals.py`)

The scanner is passive; the signal engine makes it **actionable**. It tracks a
paper book across runs and emits one signal per name:

| Signal | When |
|--------|------|
| 🟢 **BUY** | New active deal, EV ≥ 1%, p(close) ≥ 80%, spread 1–12%, not hostile |
| 🔴 **SELL** | Deal break, spread blow-out, new risk flag, p(close) drop, EV gone negative, spread captured (take profit), or time stop |
| 🟡 **WATCH** | Open position with a modestly widening spread — rising risk, not yet a sell |
| ⚪ **HOLD** | Open position still on track |

Each SELL carries the **reason** and the realised P&L. Run it periodically
(e.g. daily via cron) for a rules-based "buy this one now / sell that one now"
feed — a systematic version of an arb desk's morning checklist.

```bash
python3 signals.py --refresh --capital 100000   # scan + signal
python3 signals.py --reset                       # clear the paper book
```

---

## Setup

```bash
pip install requests yfinance pandas numpy
```

**Scan deals:**
```bash
python3 deal_scraper.py --days 60 --capital 100000
```

**Output:** `output/deals.json` with all active deals, spreads, annualised returns and risk flags.

**Launch dashboard:**
```bash
python3 dashboard.py
# → http://127.0.0.1:8054
```

---

## Expected returns

| Metric | Value |
|--------|-------|
| Avg deal spread | 2–5% per deal |
| Annualised (diversified) | 7–12% |
| Sharpe | ~1.0 |
| Market beta | ~0.0 (deals close independently of market) |
| Main risk | Deal break (-15 to -30% on position) |
