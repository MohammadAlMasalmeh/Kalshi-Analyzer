"""
Kalshi NBA Market Data Collector
Pulls all settled NBA game markets + candlestick price history from Kalshi's API.
Stores everything in a local SQLite database for analysis.

Designed to be crash-safe: commits every page to the DB so no progress is lost
if interrupted. Re-running skips already-collected data automatically.

Requirements:
    pip install requests tqdm cryptography

Usage:
    # Set your API key for higher rate limits
    # export KALSHI_API_KEY_ID="your-key-id"
    # export KALSHI_PRIVATE_KEY_PATH="path/to/private_key.pem"

    python collect_data.py          # full collection
    python collect_data.py --fast   # markets only, skip candles/trades
"""

import requests
import sqlite3
import time
import json
import os
from tqdm import tqdm

BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"


# -------------------------------------------------------------------
# Auth
# -------------------------------------------------------------------

def get_session():
    """Create a requests session, optionally with auth headers."""
    session = requests.Session()
    session.headers.update({"Accept": "application/json"})

    key_id = os.environ.get("KALSHI_API_KEY_ID")
    key_path = os.environ.get("KALSHI_PRIVATE_KEY_PATH")

    if key_id and key_path:
        try:
            from cryptography.hazmat.primitives import serialization
            with open(key_path, "rb") as f:
                serialization.load_pem_private_key(f.read(), password=None)
            session.headers.update({"KALSHI-ACCESS-KEY": key_id})
            print("Authenticated session created.")
        except Exception as e:
            print(f"Warning: auth setup failed ({e}), falling back to unauthenticated")
    else:
        print("Running without auth (tighter rate limits).")

    return session


# -------------------------------------------------------------------
# Database setup
# -------------------------------------------------------------------

def init_db(db_path="kalshi_nba.db"):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")

    conn.executescript("""
        CREATE TABLE IF NOT EXISTS markets (
            ticker TEXT PRIMARY KEY,
            event_ticker TEXT,
            title TEXT,
            subtitle TEXT,
            yes_sub_title TEXT,
            no_sub_title TEXT,
            market_type TEXT,
            status TEXT,
            result TEXT,
            created_time TEXT,
            open_time TEXT,
            close_time TEXT,
            expiration_time TEXT,
            settlement_ts TEXT,
            last_price_dollars REAL,
            settlement_value_dollars REAL,
            volume REAL,
            open_interest REAL,
            yes_bid_dollars REAL,
            yes_ask_dollars REAL,
            no_bid_dollars REAL,
            no_ask_dollars REAL,
            strike_type TEXT,
            floor_strike REAL,
            cap_strike REAL,
            functional_strike TEXT,
            raw_json TEXT
        );

        CREATE TABLE IF NOT EXISTS events (
            event_ticker TEXT PRIMARY KEY,
            series_ticker TEXT,
            title TEXT,
            category TEXT,
            sub_title TEXT,
            strike_date TEXT,
            strike_period TEXT,
            mutually_exclusive INTEGER,
            raw_json TEXT
        );

        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT,
            trade_id TEXT,
            price_dollars REAL,
            count REAL,
            taker_side TEXT,
            created_time TEXT,
            UNIQUE(ticker, trade_id)
        );

        CREATE TABLE IF NOT EXISTS candlesticks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT,
            period_start TEXT,
            period_end TEXT,
            price_open REAL,
            price_high REAL,
            price_low REAL,
            price_close REAL,
            volume REAL,
            UNIQUE(ticker, period_start)
        );

        -- Track pagination cursors so we can resume after interruption
        CREATE TABLE IF NOT EXISTS _cursors (
            source TEXT PRIMARY KEY,
            cursor TEXT,
            total_fetched INTEGER DEFAULT 0
        );

        CREATE INDEX IF NOT EXISTS idx_markets_result ON markets(result);
        CREATE INDEX IF NOT EXISTS idx_markets_event ON markets(event_ticker);
        CREATE INDEX IF NOT EXISTS idx_trades_ticker ON trades(ticker);
        CREATE INDEX IF NOT EXISTS idx_candles_ticker ON candlesticks(ticker);
    """)

    return conn


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

def _parse_num(val):
    """Parse a numeric value from the API."""
    if val is None:
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _store_market(conn, m):
    """Insert or update a single market row."""
    conn.execute("""
        INSERT OR REPLACE INTO markets
        (ticker, event_ticker, title, subtitle, yes_sub_title, no_sub_title,
         market_type, status, result, created_time, open_time, close_time,
         expiration_time, settlement_ts, last_price_dollars, settlement_value_dollars,
         volume, open_interest, yes_bid_dollars, yes_ask_dollars,
         no_bid_dollars, no_ask_dollars, strike_type, floor_strike, cap_strike,
         functional_strike, raw_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        m.get("ticker"),
        m.get("event_ticker"),
        m.get("title"),
        m.get("subtitle"),
        m.get("yes_sub_title"),
        m.get("no_sub_title"),
        m.get("market_type"),
        m.get("status"),
        m.get("result"),
        m.get("created_time"),
        m.get("open_time"),
        m.get("close_time"),
        m.get("expiration_time"),
        m.get("settlement_ts"),
        _parse_num(m.get("last_price_dollars")),
        _parse_num(m.get("settlement_value_dollars")),
        _parse_num(m.get("volume_fp", m.get("volume"))),
        _parse_num(m.get("open_interest_fp", m.get("open_interest"))),
        _parse_num(m.get("yes_bid_dollars")),
        _parse_num(m.get("yes_ask_dollars")),
        _parse_num(m.get("no_bid_dollars")),
        _parse_num(m.get("no_ask_dollars")),
        m.get("strike_type"),
        m.get("floor_strike"),
        m.get("cap_strike"),
        m.get("functional_strike"),
        json.dumps(m)
    ))


def api_get(session, url, params=None, max_retries=3):
    """GET with retry on rate limit."""
    for attempt in range(max_retries):
        resp = session.get(url, params=params or {})
        if resp.status_code == 429:
            wait = 10 * (attempt + 1)
            print(f"  Rate limited, sleeping {wait}s...")
            time.sleep(wait)
            continue
        return resp
    return resp


# -------------------------------------------------------------------
# Step 1: Pull all settled NBA markets (page-by-page, crash-safe)
# -------------------------------------------------------------------

def collect_markets_paginated(session, conn, source_label, url, params):
    """
    Paginate through an endpoint, committing every page to the DB.
    Resumes from saved cursor if interrupted mid-run.
    """
    # Check for saved cursor to resume
    row = conn.execute(
        "SELECT cursor, total_fetched FROM _cursors WHERE source = ?",
        (source_label,)
    ).fetchone()

    if row and row[0] == "DONE":
        print(f"    Already completed ({row[1]} markets). Skipping.")
        return row[1]

    if row and row[0]:
        params["cursor"] = row[0]
        total = row[1]
        print(f"    Resuming from page {total // 200 + 1} ({total} markets so far)")
    else:
        total = 0

    params["limit"] = 200
    page = total // 200

    while True:
        resp = api_get(session, url, params)
        if resp.status_code != 200:
            print(f"    HTTP {resp.status_code}, stopping this source.")
            break

        data = resp.json()
        items = data.get("markets", [])

        for m in items:
            _store_market(conn, m)

        total += len(items)
        page += 1

        cursor = data.get("cursor", "")

        # Save cursor + commit every page
        conn.execute(
            "INSERT OR REPLACE INTO _cursors (source, cursor, total_fetched) VALUES (?, ?, ?)",
            (source_label, cursor if cursor and items else "DONE", total)
        )
        conn.commit()

        if page % 50 == 0:
            print(f"    ... page {page}, {total} markets saved to DB")

        if not cursor or not items:
            break

        params["cursor"] = cursor
        time.sleep(0.2)

    print(f"    Done: {total} markets from {source_label}")
    return total


def collect_events_paginated(session, conn, source_label, url, params):
    """Paginate events endpoint, extracting nested markets. Crash-safe."""
    row = conn.execute(
        "SELECT cursor, total_fetched FROM _cursors WHERE source = ?",
        (source_label,)
    ).fetchone()

    if row and row[0] == "DONE":
        print(f"    Already completed ({row[1]} events). Skipping.")
        return row[1]

    if row and row[0]:
        params["cursor"] = row[0]
        total = row[1]
        print(f"    Resuming from event page {total // 200 + 1}")
    else:
        total = 0

    params["limit"] = 200
    page = total // 200

    while True:
        resp = api_get(session, url, params)
        if resp.status_code != 200:
            print(f"    HTTP {resp.status_code}, stopping.")
            break

        data = resp.json()
        events = data.get("events", [])

        for event in events:
            conn.execute("""
                INSERT OR REPLACE INTO events
                (event_ticker, series_ticker, title, category, sub_title,
                 strike_date, strike_period, mutually_exclusive, raw_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                event.get("event_ticker"),
                event.get("series_ticker"),
                event.get("title"),
                event.get("category"),
                event.get("sub_title"),
                event.get("strike_date"),
                event.get("strike_period"),
                1 if event.get("mutually_exclusive") else 0,
                json.dumps(event)
            ))
            for m in event.get("markets", []):
                _store_market(conn, m)

        total += len(events)
        page += 1
        cursor = data.get("cursor", "")

        conn.execute(
            "INSERT OR REPLACE INTO _cursors (source, cursor, total_fetched) VALUES (?, ?, ?)",
            (source_label, cursor if cursor and events else "DONE", total)
        )
        conn.commit()

        if page % 50 == 0:
            print(f"    ... page {page}, {total} events saved")

        if not cursor or not events:
            break
        params["cursor"] = cursor
        time.sleep(0.3)

    print(f"    Done: {total} events from {source_label}")
    return total


def collect_nba_markets(session, conn):
    """Pull all settled NBA markets from historical + live + events endpoints."""
    nba_series = ["KXNBAGAME", "KXNBA", "KXNBASPREAD"]
    grand_total = 0

    # Historical markets by series
    print("Fetching historical NBA markets...")
    for series in nba_series:
        print(f"  Series: {series}")
        grand_total += collect_markets_paginated(
            session, conn,
            source_label=f"hist_{series}",
            url=f"{BASE_URL}/historical/markets",
            params={"series_ticker": series}
        )

    # Live settled markets by series
    print("Fetching live settled NBA markets...")
    for series in nba_series:
        print(f"  Series: {series}")
        grand_total += collect_markets_paginated(
            session, conn,
            source_label=f"live_{series}",
            url=f"{BASE_URL}/markets",
            params={"series_ticker": series, "status": "settled"}
        )

    # Events by series (gets nested markets too)
    print("Fetching NBA events by series...")
    for series in nba_series:
        print(f"  Events for: {series}")
        collect_events_paginated(
            session, conn,
            source_label=f"events_{series}",
            url=f"{BASE_URL}/events",
            params={"series_ticker": series, "status": "settled", "with_nested_markets": "true"}
        )

    total_in_db = conn.execute("SELECT COUNT(*) FROM markets").fetchone()[0]
    print(f"\nTotal unique markets in DB: {total_in_db}")
    return total_in_db


# -------------------------------------------------------------------
# Step 2: Trade-level data for high-volume markets
# -------------------------------------------------------------------
# NOTE: Kalshi's candlestick endpoint doesn't work for NBA game markets.
# We use trade data instead — each trade has an exact timestamp and price,
# which we use to reconstruct price history at any time before close.

def collect_trades(session, conn, min_volume=500, max_markets=5000):
    """
    Pull trade fills for high-volume markets. Skips already-fetched tickers.
    Uses paginated endpoint to get full trade history per market.
    """
    rows = conn.execute("""
        SELECT m.ticker FROM markets m
        WHERE m.volume >= ?
          AND m.result IN ('yes', 'no')
          AND (m.ticker LIKE 'KXNBA%' OR m.ticker LIKE 'KXNBAGAME%' OR m.ticker LIKE 'KXNBASPREAD%')
          AND m.ticker NOT IN (SELECT DISTINCT ticker FROM trades)
        ORDER BY m.volume DESC
        LIMIT ?
    """, (min_volume, max_markets)).fetchall()
    tickers = [r[0] for r in rows]

    if not tickers:
        print("All trades already collected.")
        return

    print(f"Fetching trades for {len(tickers)} high-volume markets...")

    for i, ticker in enumerate(tickers):
        try:
            all_trades = []
            # Paginate through live trades endpoint
            params = {"ticker": ticker, "limit": 200}
            while True:
                resp = api_get(session, f"{BASE_URL}/markets/trades", params=params)
                if resp.status_code != 200:
                    break
                data = resp.json()
                trades = data.get("trades", [])
                all_trades.extend(trades)
                cursor = data.get("cursor", "")
                if not cursor or not trades:
                    break
                params["cursor"] = cursor
                pass  # no sleep, full speed

            for t in all_trades:
                conn.execute("""
                    INSERT OR IGNORE INTO trades
                    (ticker, trade_id, price_dollars, count, taker_side, created_time)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    ticker,
                    t.get("trade_id", t.get("id", "")),
                    _parse_num(t.get("yes_price_dollars") or t.get("yes_price")),
                    _parse_num(t.get("count_fp") or t.get("count")),
                    t.get("taker_side"),
                    t.get("created_time")
                ))

            conn.commit()

            if (i + 1) % 50 == 0:
                print(f"  ... {i + 1}/{len(tickers)} tickers done, {all_trades[-1]['created_time'][:10] if all_trades else 'no trades'}")

        except Exception as e:
            print(f"  Error fetching trades for {ticker}: {e}")

    print("Trade collection complete.")


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def print_summary(conn):
    market_count = conn.execute("SELECT COUNT(*) FROM markets").fetchone()[0]
    candle_count = conn.execute("SELECT COUNT(*) FROM candlesticks").fetchone()[0]
    trade_count = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
    event_count = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    yes_count = conn.execute("SELECT COUNT(*) FROM markets WHERE result='yes'").fetchone()[0]
    no_count = conn.execute("SELECT COUNT(*) FROM markets WHERE result='no'").fetchone()[0]

    print("\n" + "=" * 60)
    print("Collection Summary")
    print("=" * 60)
    print(f"  Markets:      {market_count}")
    print(f"    YES result:  {yes_count}")
    print(f"    NO result:   {no_count}")
    print(f"  Events:       {event_count}")
    print(f"  Candlesticks: {candle_count}")
    print(f"  Trades:       {trade_count}")
    print(f"\nDatabase: kalshi_nba.db")


def main():
    import sys
    fast_mode = "--fast" in sys.argv

    print("=" * 60)
    print("Kalshi NBA Market Data Collector")
    if fast_mode:
        print("  MODE: fast (markets only, skip candles/trades)")
    else:
        print("  MODE: full (markets + candles + trades)")
    print("=" * 60)

    session = get_session()
    conn = init_db()

    # Step 1: Get all NBA markets
    total = collect_nba_markets(session, conn)

    if total == 0:
        print("\nNo NBA markets found. This might mean:")
        print("  1. The API requires auth for these endpoints")
        print("  2. NBA series tickers have changed")
        print("  3. Rate limiting is blocking requests")
        print("\nTry adding API key auth and re-running.")
        return

    if fast_mode:
        print("\nFast mode: skipping trade collection.")
        print("Run without --fast later to backfill trades.")
        print_summary(conn)
        conn.close()
        return

    # Step 2: Get trade-level data for high-volume markets
    collect_trades(session, conn)

    print_summary(conn)
    conn.close()


if __name__ == "__main__":
    main()
