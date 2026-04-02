"""
Live Paper Trader for Kalshi NBA Game Markets

Monitors open KXNBAGAME markets, logs paper trades when prices hit
our strategy thresholds, and tracks P&L as markets settle.

Strategy:
- At T-24h to T-12h before close: check current yes_bid price
- 20-35% range: BUY NO (longshots overpriced)
- 65-80% range: BUY YES (favorites underpriced)

Usage:
    python3 paper_trader.py              # run once (check now)
    python3 paper_trader.py --loop       # run every 30 min
    python3 paper_trader.py --status     # show current portfolio
    python3 paper_trader.py --settle     # check settled markets and compute P&L

Designed to run on a cron or loop. State is persisted in paper_trades.db.
"""

import requests
import sqlite3
import time
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone

# -------------------------------------------------------------------
# Config
# -------------------------------------------------------------------
KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
PAPER_DB = "paper_trades.db"

FEE = 0.02
HALF_SPREAD = 0.01
FRICTION = FEE + HALF_SPREAD

# Entry rules: (price_low, price_high, side)
ENTRY_RULES = [
    (0.20, 0.35, "NO"),   # longshots overpriced
    (0.65, 0.80, "YES"),  # favorites underpriced
]

# KXNBAGAME close_time is set far in the future (market expiry),
# not game time. We trade whenever price is in range and market is open.
# The backtest validated edge at T-24h to T-12h before game time,
# which corresponds to the day before / morning of game day.

LOOP_INTERVAL_MINUTES = 30

# Only trade games happening within this many hours from now.
# Backtest edge was strongest at T-12h to T-24h before game time.
MAX_HOURS_AHEAD = 30


# -------------------------------------------------------------------
# Auth (reuses same pattern as collect_data.py)
# -------------------------------------------------------------------
def get_session():
    session = requests.Session()
    session.headers.update({"Accept": "application/json"})

    key_id = os.environ.get("KALSHI_API_KEY_ID")
    key_path = os.environ.get("KALSHI_PRIVATE_KEY_PATH", os.path.expanduser("~/.kalshi/private_key.pem"))

    if key_id and os.path.exists(key_path):
        try:
            session.headers.update({"KALSHI-ACCESS-KEY": key_id})
            print(f"[AUTH] Using API key: {key_id[:8]}...")
        except Exception as e:
            print(f"[AUTH] Warning: {e}")
    else:
        print("[AUTH] No API key set. Using unauthenticated (tighter rate limits).")
        print("       Set KALSHI_API_KEY_ID env var for better rate limits.")

    return session


def api_get(session, url, params=None, max_retries=3):
    for attempt in range(max_retries):
        try:
            resp = session.get(url, params=params or {}, timeout=30)
            if resp.status_code == 429:
                wait = 10 * (attempt + 1)
                print(f"  [RATE LIMIT] Sleeping {wait}s...")
                time.sleep(wait)
                continue
            return resp
        except requests.exceptions.RequestException as e:
            print(f"  [ERROR] {e}, retry {attempt+1}/{max_retries}")
            time.sleep(5)
    return None


# -------------------------------------------------------------------
# Paper trade database
# -------------------------------------------------------------------
def init_paper_db():
    conn = sqlite3.connect(PAPER_DB)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS paper_trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT,
            title TEXT,
            side TEXT,
            entry_price REAL,
            cost REAL,
            entry_time TEXT,
            close_time TEXT,
            status TEXT DEFAULT 'open',
            result TEXT,
            pnl REAL,
            settled_time TEXT,
            UNIQUE(ticker, side, entry_time)
        );

        CREATE TABLE IF NOT EXISTS scan_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scan_time TEXT,
            markets_found INTEGER,
            trades_logged INTEGER,
            settled INTEGER
        );

        CREATE TABLE IF NOT EXISTS portfolio_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            snapshot_time TEXT,
            open_trades INTEGER,
            total_settled INTEGER,
            total_wins INTEGER,
            total_losses INTEGER,
            cumulative_pnl REAL,
            capital_at_risk REAL,
            win_rate REAL
        );
    """)
    return conn


# -------------------------------------------------------------------
# Fetch open NBA game markets
# -------------------------------------------------------------------
def fetch_open_nba_games(session):
    """Get all currently open KXNBAGAME markets."""
    markets = []
    cursor = None

    while True:
        params = {
            "series_ticker": "KXNBAGAME",
            "status": "open",
            "limit": 200,
        }
        if cursor:
            params["cursor"] = cursor

        resp = api_get(session, f"{KALSHI_BASE}/markets", params)
        if resp is None or resp.status_code != 200:
            print(f"  [ERROR] Failed to fetch markets: {resp.status_code if resp else 'no response'}")
            break

        data = resp.json()
        batch = data.get("markets", [])
        markets.extend(batch)

        cursor = data.get("cursor", "")
        if not cursor or not batch:
            break

    return markets


def fetch_settled_nba_games(session, since_days=3):
    """Get recently settled KXNBAGAME markets."""
    markets = []
    cursor = None

    while True:
        params = {
            "series_ticker": "KXNBAGAME",
            "status": "settled",
            "limit": 200,
        }
        if cursor:
            params["cursor"] = cursor

        resp = api_get(session, f"{KALSHI_BASE}/markets", params)
        if resp is None or resp.status_code != 200:
            break

        data = resp.json()
        batch = data.get("markets", [])
        markets.extend(batch)

        cursor = data.get("cursor", "")
        if not cursor or not batch:
            break

    return markets


# -------------------------------------------------------------------
# Core logic
# -------------------------------------------------------------------
def check_entry(price):
    """Check if price triggers an entry rule."""
    for low, high, side in ENTRY_RULES:
        if low <= price <= high:
            return side
    return None


def scan_and_trade(session, paper_conn):
    """Scan open markets and log paper trades."""
    now = datetime.now(timezone.utc)
    print(f"\n{'='*60}")
    print(f"[SCAN] {now.strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print(f"{'='*60}")

    markets = fetch_open_nba_games(session)
    print(f"  Found {len(markets)} open KXNBAGAME markets")

    trades_logged = 0

    for m in markets:
        ticker = m.get("ticker", "")
        title = m.get("title", "")
        close_time_str = m.get("close_time")

        if not close_time_str:
            continue

        # Parse game date from ticker (e.g., KXNBAGAME-26MAR27ORLCLE-ORL)
        # The date portion is like "26MAR27" = 2026-Mar-27
        date_match = re.search(r'-(\d{2})([A-Z]{3})(\d{2})', ticker)
        if date_match:
            try:
                yr, mon, day = date_match.group(1), date_match.group(2), date_match.group(3)
                game_date = datetime.strptime(f"20{yr}-{mon}-{day}", "%Y-%b-%d").replace(tzinfo=timezone.utc)
                # Games typically tip off around 7 PM ET = 00:00 UTC next day
                # Use midnight UTC as approximate game time
                hours_until_game = (game_date - now).total_seconds() / 3600
                if hours_until_game > MAX_HOURS_AHEAD:
                    continue
            except ValueError:
                pass  # Can't parse date, allow the trade

        # Get current price (use yes_bid as conservative entry for BUY YES,
        # and 1 - yes_ask for BUY NO)
        yes_bid = m.get("yes_bid_dollars") or m.get("yes_bid")
        yes_ask = m.get("yes_ask_dollars") or m.get("yes_ask")
        last_price = m.get("last_price_dollars") or m.get("last_price")

        if yes_bid is not None:
            try:
                yes_bid = float(yes_bid)
            except:
                yes_bid = None

        if yes_ask is not None:
            try:
                yes_ask = float(yes_ask)
            except:
                yes_ask = None

        if last_price is not None:
            try:
                last_price = float(last_price)
            except:
                last_price = None

        # Use mid price for signal, actual bid/ask for entry
        if yes_bid is not None and yes_ask is not None and yes_bid > 0 and yes_ask > 0:
            mid_price = (yes_bid + yes_ask) / 2
        elif last_price is not None:
            mid_price = last_price
        else:
            continue

        side = check_entry(mid_price)
        if side is None:
            continue

        # Compute entry cost
        if side == "YES":
            entry_price = yes_ask if yes_ask and yes_ask > 0 else mid_price + HALF_SPREAD
            cost = entry_price + FEE
        else:  # NO
            if yes_bid and yes_bid > 0:
                entry_price = 1 - yes_bid  # NO ask = 1 - YES bid
            else:
                entry_price = (1 - mid_price) + HALF_SPREAD
            cost = entry_price + FEE

        # Check if we already have a trade for this ticker+side
        existing = paper_conn.execute(
            "SELECT id FROM paper_trades WHERE ticker = ? AND side = ? AND status = 'open'",
            (ticker, f"BUY {side}")
        ).fetchone()
        if existing:
            continue

        # Skip if we already have a trade on the OTHER side of the same game
        # (e.g., BUY YES CLE and BUY NO ORL are the same bet)
        # Extract game identifier: everything before the last dash (team code)
        game_id = "-".join(ticker.split("-")[:-1])  # e.g., KXNBAGAME-26MAR24ORLCLE
        existing_game = paper_conn.execute(
            "SELECT id FROM paper_trades WHERE ticker LIKE ? AND status = 'open'",
            (game_id + "%",)
        ).fetchone()
        if existing_game:
            continue

        # Log the paper trade
        paper_conn.execute("""
            INSERT OR IGNORE INTO paper_trades
            (ticker, title, side, entry_price, cost, entry_time, close_time, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'open')
        """, (
            ticker, title, f"BUY {side}",
            round(entry_price, 4), round(cost, 4),
            now.isoformat(), close_time_str
        ))
        paper_conn.commit()

        trades_logged += 1
        print(f"  [TRADE] {side:>3} {ticker}")
        print(f"          {title}")
        print(f"          mid={mid_price:.2f} entry={entry_price:.4f} cost={cost:.4f}")

    if trades_logged == 0:
        print("  No new trades to log.")

    return len(markets), trades_logged


def settle_trades(session, paper_conn):
    """Check open paper trades against settled markets and compute P&L."""
    open_trades = paper_conn.execute(
        "SELECT id, ticker, side, cost FROM paper_trades WHERE status = 'open'"
    ).fetchall()

    if not open_trades:
        print("\n[SETTLE] No open trades to settle.")
        return 0

    print(f"\n[SETTLE] Checking {len(open_trades)} open trades...")

    # Fetch recently settled markets
    settled_markets = fetch_settled_nba_games(session)
    settled_map = {m["ticker"]: m for m in settled_markets}

    settled_count = 0

    for trade_id, ticker, side, cost in open_trades:
        if ticker not in settled_map:
            continue

        m = settled_map[ticker]
        result = m.get("result")

        if result not in ("yes", "no"):
            continue

        resolved_yes = result == "yes"

        if side == "BUY YES":
            payout = 1.0 if resolved_yes else 0.0
        else:  # BUY NO
            payout = 1.0 if not resolved_yes else 0.0

        pnl = payout - cost

        paper_conn.execute("""
            UPDATE paper_trades
            SET status = 'settled', result = ?, pnl = ?, settled_time = ?
            WHERE id = ?
        """, (result, round(pnl, 4), datetime.now(timezone.utc).isoformat(), trade_id))
        paper_conn.commit()

        settled_count += 1
        emoji = "W" if pnl > 0 else "L"
        print(f"  [{emoji}] {ticker} | {side} @ ${cost:.4f} -> {result} | P&L: ${pnl:+.4f}")

    print(f"  Settled {settled_count} trades.")
    return settled_count


def show_status(paper_conn):
    """Show portfolio status."""
    print(f"\n{'='*60}")
    print("PAPER TRADING PORTFOLIO STATUS")
    print(f"{'='*60}")

    # Open trades
    open_trades = paper_conn.execute("""
        SELECT ticker, title, side, entry_price, cost, entry_time, close_time
        FROM paper_trades WHERE status = 'open'
        ORDER BY close_time
    """).fetchall()

    print(f"\n--- OPEN POSITIONS ({len(open_trades)}) ---")
    if open_trades:
        for ticker, title, side, price, cost, entry, close in open_trades:
            try:
                close_dt = datetime.fromisoformat(close.replace("Z", "+00:00"))
                hours_left = (close_dt - datetime.now(timezone.utc)).total_seconds() / 3600
                time_str = f"{hours_left:.1f}h left"
            except:
                time_str = "?"
            print(f"  {side:>7} {ticker}")
            print(f"          {title}")
            print(f"          entry=${price:.4f} cost=${cost:.4f} | {time_str}")
    else:
        print("  (none)")

    # Settled trades
    settled = paper_conn.execute("""
        SELECT ticker, side, cost, result, pnl, settled_time
        FROM paper_trades WHERE status = 'settled'
        ORDER BY settled_time DESC
    """).fetchall()

    if settled:
        pnls = [row[4] for row in settled]
        wins = sum(1 for p in pnls if p > 0)
        total_pnl = sum(pnls)

        print(f"\n--- SETTLED TRADES ({len(settled)}) ---")
        print(f"  Total P&L:  ${total_pnl:.2f}")
        print(f"  Win rate:   {wins}/{len(settled)} ({wins/len(settled):.1%})")
        print(f"  Avg P&L:    ${total_pnl/len(settled):.4f}/trade")

        print(f"\n  Recent trades:")
        for ticker, side, cost, result, pnl, settled_time in settled[:10]:
            emoji = "W" if pnl > 0 else "L"
            print(f"    [{emoji}] {ticker:40s} {side:>7} ${cost:.4f} -> {result:>3} | ${pnl:+.4f}")
    else:
        print(f"\n--- SETTLED TRADES ---")
        print("  (none yet)")

    # Scan log
    last_scan = paper_conn.execute(
        "SELECT scan_time, markets_found, trades_logged FROM scan_log ORDER BY id DESC LIMIT 1"
    ).fetchone()
    if last_scan:
        print(f"\n  Last scan: {last_scan[0]} | {last_scan[1]} markets | {last_scan[2]} new trades")


def record_snapshot(paper_conn):
    """Record a point-in-time portfolio snapshot for later graphing."""
    now = datetime.now(timezone.utc).isoformat()

    open_count = paper_conn.execute(
        "SELECT COUNT(*) FROM paper_trades WHERE status = 'open'"
    ).fetchone()[0]

    capital_at_risk = paper_conn.execute(
        "SELECT COALESCE(SUM(cost), 0) FROM paper_trades WHERE status = 'open'"
    ).fetchone()[0]

    settled = paper_conn.execute(
        "SELECT pnl FROM paper_trades WHERE status = 'settled'"
    ).fetchall()

    total_settled = len(settled)
    pnls = [r[0] for r in settled]
    total_wins = sum(1 for p in pnls if p > 0)
    total_losses = total_settled - total_wins
    cumulative_pnl = sum(pnls)
    win_rate = total_wins / total_settled if total_settled > 0 else 0

    paper_conn.execute("""
        INSERT INTO portfolio_snapshots
        (snapshot_time, open_trades, total_settled, total_wins, total_losses,
         cumulative_pnl, capital_at_risk, win_rate)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (now, open_count, total_settled, total_wins, total_losses,
          round(cumulative_pnl, 4), round(capital_at_risk, 4), round(win_rate, 4)))
    paper_conn.commit()


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    args = sys.argv[1:]

    paper_conn = init_paper_db()

    if "--status" in args:
        show_status(paper_conn)
        return

    session = get_session()

    if "--settle" in args:
        settle_trades(session, paper_conn)
        record_snapshot(paper_conn)
        show_status(paper_conn)
        return

    if "--loop" in args:
        print(f"[LOOP] Running every {LOOP_INTERVAL_MINUTES} minutes. Ctrl+C to stop.")
        while True:
            try:
                n_markets, n_trades = scan_and_trade(session, paper_conn)
                n_settled = settle_trades(session, paper_conn)

                paper_conn.execute(
                    "INSERT INTO scan_log (scan_time, markets_found, trades_logged, settled) VALUES (?, ?, ?, ?)",
                    (datetime.now(timezone.utc).isoformat(), n_markets, n_trades, n_settled)
                )
                paper_conn.commit()

                record_snapshot(paper_conn)
                show_status(paper_conn)

                print(f"\n[SLEEP] Next scan in {LOOP_INTERVAL_MINUTES} minutes...")
                time.sleep(LOOP_INTERVAL_MINUTES * 60)
            except KeyboardInterrupt:
                print("\n[STOP] Shutting down.")
                break
            except Exception as e:
                print(f"\n[ERROR] {e}")
                print(f"[RETRY] Sleeping 60s...")
                time.sleep(60)
    else:
        # Single run
        n_markets, n_trades = scan_and_trade(session, paper_conn)
        n_settled = settle_trades(session, paper_conn)

        paper_conn.execute(
            "INSERT INTO scan_log (scan_time, markets_found, trades_logged, settled) VALUES (?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), n_markets, n_trades, n_settled)
        )
        paper_conn.commit()

        record_snapshot(paper_conn)
        show_status(paper_conn)


if __name__ == "__main__":
    main()
