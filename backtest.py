"""
Paper Trading Backtester for Kalshi NBA Game Markets

Replays historical KXNBAGAME markets through our calibration strategy:
- At T-24h and T-12h before close, check last traded price
- Longshots (20-35%): BUY NO (overpriced)
- Favorites (60-80%): BUY YES (underpriced)

Outputs: full P&L report, monthly breakdown, risk metrics, and chart.
"""

import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from datetime import timedelta

DB_PATH = "kalshi_nba.db"
OUTPUT_DIR = "analysis_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Strategy parameters
FEE = 0.02
HALF_SPREAD = 0.01
FRICTION = FEE + HALF_SPREAD
RISK_FREE_ANNUAL = 0.0435
NBA_SEASON_DAYS = 180
TRADES_PER_DAY_EST = 5

# Entry rules: (price_low, price_high, side)
# side: "NO" means buy NO (longshot overpriced), "YES" means buy YES (favorite underpriced)
ENTRY_RULES = [
    (0.20, 0.35, "NO"),   # longshots overpriced
    (0.65, 0.80, "YES"),  # favorites underpriced (skip 60-65 trap)
]

# Time windows to check (offset from close, max staleness)
TIME_WINDOWS = [
    ("T-24h", timedelta(hours=24), timedelta(hours=48)),
    ("T-12h", timedelta(hours=12), timedelta(hours=24)),
]


def load_data():
    conn = sqlite3.connect(DB_PATH)

    markets = pd.read_sql_query("""
        SELECT m.ticker, m.title, m.result, m.volume, m.close_time
        FROM markets m
        WHERE m.result IN ('yes', 'no')
          AND m.volume > 0
          AND m.ticker LIKE 'KXNBAGAME%%'
    """, conn)

    trades = pd.read_sql_query("""
        SELECT t.ticker, t.price_dollars, t.count, t.created_time
        FROM trades t
        INNER JOIN markets m ON t.ticker = m.ticker
        WHERE m.result IN ('yes', 'no')
          AND m.ticker LIKE 'KXNBAGAME%%'
    """, conn)

    conn.close()

    markets["resolved_yes"] = (markets["result"] == "yes").astype(int)
    markets["close_dt"] = pd.to_datetime(markets["close_time"], utc=True, errors="coerce")
    trades["trade_dt"] = pd.to_datetime(trades["created_time"], utc=True, errors="coerce")
    trades = trades.dropna(subset=["trade_dt", "price_dollars"])

    return markets, trades


def get_price_at(trades_sorted, close_dt, offset, max_stale):
    """Get last traded price at (close_dt - offset). Returns None if stale."""
    target = close_dt - offset
    before = trades_sorted[trades_sorted["trade_dt"] <= target]
    if len(before) == 0:
        return None, None
    last = before.iloc[-1]
    age = target - last["trade_dt"]
    if age > max_stale:
        return None, None
    return last["price_dollars"], last["trade_dt"]


def check_entry(price):
    """Check if price triggers an entry rule. Returns side or None."""
    for low, high, side in ENTRY_RULES:
        if low <= price <= high:
            return side
    return None


def compute_pnl(side, entry_price, resolved_yes):
    """Compute P&L for a single trade."""
    if side == "YES":
        cost = entry_price + HALF_SPREAD + FEE
        payout = 1.0 if resolved_yes else 0.0
    else:  # NO
        cost = (1 - entry_price) + HALF_SPREAD + FEE
        payout = 1.0 if not resolved_yes else 0.0
    return payout - cost, cost


def run_backtest():
    print("Loading data...")
    markets, trades = load_data()
    print(f"  {len(markets)} KXNBAGAME markets, {len(trades)} trades")

    # Index trades by ticker
    trades_by_ticker = {t: g.sort_values("trade_dt") for t, g in trades.groupby("ticker")}

    # Sort markets chronologically
    markets = markets.dropna(subset=["close_dt"]).sort_values("close_dt").reset_index(drop=True)

    print(f"  Date range: {markets['close_dt'].min().date()} to {markets['close_dt'].max().date()}")
    print(f"\nRunning backtest...")

    # Track all trades
    all_trades = []

    for _, mkt in markets.iterrows():
        ticker = mkt["ticker"]
        if ticker not in trades_by_ticker:
            continue

        mkt_trades = trades_by_ticker[ticker]

        for window_label, offset, max_stale in TIME_WINDOWS:
            price, trade_time = get_price_at(mkt_trades, mkt["close_dt"], offset, max_stale)
            if price is None:
                continue

            side = check_entry(price)
            if side is None:
                continue

            pnl, cost = compute_pnl(side, price, mkt["resolved_yes"])

            all_trades.append({
                "ticker": ticker,
                "title": mkt["title"],
                "window": window_label,
                "entry_price": price,
                "side": f"BUY {side}",
                "cost": cost,
                "resolved_yes": mkt["resolved_yes"],
                "pnl": pnl,
                "close_dt": mkt["close_dt"],
                "volume": mkt["volume"],
            })

    if not all_trades:
        print("No trades generated!")
        return

    df = pd.DataFrame(all_trades).sort_values("close_dt").reset_index(drop=True)

    # ===================================================================
    # REPORT
    # ===================================================================
    pnls = df["pnl"].values
    costs = df["cost"].values
    cum_pnl = np.cumsum(pnls)

    print(f"\n{'='*75}")
    print("BACKTEST RESULTS: NBA Game Calibration Strategy")
    print(f"{'='*75}")

    print(f"\n--- OVERVIEW ---")
    print(f"  Total paper trades:  {len(df)}")
    print(f"  Date range:          {df['close_dt'].min().date()} to {df['close_dt'].max().date()}")
    print(f"  Unique markets:      {df['ticker'].nunique()}")

    # By window
    print(f"\n--- BY TIME WINDOW ---")
    for window in df["window"].unique():
        wdf = df[df["window"] == window]
        w_pnls = wdf["pnl"].values
        print(f"\n  {window}:")
        print(f"    Trades: {len(wdf)}  |  Win rate: {(w_pnls > 0).mean():.1%}  |  "
              f"Total P&L: ${w_pnls.sum():.2f}  |  Avg: ${w_pnls.mean():.4f}/trade")

    # By side
    print(f"\n--- BY SIDE ---")
    for side in df["side"].unique():
        sdf = df[df["side"] == side]
        s_pnls = sdf["pnl"].values
        print(f"\n  {side}:")
        print(f"    Trades: {len(sdf)}  |  Win rate: {(s_pnls > 0).mean():.1%}  |  "
              f"Total P&L: ${s_pnls.sum():.2f}  |  Avg: ${s_pnls.mean():.4f}/trade")

    # By price bucket
    print(f"\n--- BY ENTRY PRICE BUCKET ---")
    df["price_bucket"] = pd.cut(df["entry_price"], bins=[0.20, 0.25, 0.30, 0.35, 0.60, 0.65, 0.70, 0.75, 0.80])
    for bucket, bdf in df.groupby("price_bucket", observed=True):
        b_pnls = bdf["pnl"].values
        print(f"  {str(bucket):>18s}:  n={len(bdf):>4}  win={( b_pnls > 0).mean():.1%}  "
              f"P&L=${b_pnls.sum():>8.2f}  avg=${b_pnls.mean():>+.4f}")

    # Overall performance
    print(f"\n--- PERFORMANCE ---")
    total_pnl = pnls.sum()
    avg_pnl = pnls.mean()
    std_pnl = pnls.std()
    win_rate = (pnls > 0).mean()
    avg_cost = costs.mean()
    roi_per_trade = avg_pnl / avg_cost if avg_cost > 0 else 0

    print(f"  Total P&L:           ${total_pnl:.2f}")
    print(f"  Avg P&L per trade:   ${avg_pnl:.4f}")
    print(f"  Win rate:            {win_rate:.1%}")
    print(f"  Avg cost per trade:  ${avg_cost:.4f}")
    print(f"  ROI per trade:       {roi_per_trade:.2%}")

    # Max drawdown
    peak = np.maximum.accumulate(cum_pnl)
    drawdown = peak - cum_pnl
    max_dd = drawdown.max()
    max_dd_idx = drawdown.argmax()
    peak_at_dd = peak[max_dd_idx]
    dd_pct = max_dd / peak_at_dd * 100 if peak_at_dd > 0 else 0

    print(f"\n--- RISK ---")
    print(f"  Max drawdown:        ${max_dd:.2f} ({dd_pct:.1f}% from peak)")
    print(f"  Std dev per trade:   ${std_pnl:.4f}")

    # Sharpe ratio
    if std_pnl > 0:
        sharpe_per_trade = avg_pnl / std_pnl
        trades_per_year = TRADES_PER_DAY_EST * NBA_SEASON_DAYS
        annual_return = roi_per_trade * trades_per_year
        annual_vol = (std_pnl / avg_cost) * np.sqrt(trades_per_year) if avg_cost > 0 else 0
        sharpe_annual = (annual_return - RISK_FREE_ANNUAL) / annual_vol if annual_vol > 0 else 0

        print(f"  Sharpe (per-trade):  {sharpe_per_trade:.3f}")
        print(f"  Sharpe (annualized): {sharpe_annual:.2f}")
        print(f"  Annualized return:   {annual_return:.1%}")
        print(f"  Annualized vol:      {annual_vol:.1%}")

    # Kelly criterion
    if win_rate > 0 and win_rate < 1:
        avg_win = pnls[pnls > 0].mean()
        avg_loss = abs(pnls[pnls <= 0].mean())
        if avg_loss > 0:
            b = avg_win / avg_loss  # odds ratio
            kelly = (win_rate * b - (1 - win_rate)) / b
            kelly = max(0, kelly)
            print(f"\n--- KELLY CRITERION ---")
            print(f"  Avg win:             ${avg_win:.4f}")
            print(f"  Avg loss:            ${avg_loss:.4f}")
            print(f"  Win/loss ratio:      {b:.2f}")
            print(f"  Kelly fraction:      {kelly:.2%}")
            print(f"  Half-Kelly (safer):  {kelly/2:.2%}")
            if kelly > 0:
                kelly_bankroll = 1000
                print(f"  On $1000 bankroll:")
                print(f"    Full Kelly bet:    ${kelly * kelly_bankroll:.2f}/trade")
                print(f"    Half Kelly bet:    ${kelly/2 * kelly_bankroll:.2f}/trade")

    # Risk-free comparison
    print(f"\n--- VS RISK-FREE RATE ---")
    total_capital_deployed = costs.sum()
    total_return = total_pnl / total_capital_deployed if total_capital_deployed > 0 else 0
    n_days = (df["close_dt"].max() - df["close_dt"].min()).days
    n_years = n_days / 365.25
    if n_years > 0:
        annualized_actual = (1 + total_return) ** (1 / n_years) - 1
    else:
        annualized_actual = 0
    rf_earnings = total_capital_deployed * RISK_FREE_ANNUAL * n_years

    print(f"  Capital deployed:    ${total_capital_deployed:.2f} (total across all trades)")
    print(f"  Strategy earnings:   ${total_pnl:.2f}")
    print(f"  T-bill earnings:     ${rf_earnings:.2f} (at {RISK_FREE_ANNUAL:.1%} on same capital)")
    print(f"  Strategy excess:     ${total_pnl - rf_earnings:.2f}")
    print(f"  Period:              {n_days} days ({n_years:.1f} years)")

    # Monthly breakdown
    print(f"\n--- MONTHLY P&L ---")
    df["month"] = df["close_dt"].dt.to_period("M")
    monthly = df.groupby("month").agg(
        trades=("pnl", "count"),
        total_pnl=("pnl", "sum"),
        avg_pnl=("pnl", "mean"),
        win_rate=("pnl", lambda x: (x > 0).mean()),
    )
    print(f"  {'Month':>10}  {'Trades':>7}  {'Total P&L':>10}  {'Avg P&L':>10}  {'Win Rate':>9}")
    print(f"  {'-'*52}")
    for month, row in monthly.iterrows():
        print(f"  {str(month):>10}  {int(row['trades']):>7}  ${row['total_pnl']:>9.2f}  "
              f"${row['avg_pnl']:>9.4f}  {row['win_rate']:>8.1%}")

    # ===================================================================
    # CHART: Cumulative P&L
    # ===================================================================
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), gridspec_kw={"height_ratios": [3, 1, 1]})

    # Panel 1: Cumulative P&L
    ax = axes[0]
    ax.plot(range(len(cum_pnl)), cum_pnl, color="#2563eb", linewidth=1.2, label="Strategy P&L")
    ax.fill_between(range(len(cum_pnl)), cum_pnl, alpha=0.1, color="#2563eb")
    ax.axhline(y=0, color="black", linewidth=0.5)

    # Mark max drawdown
    dd_start = np.argmax(peak[:max_dd_idx+1] == peak[max_dd_idx])
    ax.fill_between(range(dd_start, max_dd_idx+1), cum_pnl[dd_start:max_dd_idx+1],
                    peak[dd_start:max_dd_idx+1], alpha=0.2, color="red", label=f"Max DD: ${max_dd:.2f}")

    ax.set_ylabel("Cumulative P&L ($)", fontsize=12)
    ax.set_title(f"NBA Game Calibration Strategy Backtest\n"
                 f"{len(df)} trades | ${total_pnl:.2f} total P&L | {win_rate:.1%} win rate | "
                 f"Sharpe {sharpe_annual:.2f}",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.2)

    # Panel 2: Per-trade P&L
    ax2 = axes[1]
    colors = ["#16a34a" if p > 0 else "#dc2626" for p in pnls]
    ax2.bar(range(len(pnls)), pnls, color=colors, alpha=0.5, width=1.0)
    ax2.axhline(y=0, color="black", linewidth=0.5)
    ax2.set_ylabel("Per-trade P&L ($)", fontsize=10)
    ax2.grid(True, alpha=0.2)

    # Panel 3: Rolling win rate
    window = min(50, len(pnls) // 4)
    if window > 3:
        rolling_wr = pd.Series(pnls).apply(lambda x: 1 if x > 0 else 0).rolling(window).mean()
        ax3 = axes[2]
        ax3.plot(range(len(rolling_wr)), rolling_wr, color="#7c3aed", linewidth=1)
        ax3.axhline(y=0.5, color="black", linewidth=0.5, linestyle="--")
        ax3.axhline(y=win_rate, color="#2563eb", linewidth=0.5, linestyle=":", label=f"Overall: {win_rate:.1%}")
        ax3.set_ylabel(f"Win Rate\n({window}-trade rolling)", fontsize=10)
        ax3.set_xlabel("Trade Number", fontsize=12)
        ax3.set_ylim(0.2, 0.9)
        ax3.legend(fontsize=9)
        ax3.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "backtest_pnl.png"), dpi=150)
    plt.close()
    print(f"\nSaved: {OUTPUT_DIR}/backtest_pnl.png")

    # ===================================================================
    # CHART 2: Monthly P&L bars
    # ===================================================================
    fig, ax = plt.subplots(figsize=(12, 5))
    months = [str(m) for m in monthly.index]
    mpnls = monthly["total_pnl"].values
    mcolors = ["#16a34a" if p > 0 else "#dc2626" for p in mpnls]
    ax.bar(months, mpnls, color=mcolors, alpha=0.85, edgecolor="white")
    ax.axhline(y=0, color="black", linewidth=0.8)
    ax.set_ylabel("Monthly P&L ($)", fontsize=12)
    ax.set_title("Monthly Strategy Performance", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.2, axis="y")
    plt.xticks(rotation=45, fontsize=9)
    for i, v in enumerate(mpnls):
        ax.text(i, v + (0.5 if v >= 0 else -0.5), f'${v:.1f}', ha="center", fontsize=8,
                color="black" if abs(v) > 1 else "gray")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "backtest_monthly.png"), dpi=150)
    plt.close()
    print(f"Saved: {OUTPUT_DIR}/backtest_monthly.png")

    print(f"\n{'='*75}")
    print("BACKTEST COMPLETE")
    print(f"{'='*75}")


if __name__ == "__main__":
    run_backtest()
