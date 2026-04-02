"""
Kalshi NBA Calibration Analysis
Analyzes whether Kalshi NBA market prices are well-calibrated.
i.e., do events priced at $0.80 actually resolve YES 80% of the time?

Run after collect_data.py has populated kalshi_nba.db.

Requirements:
    pip install matplotlib numpy scipy pandas

Usage:
    python analyze_calibration.py
"""

import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import os

DB_PATH = "kalshi_nba.db"
OUTPUT_DIR = "analysis_output"


def load_data():
    """Load markets and candlestick data into DataFrames."""
    conn = sqlite3.connect(DB_PATH)

    markets = pd.read_sql_query("""
        SELECT m.ticker, m.event_ticker, m.title, m.result,
               m.last_price_dollars, m.settlement_value_dollars,
               m.volume, m.open_interest, m.close_time, m.settlement_ts,
               m.yes_bid_dollars, m.yes_ask_dollars,
               e.category, e.title as event_title
        FROM markets m
        LEFT JOIN events e ON m.event_ticker = e.event_ticker
        WHERE m.result IN ('yes', 'no')
          AND m.last_price_dollars IS NOT NULL
          AND m.volume > 0
          AND m.ticker LIKE 'KXNBAGAME%'
    """, conn)

    trades = pd.read_sql_query("""
        SELECT t.ticker, t.price_dollars, t.count, t.taker_side, t.created_time
        FROM trades t
        INNER JOIN markets m ON t.ticker = m.ticker
        WHERE m.result IN ('yes', 'no')
          AND m.ticker LIKE 'KXNBAGAME%'
    """, conn)

    conn.close()

    # Convert result to binary
    markets["resolved_yes"] = (markets["result"] == "yes").astype(int)

    print(f"Loaded {len(markets)} settled markets with results")
    print(f"Loaded {len(trades)} trade records")

    return markets, trades


# -------------------------------------------------------------------
# Core calibration analysis
# -------------------------------------------------------------------

def calibration_analysis(markets, price_col="last_price_dollars",
                         n_bins=10, min_samples=5, label=""):
    """
    Build the calibration curve.

    For each price bucket, compute:
    - Mean predicted probability (average price in bucket)
    - Actual resolution rate (fraction that resolved YES)
    - Sample size
    - 95% Wilson confidence interval on actual rate
    """

    df = markets.dropna(subset=[price_col]).copy()
    df = df[(df[price_col] > 0.01) & (df[price_col] < 0.99)]

    # Create price buckets
    bins = np.linspace(0, 1, n_bins + 1)
    df["price_bucket"] = pd.cut(df[price_col], bins=bins, include_lowest=True)

    results = []
    for bucket, group in df.groupby("price_bucket", observed=True):
        if len(group) < min_samples:
            continue

        mean_price = group[price_col].mean()
        actual_rate = group["resolved_yes"].mean()
        n = len(group)

        # Wilson confidence interval
        z = 1.96
        p = actual_rate
        denom = 1 + z**2 / n
        ci_low = (p + z**2 / (2*n) - z * np.sqrt((p*(1-p) + z**2/(4*n)) / n)) / denom
        ci_high = (p + z**2 / (2*n) + z * np.sqrt((p*(1-p) + z**2/(4*n)) / n)) / denom

        # Edge = actual - predicted (positive = YES is underpriced = buy YES)
        edge = actual_rate - mean_price

        results.append({
            "bucket": str(bucket),
            "mean_price": mean_price,
            "actual_rate": actual_rate,
            "edge": edge,
            "n": n,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "se": np.sqrt(p * (1 - p) / n) if n > 0 else 0
        })

    results_df = pd.DataFrame(results)

    if len(results_df) == 0:
        print(f"No data for calibration analysis ({label})")
        return results_df

    # Print results
    print(f"\n{'='*70}")
    print(f"CALIBRATION ANALYSIS {label}")
    print(f"{'='*70}")
    print(f"{'Price Bucket':>15} {'Predicted':>10} {'Actual':>10} {'Edge':>10} {'N':>6} {'95% CI':>20}")
    print("-" * 70)

    for _, row in results_df.iterrows():
        sig = ""
        if row["ci_low"] > row["mean_price"]:
            sig = " ** UNDERPRICED"
        elif row["ci_high"] < row["mean_price"]:
            sig = " ** OVERPRICED"

        print(f"{row['bucket']:>15} {row['mean_price']:>10.3f} {row['actual_rate']:>10.3f} "
              f"{row['edge']:>+10.3f} {int(row['n']):>6} "
              f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}]{sig}")

    # Summary stats
    total_n = results_df["n"].sum()
    weighted_abs_edge = np.average(np.abs(results_df["edge"]), weights=results_df["n"])

    # Brier score
    df_valid = df.dropna(subset=[price_col, "resolved_yes"])
    brier = np.mean((df_valid[price_col] - df_valid["resolved_yes"]) ** 2)

    print(f"\nTotal markets analyzed: {int(total_n)}")
    print(f"Weighted mean absolute edge: {weighted_abs_edge:.4f}")
    print(f"Brier score: {brier:.4f} (lower = better calibrated, perfect = 0)")

    return results_df


def plot_calibration(results_df, title="Kalshi NBA Calibration", filename="calibration.png"):
    """Plot the calibration curve."""

    if len(results_df) == 0:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Calibration curve
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
    ax.errorbar(
        results_df["mean_price"],
        results_df["actual_rate"],
        yerr=[
            results_df["actual_rate"] - results_df["ci_low"],
            results_df["ci_high"] - results_df["actual_rate"]
        ],
        fmt="o-", color="#2563eb", capsize=4, capthick=1.5,
        markersize=8, linewidth=2, label="Kalshi NBA"
    )

    for _, row in results_df.iterrows():
        ax.annotate(f"n={int(row['n'])}",
                    (row["mean_price"], row["actual_rate"]),
                    textcoords="offset points", xytext=(8, -12),
                    fontsize=7, color="gray")

    ax.set_xlabel("Market Price (Predicted Probability)", fontsize=12)
    ax.set_ylabel("Actual Resolution Rate", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=10)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)

    # Right: Edge by bucket
    ax2 = axes[1]
    colors = ["#dc2626" if e < 0 else "#16a34a" for e in results_df["edge"]]
    ax2.bar(range(len(results_df)), results_df["edge"] * 100, color=colors, alpha=0.8)
    ax2.set_xticks(range(len(results_df)))
    ax2.set_xticklabels([f"{p:.0%}" for p in results_df["mean_price"]], rotation=45, fontsize=9)
    ax2.set_xlabel("Price Bucket", fontsize=12)
    ax2.set_ylabel("Edge (cents per contract)", fontsize=12)
    ax2.set_title("Calibration Bias by Price Bucket", fontsize=14)
    ax2.axhline(y=0, color="black", linewidth=0.5)
    ax2.grid(True, alpha=0.3, axis="y")

    ax2.annotate("YES underpriced\n(buy YES)", xy=(0.02, 0.95), xycoords="axes fraction",
                fontsize=8, color="#16a34a", va="top")
    ax2.annotate("YES overpriced\n(sell YES / buy NO)", xy=(0.02, 0.05), xycoords="axes fraction",
                fontsize=8, color="#dc2626", va="bottom")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: {os.path.join(OUTPUT_DIR, filename)}")


# -------------------------------------------------------------------
# Favorite-longshot bias analysis
# -------------------------------------------------------------------

def favorite_longshot_analysis(markets):
    """
    Test for the favorite-longshot bias:
    Do favorites (high-priced YES) resolve less often than their price implies?
    Do longshots (low-priced YES) resolve more often than their price implies?
    """

    print(f"\n{'='*70}")
    print("FAVORITE-LONGSHOT BIAS TEST")
    print(f"{'='*70}")

    df = markets.dropna(subset=["last_price_dollars"]).copy()
    df = df[(df["last_price_dollars"] > 0.01) & (df["last_price_dollars"] < 0.99)]

    # Split into favorites (>0.50) and longshots (<0.50)
    favorites = df[df["last_price_dollars"] >= 0.50]
    longshots = df[df["last_price_dollars"] < 0.50]

    if len(favorites) > 0:
        fav_pred = favorites["last_price_dollars"].mean()
        fav_actual = favorites["resolved_yes"].mean()
        fav_edge = fav_actual - fav_pred
        print(f"\nFavorites (price >= $0.50): n={len(favorites)}")
        print(f"  Mean predicted: {fav_pred:.4f}")
        print(f"  Actual win rate: {fav_actual:.4f}")
        print(f"  Edge: {fav_edge:+.4f} ({'underpriced' if fav_edge > 0 else 'overpriced'})")

    if len(longshots) > 0:
        ls_pred = longshots["last_price_dollars"].mean()
        ls_actual = longshots["resolved_yes"].mean()
        ls_edge = ls_actual - ls_pred
        print(f"\nLongshots (price < $0.50): n={len(longshots)}")
        print(f"  Mean predicted: {ls_pred:.4f}")
        print(f"  Actual win rate: {ls_actual:.4f}")
        print(f"  Edge: {ls_edge:+.4f} ({'underpriced' if ls_edge > 0 else 'overpriced'})")

    # Proper logistic calibration test via MLE
    if len(df) >= 30:
        from scipy.optimize import minimize

        X = df["last_price_dollars"].values
        y = df["resolved_yes"].values

        # Log-odds of market price
        eps = 1e-6
        X_logit = np.log((X + eps) / (1 - X + eps))

        # Fit logistic: P(Y=1) = sigmoid(a + b * logit(price))
        # Perfect calibration: a=0, b=1
        def neg_log_likelihood(params):
            a, b = params
            z = a + b * X_logit
            z = np.clip(z, -30, 30)
            p = 1 / (1 + np.exp(-z))
            p = np.clip(p, eps, 1 - eps)
            return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))

        result = minimize(neg_log_likelihood, x0=[0.0, 1.0], method="Nelder-Mead")
        a_hat, b_hat = result.x

        print(f"\nLogistic calibration test (P(Y=1) = sigmoid(a + b * logit(price))):")
        print(f"  intercept a = {a_hat:.4f} (perfect = 0)")
        print(f"  slope b     = {b_hat:.4f} (perfect = 1)")

        if a_hat > 0.1:
            print("  >> Systematic under-pricing of YES (longshots underpriced)")
        elif a_hat < -0.1:
            print("  >> Systematic over-pricing of YES (favorites underpriced)")
        else:
            print("  >> No strong intercept bias detected")

        if b_hat < 0.8:
            print("  >> Prices are overconfident (extremes resolve less often than priced)")
        elif b_hat > 1.2:
            print("  >> Prices are underconfident (extremes resolve more often than priced)")
        else:
            print("  >> Slope is near-perfect calibration")


# -------------------------------------------------------------------
# Time-based calibration (price at T-N hours before close)
# -------------------------------------------------------------------

def time_calibration(markets, trades):
    """
    Check calibration at different times before market close.
    Uses trade data to find the last traded price at T-30min, T-1h, T-6h, T-24h
    before close. This is the real signal — what were people betting before the
    outcome was known?
    """

    print(f"\n{'='*70}")
    print("TIME-BASED CALIBRATION")
    print(f"{'='*70}")

    if len(trades) == 0:
        print("No trade data available. Run collect_data.py first.")
        return

    # Parse timestamps upfront
    trades_parsed = trades.copy()
    trades_parsed["trade_dt"] = pd.to_datetime(
        trades_parsed["created_time"], utc=True, errors="coerce"
    )
    trades_parsed = trades_parsed.dropna(subset=["trade_dt", "price_dollars"])

    markets_parsed = markets.copy()
    markets_parsed["close_dt"] = pd.to_datetime(
        markets_parsed["close_time"], utc=True, errors="coerce"
    )
    markets_parsed = markets_parsed.dropna(subset=["close_dt"])

    lookbacks = {
        "30min before close": pd.Timedelta(minutes=30),
        "1h before close": pd.Timedelta(hours=1),
        "6h before close": pd.Timedelta(hours=6),
        "24h before close": pd.Timedelta(hours=24),
    }

    # Pre-index trades by ticker, sorted by time
    trade_groups = {}
    for ticker, group in trades_parsed.groupby("ticker"):
        trade_groups[ticker] = group.sort_values("trade_dt").reset_index(drop=True)

    for label, delta in lookbacks.items():
        prices_at_t = []

        for _, market in markets_parsed.iterrows():
            ticker = market["ticker"]
            if ticker not in trade_groups:
                continue

            market_trades = trade_groups[ticker]
            target_time = market["close_dt"] - delta

            # Find the last trade before target_time
            before_target = market_trades[market_trades["trade_dt"] <= target_time]
            if len(before_target) == 0:
                continue

            # Use the most recent trade before the target time
            last_trade = before_target.iloc[-1]

            # Skip if trade is too old (more than 2x the lookback window)
            trade_age = target_time - last_trade["trade_dt"]
            if trade_age > delta:
                continue

            prices_at_t.append({
                "ticker": ticker,
                "price_at_t": last_trade["price_dollars"],
                "resolved_yes": market["resolved_yes"],
                "last_price_dollars": market["last_price_dollars"]
            })

        if len(prices_at_t) >= 20:
            df_t = pd.DataFrame(prices_at_t)
            print(f"\n--- {label} (n={len(df_t)}) ---")
            calibration_analysis(df_t, price_col="price_at_t", n_bins=5,
                               min_samples=3, label=f"({label})")
        else:
            print(f"\n--- {label}: only {len(prices_at_t)} markets with trade data (need 20+) ---")


# -------------------------------------------------------------------
# Volume-weighted analysis
# -------------------------------------------------------------------

def volume_analysis(markets):
    """Compare calibration for high-volume vs. low-volume markets."""

    print(f"\n{'='*70}")
    print("VOLUME-BASED CALIBRATION SPLIT")
    print(f"{'='*70}")

    df = markets.dropna(subset=["volume", "last_price_dollars"]).copy()

    if len(df) < 20:
        print("Not enough data for volume split.")
        return

    median_vol = df["volume"].median()

    high_vol = df[df["volume"] >= median_vol]
    low_vol = df[df["volume"] < median_vol]

    print(f"\nMedian volume: {median_vol:.0f} contracts")
    print(f"High volume markets: {len(high_vol)} (>= {median_vol:.0f})")
    print(f"Low volume markets: {len(low_vol)} (< {median_vol:.0f})")

    if len(high_vol) >= 20:
        results_high = calibration_analysis(high_vol, n_bins=5, min_samples=3,
                                            label="(High Volume)")
        plot_calibration(results_high, "Calibration: High Volume NBA Markets",
                        "calibration_high_vol.png")

    if len(low_vol) >= 20:
        results_low = calibration_analysis(low_vol, n_bins=5, min_samples=3,
                                           label="(Low Volume)")
        plot_calibration(results_low, "Calibration: Low Volume NBA Markets",
                        "calibration_low_vol.png")


# -------------------------------------------------------------------
# Profitability simulation — walk-forward out-of-sample
# -------------------------------------------------------------------

def simulate_strategy(markets, fee_per_contract=0.02):
    """
    Walk-forward strategy simulation with out-of-sample testing.

    Splits data chronologically: uses the first half to learn calibration
    biases, then trades the second half. This avoids in-sample overfitting.

    Accounts for bid-ask spread when available (falls back to a conservative
    spread estimate when not).
    """

    print(f"\n{'='*70}")
    print("STRATEGY SIMULATION (walk-forward, out-of-sample)")
    print(f"{'='*70}")

    df = markets.dropna(subset=["last_price_dollars"]).copy()
    df = df[(df["last_price_dollars"] > 0.05) & (df["last_price_dollars"] < 0.95)]

    # Sort chronologically for walk-forward split
    df["settlement_dt"] = pd.to_datetime(df["settlement_ts"], utc=True, errors="coerce")
    df = df.dropna(subset=["settlement_dt"]).sort_values("settlement_dt").reset_index(drop=True)

    if len(df) < 40:
        print("Not enough data for walk-forward simulation (need >= 40 markets).")
        return

    split_idx = len(df) // 2
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()

    print(f"\nTrain period: {train['settlement_dt'].min().date()} to {train['settlement_dt'].max().date()} ({len(train)} markets)")
    print(f"Test period:  {test['settlement_dt'].min().date()} to {test['settlement_dt'].max().date()} ({len(test)} markets)")

    # Learn calibration biases from training set
    bins = np.linspace(0, 1, 11)
    train["bucket_idx"] = np.digitize(train["last_price_dollars"], bins) - 1

    bucket_stats = train.groupby("bucket_idx").agg(
        mean_price=("last_price_dollars", "mean"),
        actual_rate=("resolved_yes", "mean"),
        n=("resolved_yes", "count")
    ).reset_index()

    bucket_stats["edge"] = bucket_stats["actual_rate"] - bucket_stats["mean_price"]

    # Only trade buckets with significant edge after fees + spread
    # Estimate half-spread as 1 cent when bid/ask data is missing
    default_half_spread = 0.01
    min_edge = fee_per_contract + default_half_spread + 0.005  # need 0.5 cent profit margin

    tradeable = bucket_stats[bucket_stats["edge"].abs() > min_edge]

    if len(tradeable) == 0:
        print(f"\nNo buckets with significant edge > {min_edge:.3f} in training data.")
        print("The market appears well-calibrated (which is itself a useful finding).")
        return

    print(f"\nTradeable buckets learned from training data (edge > {min_edge:.3f}):")
    print(f"{'Bucket':>10} {'Edge':>10} {'Direction':>12} {'Train N':>8}")
    print("-" * 45)

    tradeable_set = {}
    for _, bucket in tradeable.iterrows():
        direction = "BUY YES" if bucket["edge"] > 0 else "BUY NO"
        tradeable_set[bucket["bucket_idx"]] = bucket["edge"] > 0
        print(f"  {bucket['mean_price']:.0%}     {bucket['edge']:>+.4f}  {direction:>12}  {int(bucket['n']):>8}")

    # Apply learned signals to test set (out-of-sample)
    test["bucket_idx"] = np.digitize(test["last_price_dollars"], bins) - 1

    trade_pnls = []
    for _, trade in test.iterrows():
        bucket_idx = trade["bucket_idx"]
        if bucket_idx not in tradeable_set:
            continue

        buy_yes = tradeable_set[bucket_idx]
        price = trade["last_price_dollars"]
        resolved_yes = trade["resolved_yes"]

        # Use actual bid/ask spread when available, else default
        if buy_yes:
            ask = trade.get("yes_ask_dollars")
            entry_price = ask if pd.notna(ask) and ask > 0 else price + default_half_spread
            cost = entry_price + fee_per_contract
            payout = 1.0 if resolved_yes else 0.0
        else:
            no_ask = 1 - (trade.get("yes_bid_dollars") or price)
            if pd.notna(trade.get("yes_bid_dollars")) and trade["yes_bid_dollars"] > 0:
                entry_price = 1 - trade["yes_bid_dollars"]
            else:
                entry_price = (1 - price) + default_half_spread
            cost = entry_price + fee_per_contract
            payout = 1.0 if not resolved_yes else 0.0

        pnl = payout - cost
        trade_pnls.append(pnl)

    if not trade_pnls:
        print("\nNo test-set trades matched tradeable buckets.")
        return

    trade_pnls = np.array(trade_pnls)
    wins = (trade_pnls > 0).sum()
    total = len(trade_pnls)

    print(f"\nOut-of-Sample Results (test set, 1 contract per trade):")
    print(f"  Total trades: {total}")
    print(f"  Win rate: {wins/total:.1%}")
    print(f"  Total P&L: ${trade_pnls.sum():.2f}")
    print(f"  Avg P&L per trade: ${trade_pnls.mean():.4f}")
    print(f"  Fee assumption: ${fee_per_contract:.2f} per contract")
    print(f"  Spread assumption: ${default_half_spread:.2f} half-spread (when bid/ask missing)")

    if trade_pnls.std() > 0:
        sharpe = trade_pnls.mean() / trade_pnls.std()
        print(f"  Per-trade Sharpe ratio: {sharpe:.3f}")

        # Annualized (assuming ~5 trades/day during NBA season, ~180 game days)
        annual_sharpe = sharpe * np.sqrt(5 * 180)
        print(f"  Annualized Sharpe (est.): {annual_sharpe:.2f}")

    if trade_pnls.sum() > 0:
        print("\n  >> Positive out-of-sample edge detected. Consider building a live scanner.")
    else:
        print("\n  >> No out-of-sample edge. Biases found in training data did not persist.")
        print("     This is common — markets adapt. Look at time_calibration for time-varying edges.")


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading data from kalshi_nba.db...")
    markets, trades = load_data()

    if len(markets) == 0:
        print("No market data found. Run collect_data.py first.")
        return

    # Core calibration (using last_price as baseline)
    results = calibration_analysis(markets, n_bins=10, label="(All NBA)")
    plot_calibration(results, "Kalshi NBA Market Calibration", "calibration_all.png")

    # Favorite-longshot bias
    favorite_longshot_analysis(markets)

    # Volume split
    volume_analysis(markets)

    # Time-based calibration using trade history (the real signal)
    time_calibration(markets, trades)

    # Strategy simulation
    simulate_strategy(markets)

    print(f"\n{'='*70}")
    print(f"Analysis complete. Charts saved to: {OUTPUT_DIR}/")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
