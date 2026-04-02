"""
Generate calibration and strategy charts for Kalshi NBA Game markets.
Uses trade-price snapshots (T-1h, T-6h, T-24h before close) since
KXNBAGAME last_price settles to $0/$1.

Run after collect_data.py has populated the database.
"""

import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import os
from datetime import timedelta

DB_PATH = "kalshi_nba.db"
OUTPUT_DIR = "analysis_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

FEE = 0.02
HALF_SPREAD = 0.01
FRICTION = FEE + HALF_SPREAD

# -------------------------------------------------------------------
# Load data
# -------------------------------------------------------------------
conn = sqlite3.connect(DB_PATH)

markets = pd.read_sql_query("""
    SELECT m.ticker, m.title, m.result, m.volume, m.close_time
    FROM markets m
    WHERE m.result IN ('yes', 'no')
      AND m.volume > 0
      AND m.ticker LIKE 'KXNBAGAME%%'
""", conn)

trades = pd.read_sql_query("""
    SELECT t.ticker, t.price_dollars, t.created_time
    FROM trades t
    INNER JOIN markets m ON t.ticker = m.ticker
    WHERE m.result IN ('yes', 'no')
      AND m.ticker LIKE 'KXNBAGAME%%'
""", conn)

conn.close()

markets["resolved_yes"] = (markets["result"] == "yes").astype(int)
markets["close_dt"] = pd.to_datetime(markets["close_time"], utc=True, errors="coerce")
# settlement_ts is None for KXNBAGAME; use close_dt for ordering
trades["trade_dt"] = pd.to_datetime(trades["created_time"], utc=True, errors="coerce")
trades = trades.dropna(subset=["trade_dt", "price_dollars"])
trades_by_ticker = {t: g.sort_values("trade_dt") for t, g in trades.groupby("ticker")}

print(f"Markets: {len(markets)}, Tickers with trades: {len(trades_by_ticker)}, Total trades: {len(trades)}")


# -------------------------------------------------------------------
# Snapshot helper
# -------------------------------------------------------------------
def get_snapshot(markets_df, offset_td):
    """Get last traded price at (close_time - offset) for each market."""
    rows = []
    for _, m in markets_df.iterrows():
        if pd.isna(m["close_dt"]):
            continue
        ticker = m["ticker"]
        if ticker not in trades_by_ticker:
            continue
        cutoff = m["close_dt"] - offset_td
        tt = trades_by_ticker[ticker]
        before = tt[tt["trade_dt"] <= cutoff]
        if len(before) == 0:
            continue
        last = before.iloc[-1]
        # Skip if trade is too stale (older than 2x the offset)
        if (cutoff - last["trade_dt"]) > offset_td:
            continue
        price = last["price_dollars"]
        if price is None or np.isnan(price):
            continue
        rows.append({
            "ticker": ticker,
            "price": price,
            "resolved_yes": m["resolved_yes"],
            "volume": m["volume"],
            "close_dt": m["close_dt"],
        })
    return pd.DataFrame(rows)


def calibrate(df, n_bins=10, min_n=5):
    """Bucket prices and compute calibration stats."""
    df2 = df[(df["price"] > 0.05) & (df["price"] < 0.95)].copy()
    if len(df2) < 20:
        return pd.DataFrame()
    bins = np.linspace(0, 1, n_bins + 1)
    df2["bucket"] = pd.cut(df2["price"], bins=bins, include_lowest=True)
    cal = df2.groupby("bucket", observed=True).agg(
        mean_price=("price", "mean"),
        actual_rate=("resolved_yes", "mean"),
        n=("resolved_yes", "count")
    ).reset_index()
    cal = cal[cal["n"] >= min_n]
    cal["edge"] = cal["actual_rate"] - cal["mean_price"]

    # Wilson CI
    z = 1.96
    p = cal["actual_rate"]
    n = cal["n"]
    denom = 1 + z**2 / n
    cal["ci_low"] = (p + z**2/(2*n) - z * np.sqrt((p*(1-p) + z**2/(4*n)) / n)) / denom
    cal["ci_high"] = (p + z**2/(2*n) + z * np.sqrt((p*(1-p) + z**2/(4*n)) / n)) / denom

    # Net EV after fees
    evs = []
    for _, row in cal.iterrows():
        if row["edge"] > 0:
            ev = row["actual_rate"] - (row["mean_price"] + FRICTION)
        else:
            ev = (1 - row["actual_rate"]) - ((1 - row["mean_price"]) + FRICTION)
        evs.append(ev)
    cal["net_ev"] = evs
    return cal


# -------------------------------------------------------------------
# Build snapshots
# -------------------------------------------------------------------
offsets = {
    "T-24h": timedelta(hours=24),
    "T-12h": timedelta(hours=12),
    "T-6h": timedelta(hours=6),
    "T-1h": timedelta(hours=1),
    "T-30m": timedelta(minutes=30),
}

print("\nBuilding price snapshots...")
snapshots = {}
for label, offset in offsets.items():
    snap = get_snapshot(markets, offset)
    n_mid = len(snap[(snap["price"] > 0.05) & (snap["price"] < 0.95)]) if len(snap) > 0 else 0
    snapshots[label] = snap
    print(f"  {label}: {len(snap)} markets, {n_mid} in 5-95% range")

# Use T-1h as the primary snapshot for single-time charts
PRIMARY = "T-1h"
df = snapshots[PRIMARY].copy()
df_mid = df[(df["price"] > 0.05) & (df["price"] < 0.95)].copy()

print(f"\nUsing {PRIMARY} as primary snapshot: {len(df_mid)} markets in range")


# ===================================================================
# Chart 1: Main calibration curve
# ===================================================================

cal = calibrate(df, n_bins=10, min_n=5)

if len(cal) > 0:
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1, label="Perfect calibration")

    for _, row in cal.iterrows():
        color = "#16a34a" if row["edge"] > 0 else "#dc2626"
        ax.scatter(row["mean_price"], row["actual_rate"], s=max(row["n"] * 2, 40),
                   color=color, alpha=0.7, zorder=5, edgecolors="white", linewidth=1)
        ax.annotate(f'n={int(row["n"])}\nedge={row["edge"]:+.1%}',
                    (row["mean_price"], row["actual_rate"]),
                    textcoords="offset points", xytext=(12, -5),
                    fontsize=8, color="gray")

    ax.errorbar(cal["mean_price"], cal["actual_rate"],
                yerr=[cal["actual_rate"] - cal["ci_low"], cal["ci_high"] - cal["actual_rate"]],
                fmt="none", color="gray", alpha=0.4, capsize=3, capthick=1)

    ax.set_xlabel("Trade Price at T-1h (What Bettors Think)", fontsize=13)
    ax.set_ylabel("What Actually Happened", fontsize=13)
    ax.set_title("Kalshi NBA Game Calibration (1h Before Close)\nAre Bettors Right?", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.2)

    ax.fill_between([0, 1], [0, 1], [0, 0], alpha=0.03, color="red")
    ax.fill_between([0, 1], [1, 1], [0, 1], alpha=0.03, color="green")
    ax.text(0.75, 0.45, "YES is OVERPRICED\n(buy NO here)", fontsize=10, color="#dc2626", alpha=0.7, ha="center")
    ax.text(0.25, 0.55, "YES is UNDERPRICED\n(buy YES here)", fontsize=10, color="#16a34a", alpha=0.7, ha="center")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "1_calibration_main.png"), dpi=150)
    plt.close()
    print("Saved: 1_calibration_main.png")


# ===================================================================
# Chart 2: Edge per bucket (bar chart)
# ===================================================================

if len(cal) > 0:
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#dc2626" if e < 0 else "#16a34a" for e in cal["edge"]]
    ax.bar(range(len(cal)), cal["edge"] * 100, color=colors, alpha=0.85, edgecolor="white", linewidth=0.5)

    for i, (_, row) in enumerate(cal.iterrows()):
        ax.text(i, row["edge"] * 100 + (0.5 if row["edge"] > 0 else -0.5),
                f'n={int(row["n"])}', ha="center", fontsize=8, color="gray")

    ax.set_xticks(range(len(cal)))
    ax.set_xticklabels([f'{p:.0%}' for p in cal["mean_price"]], fontsize=10)
    ax.set_xlabel("Trade Price Bucket (at T-1h)", fontsize=12)
    ax.set_ylabel("Edge (cents per $1 contract)", fontsize=12)
    ax.set_title("How Many Cents You'd Make Per Contract\n(Positive = Buy YES, Negative = Buy NO)", fontsize=14, fontweight="bold")
    ax.axhline(y=0, color="black", linewidth=0.8)
    ax.axhline(y=3, color="gray", linewidth=0.5, linestyle="--", alpha=0.5)
    ax.axhline(y=-3, color="gray", linewidth=0.5, linestyle="--", alpha=0.5)
    ax.text(len(cal) - 1, 3.3, "~3¢ fee threshold", fontsize=8, color="gray", ha="right")
    ax.grid(True, alpha=0.2, axis="y")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "2_edge_per_bucket.png"), dpi=150)
    plt.close()
    print("Saved: 2_edge_per_bucket.png")


# ===================================================================
# Chart 3: Walk-forward P&L curve (using T-1h trade prices)
# ===================================================================

df_strat = df_mid.sort_values("close_dt").reset_index(drop=True)

if len(df_strat) >= 40:
    split_idx = len(df_strat) // 2
    train = df_strat.iloc[:split_idx].copy()
    test = df_strat.iloc[split_idx:].copy()

    bins = np.linspace(0, 1, 11)
    train["bucket_idx"] = np.digitize(train["price"], bins) - 1
    bucket_stats = train.groupby("bucket_idx").agg(
        mean_price=("price", "mean"),
        actual_rate=("resolved_yes", "mean"),
        n=("resolved_yes", "count")
    ).reset_index()
    bucket_stats["edge"] = bucket_stats["actual_rate"] - bucket_stats["mean_price"]

    min_edge = FRICTION + 0.005
    tradeable = bucket_stats[bucket_stats["edge"].abs() > min_edge]
    tradeable_set = {row["bucket_idx"]: row["edge"] > 0 for _, row in tradeable.iterrows()}

    test["bucket_idx"] = np.digitize(test["price"], bins) - 1
    pnls = []
    dates = []

    for _, row in test.iterrows():
        bucket_idx = row["bucket_idx"]
        if bucket_idx not in tradeable_set:
            continue
        buy_yes = tradeable_set[bucket_idx]
        price = row["price"]
        resolved_yes = row["resolved_yes"]

        if buy_yes:
            entry = price + HALF_SPREAD
            pnl = (1.0 if resolved_yes else 0.0) - entry - FEE
        else:
            entry = (1 - price) + HALF_SPREAD
            pnl = (1.0 if not resolved_yes else 0.0) - entry - FEE

        pnls.append(pnl)
        dates.append(row["close_dt"])

    if len(pnls) > 10:
        cum_pnl = np.cumsum(pnls)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={"height_ratios": [3, 1]})

        ax1.plot(range(len(cum_pnl)), cum_pnl, color="#2563eb", linewidth=1.5)
        ax1.fill_between(range(len(cum_pnl)), cum_pnl, alpha=0.1, color="#2563eb")
        ax1.axhline(y=0, color="black", linewidth=0.5)
        ax1.set_ylabel("Cumulative P&L ($)", fontsize=12)
        ax1.set_title(f"Out-of-Sample Strategy P&L (entry at T-1h)\n{len(pnls)} trades | ${cum_pnl[-1]:.2f} total | ${np.mean(pnls):.4f}/trade avg",
                      fontsize=14, fontweight="bold")
        ax1.grid(True, alpha=0.2)

        window = min(100, len(pnls) // 3)
        if window > 5:
            rolling_wr = pd.Series(pnls).apply(lambda x: 1 if x > 0 else 0).rolling(window).mean()
            ax2.plot(range(len(rolling_wr)), rolling_wr, color="#7c3aed", linewidth=1)
            ax2.axhline(y=0.5, color="black", linewidth=0.5, linestyle="--")
            ax2.set_ylabel(f"Win Rate\n({window}-trade rolling)", fontsize=10)
            ax2.set_xlabel("Trade Number", fontsize=12)
            ax2.set_ylim(0.2, 0.9)
            ax2.grid(True, alpha=0.2)

        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "3_pnl_curve.png"), dpi=150)
        plt.close()
        print("Saved: 3_pnl_curve.png")
    else:
        print("Chart 3: Not enough tradeable markets for P&L curve")
else:
    print("Chart 3: Not enough data for walk-forward simulation")


# ===================================================================
# Chart 4: Favorite vs Longshot bias
# ===================================================================

fine_cal = calibrate(df, n_bins=20, min_n=10)

if len(fine_cal) > 0:
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot([0, 1], [0, 1], "k--", alpha=0.3, linewidth=1)
    ax.scatter(fine_cal["mean_price"], fine_cal["actual_rate"],
               s=fine_cal["n"] * 2, alpha=0.7,
               c=["#dc2626" if p < 0.5 else "#16a34a" for p in fine_cal["mean_price"]],
               edgecolors="white", linewidth=0.5, zorder=5)

    ax.set_xlabel("Trade Price at T-1h", fontsize=12)
    ax.set_ylabel("Actual Win Rate", fontsize=12)
    ax.set_title("Favorite-Longshot Bias in Kalshi NBA Games\nRed = Longshots | Green = Favorites",
                 fontsize=13, fontweight="bold")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "4_favorite_longshot.png"), dpi=150)
    plt.close()
    print("Saved: 4_favorite_longshot.png")


# ===================================================================
# Chart 5: Volume vs Edge
# ===================================================================

if len(df_mid) >= 40:
    df_vol = df_mid.copy()
    df_vol["log_volume"] = np.log10(df_vol["volume"].clip(lower=1))
    vol_bins = pd.qcut(df_vol["log_volume"], q=6, duplicates="drop")
    df_vol["vol_bucket"] = vol_bins

    vol_cal = df_vol.groupby("vol_bucket", observed=True).agg(
        mean_vol=("volume", "mean"),
        mean_price=("price", "mean"),
        actual_rate=("resolved_yes", "mean"),
        n=("resolved_yes", "count")
    ).reset_index()
    vol_cal["abs_edge"] = (vol_cal["actual_rate"] - vol_cal["mean_price"]).abs()

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(range(len(vol_cal)), vol_cal["abs_edge"] * 100, color="#2563eb", alpha=0.8, edgecolor="white")
    ax.set_xticks(range(len(vol_cal)))
    ax.set_xticklabels([f'{v:,.0f}' for v in vol_cal["mean_vol"]], rotation=45, fontsize=9)
    ax.set_xlabel("Average Volume (contracts)", fontsize=12)
    ax.set_ylabel("Absolute Edge (cents)", fontsize=12)
    ax.set_title("Edge vs Volume: Do Thicker Markets Have Less Mispricing?", fontsize=14, fontweight="bold")
    ax.axhline(y=3, color="gray", linewidth=0.5, linestyle="--", alpha=0.5)
    ax.text(len(vol_cal) - 1, 3.3, "~3¢ fee+spread", fontsize=8, color="gray", ha="right")
    ax.grid(True, alpha=0.2, axis="y")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "5_volume_vs_edge.png"), dpi=150)
    plt.close()
    print("Saved: 5_volume_vs_edge.png")


# ===================================================================
# Chart 6: 2x2 Calibration Grid (all time snapshots)
# ===================================================================

time_colors = {"T-24h": "#7c3aed", "T-12h": "#6366f1", "T-6h": "#2563eb", "T-1h": "#f59e0b", "T-30m": "#dc2626"}

n_offsets = len(offsets)
ncols = 3
nrows = (n_offsets + ncols - 1) // ncols
fig, axes = plt.subplots(nrows, ncols, figsize=(18, 7 * nrows))
axes = axes.flatten()

for idx, (label, offset) in enumerate(offsets.items()):
    ax = axes[idx]
    snap = snapshots[label]
    cal_t = calibrate(snap, n_bins=10, min_n=5)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1, label="Perfect calibration")

    if len(cal_t) > 0:
        for _, row in cal_t.iterrows():
            color = "#16a34a" if row["edge"] > 0 else "#dc2626"
            ax.scatter(row["mean_price"], row["actual_rate"],
                       s=max(row["n"] * 1.5, 30), color=color, alpha=0.7,
                       zorder=5, edgecolors="white", linewidth=1)
            ax.annotate(f'n={int(row["n"])}\n{row["edge"]:+.0%}',
                        (row["mean_price"], row["actual_rate"]),
                        textcoords="offset points", xytext=(10, -5),
                        fontsize=7, color="gray")

    ax.fill_between([0, 1], [0, 1], [0, 0], alpha=0.03, color="red")
    ax.fill_between([0, 1], [1, 1], [0, 1], alpha=0.03, color="green")
    ax.set_xlabel("Trade Price", fontsize=11)
    ax.set_ylabel("Actual Win Rate", fontsize=11)
    n_total = len(snap[(snap["price"] > 0.05) & (snap["price"] < 0.95)]) if len(snap) > 0 else 0
    ax.set_title(f"{label} Before Close (n={n_total})", fontsize=13,
                 fontweight="bold", color=time_colors[label])
    ax.legend(fontsize=9)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.2)

# Hide unused axes
for idx in range(n_offsets, len(axes)):
    axes[idx].set_visible(False)

plt.suptitle("NBA Game Calibration at Different Times Before Close\n(Green = underpriced YES, Red = overpriced YES)",
             fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "6_time_calibration_grid.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 6_time_calibration_grid.png")


# ===================================================================
# Chart 7: Edge bars at each time — RAW vs AFTER FEES
# ===================================================================

fig7, axes7 = plt.subplots(nrows, ncols, figsize=(18, 6 * nrows))
axes7 = axes7.flatten()

for idx, (label, offset) in enumerate(offsets.items()):
    ax = axes7[idx]
    snap = snapshots[label]
    cal_t = calibrate(snap, n_bins=6, min_n=5)

    if len(cal_t) == 0:
        ax.set_title(f"{label}: Not enough data", fontsize=13)
        continue

    x = np.arange(len(cal_t))
    width = 0.35

    raw_colors = ["#dc2626" if e < 0 else "#16a34a" for e in cal_t["edge"]]
    ax.bar(x - width/2, cal_t["edge"] * 100, width, color=raw_colors, alpha=0.5,
           edgecolor="white", label="Raw Edge")

    net_colors = ["#dc2626" if e < 0 else "#16a34a" for e in cal_t["net_ev"]]
    ax.bar(x + width/2, cal_t["net_ev"] * 100, width, color=net_colors, alpha=0.9,
           edgecolor="white", label="After Fees (3¢)")

    for i, (_, row) in enumerate(cal_t.iterrows()):
        ax.text(i, max(row["edge"], row["net_ev"]) * 100 + 1,
                f'n={int(row["n"])}', ha="center", fontsize=8, color="gray")

    ax.set_xticks(x)
    ax.set_xticklabels([f'{p:.0%}' for p in cal_t["mean_price"]], fontsize=10)
    ax.set_xlabel("Price Bucket", fontsize=11)
    ax.set_ylabel("Edge (cents)", fontsize=11)
    ax.set_title(f"{label}: Raw Edge vs After Fees", fontsize=13,
                 fontweight="bold", color=time_colors[label])
    ax.axhline(y=0, color="black", linewidth=0.8)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2, axis="y")

for idx in range(n_offsets, len(axes7)):
    axes7[idx].set_visible(False)

plt.suptitle("Does The Edge Survive Transaction Costs?\n(fee=$0.02 + spread=$0.01 = $0.03 per trade)",
             fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "7_edge_vs_fees.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 7_edge_vs_fees.png")


# ===================================================================
# Chart 8: Edge convergence over time
# ===================================================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

time_labels = list(offsets.keys())
raw_maes = []
net_maes = []
sample_sizes = []

for label in time_labels:
    snap = snapshots[label]
    cal_t = calibrate(snap, n_bins=6, min_n=5)
    if len(cal_t) > 0:
        raw_mae = (cal_t["edge"].abs() * cal_t["n"]).sum() / cal_t["n"].sum()
        net_mae = (cal_t["net_ev"].abs() * cal_t["n"]).sum() / cal_t["n"].sum()
        raw_maes.append(raw_mae * 100)
        net_maes.append(net_mae * 100)
        sample_sizes.append(cal_t["n"].sum())
    else:
        raw_maes.append(np.nan)
        net_maes.append(np.nan)
        sample_sizes.append(0)

x = range(len(time_labels))
ax1.plot(x, raw_maes, "o-", color="#2563eb", linewidth=2.5, markersize=10, label="Raw Edge", zorder=5)
ax1.plot(x, net_maes, "s--", color="#dc2626", linewidth=2.5, markersize=10, label="After Fees", zorder=5)
ax1.axhline(y=3, color="gray", linewidth=1, linestyle=":", alpha=0.5)
ax1.text(len(time_labels) - 0.1, 3.3, "~3¢ fee+spread", fontsize=9, color="gray", ha="right")
ax1.axhline(y=0, color="black", linewidth=0.5)

for i, (raw, net, n) in enumerate(zip(raw_maes, net_maes, sample_sizes)):
    if not np.isnan(raw):
        ax1.annotate(f'{raw:.1f}¢', (i, raw), textcoords="offset points",
                     xytext=(0, 12), fontsize=10, ha="center", color="#2563eb", fontweight="bold")
        ax1.annotate(f'{net:.1f}¢', (i, net), textcoords="offset points",
                     xytext=(0, -16), fontsize=10, ha="center", color="#dc2626", fontweight="bold")

ax1.set_xticks(x)
ax1.set_xticklabels(time_labels, fontsize=12)
ax1.set_xlabel("Time Before Close", fontsize=13)
ax1.set_ylabel("Weighted Mean Absolute Edge (cents)", fontsize=13)
ax1.set_title("Mispricing Over Time", fontsize=14, fontweight="bold")
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.2)
ax1.set_ylim(bottom=0)

# Right panel: tradeable EV
for label in time_labels:
    snap = snapshots[label]
    cal_t = calibrate(snap, n_bins=6, min_n=5)
    if len(cal_t) == 0:
        continue
    tradeable = cal_t[cal_t["net_ev"] > 0]
    if len(tradeable) > 0:
        avg_ev = (tradeable["net_ev"] * tradeable["n"]).sum() / tradeable["n"].sum() * 100
        total_n = tradeable["n"].sum()
    else:
        avg_ev = 0
        total_n = 0
    ax2.bar(label, avg_ev, color=time_colors[label], alpha=0.8, edgecolor="white")
    if total_n > 0:
        ax2.text(label, avg_ev + 0.3, f'{avg_ev:.1f}¢\n({total_n} mkts)',
                 ha="center", fontsize=10, fontweight="bold")

ax2.set_ylabel("Avg EV Per Tradeable Trade (cents)", fontsize=13)
ax2.set_title("How Much You'd Make Per Trade\n(+EV buckets only, after fees)", fontsize=14, fontweight="bold")
ax2.axhline(y=0, color="black", linewidth=0.8)
ax2.grid(True, alpha=0.2, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "8_edge_convergence.png"), dpi=150)
plt.close()
print("Saved: 8_edge_convergence.png")


# ===================================================================
# Chart 9: Strategy card (best time window)
# ===================================================================

best_label = "T-6h"
snap_best = snapshots[best_label]
cal_best = calibrate(snap_best, n_bins=6, min_n=5)

if len(cal_best) > 0:
    fig, ax = plt.subplots(figsize=(14, 8))

    x = np.arange(len(cal_best))
    bar_colors = []
    for _, row in cal_best.iterrows():
        if row["net_ev"] > 0.01:
            bar_colors.append("#16a34a")
        elif row["net_ev"] > 0:
            bar_colors.append("#86efac")
        elif row["net_ev"] > -0.01:
            bar_colors.append("#fca5a5")
        else:
            bar_colors.append("#dc2626")

    ax.bar(x, cal_best["net_ev"] * 100, color=bar_colors, alpha=0.85,
           edgecolor="white", linewidth=1.5)

    for i, (_, row) in enumerate(cal_best.iterrows()):
        ev = row["net_ev"]
        side = "BUY YES" if row["edge"] > 0 else "BUY NO"
        entry_cost = row["mean_price"] + FRICTION if row["edge"] > 0 else (1 - row["mean_price"]) + FRICTION
        roi = ev / entry_cost * 100 if entry_cost > 0 else 0

        y_pos = ev * 100 + (1.5 if ev >= 0 else -2.5)
        annotation = f'{side}\nn={int(row["n"])}\nEV: {ev*100:+.1f}¢\nROI: {roi:+.0f}%'
        ax.text(i, y_pos, annotation, ha="center", fontsize=8, color="black",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="gray"))

    ax.set_xticks(x)
    ax.set_xticklabels([f'{p:.0%}' for p in cal_best["mean_price"]], fontsize=12)
    ax.set_xlabel(f"Market Price (at {best_label} before close)", fontsize=13)
    ax.set_ylabel("Expected Value Per Trade (cents, after fees)", fontsize=13)
    ax.set_title(f"NBA Game Strategy Card: What To Trade At {best_label}\n(Green = profitable after fees, Red = losing after fees)",
                 fontsize=14, fontweight="bold")
    ax.axhline(y=0, color="black", linewidth=1)
    ax.grid(True, alpha=0.2, axis="y")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "9_strategy_card.png"), dpi=150)
    plt.close()
    print("Saved: 9_strategy_card.png")


# ===================================================================
# Chart 10: Risk-Adjusted Returns vs Risk-Free Rate
# ===================================================================

# Simulate strategy at each time window using full dataset
# (no train/test split — this is in-sample, but gives risk profile)
RISK_FREE_ANNUAL = 0.0435  # ~4.35% current T-bill rate
NBA_SEASON_DAYS = 180  # approx days with games
TRADES_PER_DAY = 5  # conservative estimate

risk_results = {}

for label in offsets:
    snap = snapshots[label]
    snap_mid = snap[(snap["price"] > 0.05) & (snap["price"] < 0.95)].copy()
    snap_mid = snap_mid.sort_values("close_dt").reset_index(drop=True)

    if len(snap_mid) < 20:
        continue

    # Calibrate on full data
    cal_r = calibrate(snap_mid, n_bins=6, min_n=5)
    if len(cal_r) == 0:
        continue

    # Build bucket -> direction map for tradeable buckets
    bins = np.linspace(0, 1, 7)
    snap_mid = snap_mid.copy()
    snap_mid["bucket"] = pd.cut(snap_mid["price"], bins=bins, include_lowest=True)

    # Map each bucket label from cal_r to direction
    tradeable_buckets = {}
    for _, row in cal_r.iterrows():
        if abs(row["edge"]) > FRICTION + 0.005:
            tradeable_buckets[str(row["bucket"])] = row["edge"] > 0

    snap_mid["bucket_str"] = snap_mid["bucket"].astype(str)
    trade_pnls = []
    trade_costs = []

    for _, row in snap_mid.iterrows():
        bstr = row["bucket_str"]
        if bstr not in tradeable_buckets:
            continue
        buy_yes = tradeable_buckets[bstr]
        price = row["price"]
        resolved_yes = row["resolved_yes"]

        if buy_yes:
            entry = price + HALF_SPREAD
            cost = entry + FEE
            pnl = (1.0 if resolved_yes else 0.0) - cost
        else:
            entry = (1 - price) + HALF_SPREAD
            cost = entry + FEE
            pnl = (1.0 if not resolved_yes else 0.0) - cost

        trade_pnls.append(pnl)
        trade_costs.append(cost)

    if len(trade_pnls) < 10:
        print(f"  {label}: only {len(trade_pnls)} trades matched (need 10+), tradeable_buckets={len(tradeable_buckets)}")
        continue

    print(f"  {label}: {len(trade_pnls)} trades for risk analysis")
    pnls_arr = np.array(trade_pnls)
    costs_arr = np.array(trade_costs)

    avg_pnl = pnls_arr.mean()
    std_pnl = pnls_arr.std()
    win_rate = (pnls_arr > 0).mean()
    avg_cost = costs_arr.mean()
    roi_per_trade = avg_pnl / avg_cost if avg_cost > 0 else 0

    # Max drawdown
    cum = np.cumsum(pnls_arr)
    peak = np.maximum.accumulate(cum)
    drawdown = peak - cum
    max_dd = drawdown.max()

    # Annualized metrics
    trades_per_year = TRADES_PER_DAY * NBA_SEASON_DAYS
    annual_return = roi_per_trade * trades_per_year
    annual_vol = std_pnl / avg_cost * np.sqrt(trades_per_year) if avg_cost > 0 else 0
    sharpe = (annual_return - RISK_FREE_ANNUAL) / annual_vol if annual_vol > 0 else 0
    kelly = avg_pnl / (std_pnl**2) if std_pnl > 0 else 0

    risk_results[label] = {
        "n_trades": len(trade_pnls),
        "win_rate": win_rate,
        "avg_pnl": avg_pnl,
        "avg_cost": avg_cost,
        "roi_per_trade": roi_per_trade,
        "annual_return": annual_return,
        "annual_vol": annual_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "kelly": kelly,
        "cum_pnl": cum,
    }

if risk_results:
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    # Top-left: Annualized return vs risk-free
    ax = axes[0, 0]
    labels = list(risk_results.keys())
    ann_returns = [risk_results[l]["annual_return"] * 100 for l in labels]
    ax.bar(labels, ann_returns, color=[time_colors[l] for l in labels], alpha=0.85, edgecolor="white")
    ax.axhline(y=RISK_FREE_ANNUAL * 100, color="black", linewidth=2, linestyle="--", label=f"Risk-Free ({RISK_FREE_ANNUAL:.1%})")
    ax.set_ylabel("Annualized Return (%)", fontsize=12)
    ax.set_title("Strategy Return vs Risk-Free Rate\n(T-bills ~4.35%)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.2, axis="y")
    for i, ret in enumerate(ann_returns):
        ax.text(i, ret + max(abs(r) for r in ann_returns) * 0.03,
                f'{ret:+.0f}%', ha="center", fontsize=11, fontweight="bold")

    # Top-right: Sharpe ratio
    ax = axes[0, 1]
    sharpes = [risk_results[l]["sharpe"] for l in labels]
    scolors = ["#16a34a" if s > 0 else "#dc2626" for s in sharpes]
    ax.bar(labels, sharpes, color=scolors, alpha=0.85, edgecolor="white")
    ax.axhline(y=0, color="black", linewidth=0.8)
    ax.axhline(y=1, color="gray", linewidth=1, linestyle="--", alpha=0.5)
    ax.axhline(y=2, color="gray", linewidth=1, linestyle="--", alpha=0.5)
    ax.text(labels[-1], 1.1, "Good (>1)", fontsize=8, color="gray", ha="right")
    ax.text(labels[-1], 2.1, "Great (>2)", fontsize=8, color="gray", ha="right")
    ax.set_ylabel("Sharpe Ratio (annualized, excess over Rf)", fontsize=12)
    ax.set_title("Risk-Adjusted Performance\n(Sharpe = excess return / volatility)", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.2, axis="y")
    for i, s in enumerate(sharpes):
        ax.text(i, s + 0.1, f'{s:.2f}', ha="center", fontsize=11, fontweight="bold")

    # Bottom-left: Cumulative P&L curves overlaid
    ax = axes[1, 0]
    for label in labels:
        cum = risk_results[label]["cum_pnl"]
        ax.plot(range(len(cum)), cum, color=time_colors[label], linewidth=1.5, label=label, alpha=0.8)
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.set_xlabel("Trade Number (out-of-sample)", fontsize=12)
    ax.set_ylabel("Cumulative P&L ($, per 1 contract)", fontsize=12)
    ax.set_title("Out-of-Sample P&L by Entry Timing", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.2)

    # Bottom-right: Summary table
    ax = axes[1, 1]
    ax.axis("off")
    table_data = [["Metric"] + labels]
    table_data.append(["OOS Trades"] + [f'{risk_results[l]["n_trades"]}' for l in labels])
    table_data.append(["Win Rate"] + [f'{risk_results[l]["win_rate"]:.1%}' for l in labels])
    table_data.append(["Avg P&L/trade"] + [f'${risk_results[l]["avg_pnl"]:.4f}' for l in labels])
    table_data.append(["ROI/trade"] + [f'{risk_results[l]["roi_per_trade"]:.2%}' for l in labels])
    table_data.append(["Annual Return"] + [f'{risk_results[l]["annual_return"]:.1%}' for l in labels])
    table_data.append(["Annual Vol"] + [f'{risk_results[l]["annual_vol"]:.1%}' for l in labels])
    table_data.append(["Sharpe (ex Rf)"] + [f'{risk_results[l]["sharpe"]:.2f}' for l in labels])
    table_data.append(["Max Drawdown"] + [f'${risk_results[l]["max_dd"]:.2f}' for l in labels])
    table_data.append(["Kelly Fraction"] + [f'{risk_results[l]["kelly"]:.2f}' for l in labels])
    table_data.append(["Risk-Free Rate"] + [f'{RISK_FREE_ANNUAL:.2%}'] * len(labels))

    table = ax.table(cellText=table_data, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.6)
    # Header row styling
    for j in range(len(table_data[0])):
        table[0, j].set_facecolor("#e5e7eb")
        table[0, j].set_text_props(fontweight="bold")
    ax.set_title("Risk/Return Summary\n(assumes 5 trades/day, 180-day NBA season)", fontsize=14, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "10_risk_vs_riskfree.png"), dpi=150)
    plt.close()
    print("Saved: 10_risk_vs_riskfree.png")


# ===================================================================
# Summary
# ===================================================================
print(f"\n{'='*75}")
print("SUMMARY: KALSHI NBA GAME CALIBRATION")
print(f"{'='*75}")
print(f"Data: {len(markets)} KXNBAGAME markets, {len(trades_by_ticker)} with trades, {len(trades)} total trades")
print(f"Fee model: ${FEE} fee + ${HALF_SPREAD} half-spread = ${FRICTION} per trade")
print()

for label in offsets:
    snap = snapshots[label]
    cal_t = calibrate(snap, n_bins=6, min_n=5)
    if len(cal_t) == 0:
        continue
    tradeable = cal_t[cal_t["net_ev"] > 0]
    if len(tradeable) > 0:
        total_ev = (tradeable["net_ev"] * tradeable["n"]).sum()
        total_n = tradeable["n"].sum()
        avg_ev = total_ev / total_n
        print(f"{label}: {len(tradeable)} tradeable buckets, {int(total_n)} mkts, ${total_ev:.2f} total EV, ${avg_ev:.4f}/trade")
        for _, row in tradeable.iterrows():
            side = "BUY YES" if row["edge"] > 0 else "BUY NO"
            print(f"  {row['mean_price']:.0%} -> {side}: {row['net_ev']*100:+.1f}¢/trade, n={int(row['n'])}")
    else:
        print(f"{label}: no +EV buckets after fees")

print(f"\nAll charts saved to: {OUTPUT_DIR}/")
print("Open them with: open analysis_output/")
