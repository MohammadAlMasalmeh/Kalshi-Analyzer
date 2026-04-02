"""
Generate calibration and EV charts using trade-price snapshots at T-30m, T-1h, T-6h, T-24h.
Uses all available trade data. Shows raw edge AND edge after fees.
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

conn = sqlite3.connect(DB_PATH)

markets = pd.read_sql_query("""
    SELECT m.ticker, m.result, m.close_time, m.volume
    FROM markets m
    WHERE m.result IN ('yes', 'no') AND m.volume > 0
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
trades["created_dt"] = pd.to_datetime(trades["created_time"], utc=True, errors="coerce")
trades = trades.dropna(subset=["created_dt", "price_dollars"])
trades_by_ticker = {t: g.sort_values("created_dt") for t, g in trades.groupby("ticker")}

print(f"Loaded {len(markets)} markets, {len(trades_by_ticker)} tickers with trades, {len(trades)} total trades")

FEE = 0.02
HALF_SPREAD = 0.01
FRICTION = FEE + HALF_SPREAD

offsets = {
    "T-24h": timedelta(hours=24),
    "T-6h": timedelta(hours=6),
    "T-1h": timedelta(hours=1),
    "T-30m": timedelta(minutes=30),
}


def get_snapshot(markets_df, offset_td):
    rows = []
    for _, m in markets_df.iterrows():
        if pd.isna(m["close_dt"]):
            continue
        ticker = m["ticker"]
        if ticker not in trades_by_ticker:
            continue
        cutoff = m["close_dt"] - offset_td
        tt = trades_by_ticker[ticker]
        before = tt[tt["created_dt"] <= cutoff]
        if len(before) == 0:
            continue
        price = before.iloc[-1]["price_dollars"]
        if price is None or np.isnan(price):
            continue
        rows.append({"price": price, "resolved_yes": m["resolved_yes"]})
    return pd.DataFrame(rows)


def calibrate(df, n_bins=6, min_n=10):
    df2 = df[(df["price"] > 0.05) & (df["price"] < 0.95)].copy()
    if len(df2) < 20:
        return pd.DataFrame()
    bins = np.linspace(0, 1, n_bins)
    df2["bucket"] = pd.cut(df2["price"], bins=bins, include_lowest=True)
    cal = df2.groupby("bucket", observed=True).agg(
        P=("price", "mean"),
        Q=("resolved_yes", "mean"),
        n=("resolved_yes", "count")
    ).reset_index()
    cal = cal[cal["n"] >= min_n]
    cal["raw_edge"] = cal["Q"] - cal["P"]
    # EV after fees
    evs = []
    for _, row in cal.iterrows():
        if row["raw_edge"] < 0:
            ev = (1 - row["Q"]) - ((1 - row["P"]) + FRICTION)
        else:
            ev = row["Q"] - (row["P"] + FRICTION)
        evs.append(ev)
    cal["net_ev"] = evs
    return cal


print("\nReconstructing price snapshots...")
snapshots = {}
for label, offset in offsets.items():
    snapshots[label] = get_snapshot(markets, offset)
    n = len(snapshots[label])
    n_mid = len(snapshots[label][(snapshots[label]["price"] > 0.05) & (snapshots[label]["price"] < 0.95)])
    print(f"  {label}: {n} total, {n_mid} in 5-95% range")


# ===================================================================
# Chart 6: 2x2 Calibration Grid
# ===================================================================

fig, axes = plt.subplots(2, 2, figsize=(16, 14))
axes = axes.flatten()
time_colors = {"T-24h": "#7c3aed", "T-6h": "#2563eb", "T-1h": "#f59e0b", "T-30m": "#dc2626"}

for idx, (label, offset) in enumerate(offsets.items()):
    ax = axes[idx]
    df = snapshots[label]
    cal = calibrate(df, n_bins=11, min_n=5)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1, label="Perfect calibration")

    if len(cal) > 0:
        for _, row in cal.iterrows():
            color = "#16a34a" if row["raw_edge"] > 0 else "#dc2626"
            ax.scatter(row["P"], row["Q"],
                       s=max(row["n"] * 1.5, 30), color=color, alpha=0.7,
                       zorder=5, edgecolors="white", linewidth=1)
            ax.annotate(f'n={int(row["n"])}\n{row["raw_edge"]:+.0%}',
                        (row["P"], row["Q"]),
                        textcoords="offset points", xytext=(10, -5),
                        fontsize=7, color="gray")

    ax.fill_between([0, 1], [0, 1], [0, 0], alpha=0.03, color="red")
    ax.fill_between([0, 1], [1, 1], [0, 1], alpha=0.03, color="green")
    ax.set_xlabel("Trade Price", fontsize=11)
    ax.set_ylabel("Actual Win Rate", fontsize=11)
    n_total = len(df[(df["price"] > 0.05) & (df["price"] < 0.95)])
    ax.set_title(f"{label} Before Close (n={n_total})", fontsize=13,
                 fontweight="bold", color=time_colors[label])
    ax.legend(fontsize=9)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.2)

plt.suptitle("NBA Market Calibration at Different Times Before Close\n(Green = underpriced YES, Red = overpriced YES)",
             fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "6_time_calibration_grid.png"), dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved: 6_time_calibration_grid.png")


# ===================================================================
# Chart 7: Edge bars at each time — RAW vs AFTER FEES
# ===================================================================

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()

for idx, (label, offset) in enumerate(offsets.items()):
    ax = axes[idx]
    df = snapshots[label]
    cal = calibrate(df, n_bins=6, min_n=5)

    if len(cal) == 0:
        ax.set_title(f"{label}: Not enough data", fontsize=13)
        continue

    x = np.arange(len(cal))
    width = 0.35

    # Raw edge bars
    raw_colors = ["#dc2626" if e < 0 else "#16a34a" for e in cal["raw_edge"]]
    ax.bar(x - width/2, cal["raw_edge"] * 100, width, color=raw_colors, alpha=0.5,
           edgecolor="white", label="Raw Edge")

    # Net EV bars (after fees)
    net_colors = ["#dc2626" if e < 0 else "#16a34a" for e in cal["net_ev"]]
    ax.bar(x + width/2, cal["net_ev"] * 100, width, color=net_colors, alpha=0.9,
           edgecolor="white", label="After Fees (3¢)")

    for i, (_, row) in enumerate(cal.iterrows()):
        ax.text(i, max(row["raw_edge"], row["net_ev"]) * 100 + 1,
                f'n={int(row["n"])}', ha="center", fontsize=8, color="gray")

    ax.set_xticks(x)
    ax.set_xticklabels([f'{p:.0%}' for p in cal["P"]], fontsize=10)
    ax.set_xlabel("Price Bucket", fontsize=11)
    ax.set_ylabel("Edge (cents)", fontsize=11)
    ax.set_title(f"{label}: Raw Edge vs After Fees", fontsize=13,
                 fontweight="bold", color=time_colors[label])
    ax.axhline(y=0, color="black", linewidth=0.8)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2, axis="y")

plt.suptitle("Does The Edge Survive Transaction Costs?\n(fee=$0.02 + spread=$0.01 = $0.03 per trade)",
             fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "7_edge_vs_fees.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 7_edge_vs_fees.png")


# ===================================================================
# Chart 8: Edge convergence over time + EV convergence
# ===================================================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

time_labels = list(offsets.keys())
raw_maes = []
net_maes = []
sample_sizes = []

for label in time_labels:
    df = snapshots[label]
    cal = calibrate(df, n_bins=6, min_n=5)
    if len(cal) > 0:
        raw_mae = (cal["raw_edge"].abs() * cal["n"]).sum() / cal["n"].sum()
        net_mae = (cal["net_ev"].abs() * cal["n"]).sum() / cal["n"].sum()
        raw_maes.append(raw_mae * 100)
        net_maes.append(net_mae * 100)
        sample_sizes.append(cal["n"].sum())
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

# Right panel: tradeable EV per bucket at each time
for label in time_labels:
    df = snapshots[label]
    cal = calibrate(df, n_bins=6, min_n=5)
    if len(cal) == 0:
        continue
    tradeable = cal[cal["net_ev"] > 0]
    if len(tradeable) > 0:
        avg_ev = (tradeable["net_ev"] * tradeable["n"]).sum() / tradeable["n"].sum() * 100
        total_n = tradeable["n"].sum()
    else:
        avg_ev = 0
        total_n = 0
    ax2.bar(label, avg_ev, color=time_colors[label], alpha=0.8, edgecolor="white")
    if total_n > 0:
        ax2.text(label, avg_ev + 0.3, f'{avg_ev:.1f}¢\n({total_n} trades)',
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
# Chart 9: The Money Chart — per-bucket strategy with EV and confidence
# ===================================================================

fig, ax = plt.subplots(figsize=(14, 8))

# Use T-6h as the "best" trading window
best_label = "T-6h"
df = snapshots[best_label]
cal = calibrate(df, n_bins=6, min_n=5)

if len(cal) > 0:
    x = np.arange(len(cal))

    bar_colors = []
    for _, row in cal.iterrows():
        if row["net_ev"] > 0.01:
            bar_colors.append("#16a34a")  # strong +EV
        elif row["net_ev"] > 0:
            bar_colors.append("#86efac")  # weak +EV
        elif row["net_ev"] > -0.01:
            bar_colors.append("#fca5a5")  # weak -EV
        else:
            bar_colors.append("#dc2626")  # strong -EV

    bars = ax.bar(x, cal["net_ev"] * 100, color=bar_colors, alpha=0.85,
                  edgecolor="white", linewidth=1.5)

    for i, (_, row) in enumerate(cal.iterrows()):
        P, Q, n, ev = row["P"], row["Q"], int(row["n"]), row["net_ev"]
        side = "BUY YES" if row["raw_edge"] > 0 else "BUY NO"

        # Wilson 95% CI on the win rate
        z = 1.96
        if row["raw_edge"] > 0:
            p_hat = Q
        else:
            p_hat = 1 - Q
        ci_low = (p_hat + z**2/(2*n) - z*np.sqrt(p_hat*(1-p_hat)/n + z**2/(4*n**2))) / (1 + z**2/n)
        ci_high = (p_hat + z**2/(2*n) + z*np.sqrt(p_hat*(1-p_hat)/n + z**2/(4*n**2))) / (1 + z**2/n)

        y_pos = ev * 100 + (1.5 if ev >= 0 else -2.5)
        annotation = f'{side}\nn={n}\nEV: {ev*100:+.1f}¢\nROI: {ev/(row["P"]+FRICTION if row["raw_edge"]>0 else (1-row["P"])+FRICTION)*100:+.0f}%'
        ax.text(i, y_pos, annotation, ha="center", fontsize=8, color="black",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="gray"))

    ax.set_xticks(x)
    ax.set_xticklabels([f'{p:.0%}' for p in cal["P"]], fontsize=12)

ax.set_xlabel("Market Price (at T-6h before close)", fontsize=13)
ax.set_ylabel("Expected Value Per Trade (cents, after fees)", fontsize=13)
ax.set_title(f"NBA Strategy Card: What To Trade At {best_label}\n(Green = profitable after fees, Red = losing after fees)",
             fontsize=14, fontweight="bold")
ax.axhline(y=0, color="black", linewidth=1)
ax.grid(True, alpha=0.2, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "9_strategy_card.png"), dpi=150)
plt.close()
print("Saved: 9_strategy_card.png")


# ===================================================================
# Print summary
# ===================================================================
print(f"\n{'='*75}")
print("SUMMARY: WHERE'S THE MONEY?")
print(f"{'='*75}")
print(f"Data: {len(trades_by_ticker)} tickers with trade data, {len(trades)} total trades")
print(f"Fee model: ${FEE} fee + ${HALF_SPREAD} half-spread = ${FRICTION} per trade")
print()

for label in offsets:
    df = snapshots[label]
    cal = calibrate(df, n_bins=6, min_n=5)
    if len(cal) == 0:
        continue
    tradeable = cal[cal["net_ev"] > 0]
    if len(tradeable) > 0:
        total_ev = (tradeable["net_ev"] * tradeable["n"]).sum()
        total_n = tradeable["n"].sum()
        avg_ev = total_ev / total_n
        print(f"{label}: {len(tradeable)} tradeable buckets, {total_n} trades, ${total_ev:.2f} total EV, ${avg_ev:.4f}/trade")
        for _, row in tradeable.iterrows():
            side = "BUY YES" if row["raw_edge"] > 0 else "BUY NO"
            print(f"  {row['P']:.0%} -> {side}: {row['net_ev']*100:+.1f}¢/trade, n={int(row['n'])}")
    else:
        print(f"{label}: no +EV buckets after fees")

print(f"\nAll charts saved to: {OUTPUT_DIR}/")
