"""
Fast scanner: find calibration edges across ALL 1M+ Kalshi markets.
Uses pandas vectorized ops instead of row-by-row Python.
"""
import sqlite3
import numpy as np
import pandas as pd

DB_PATH = "kalshi_nba.db"

conn = sqlite3.connect(DB_PATH)

print("Loading all markets...")
df = pd.read_sql_query("""
    SELECT ticker, result, last_price_dollars as price, volume
    FROM markets
    WHERE result IN ('yes', 'no')
      AND last_price_dollars IS NOT NULL
      AND volume > 0
""", conn)
conn.close()

df["resolved_yes"] = (df["result"] == "yes").astype(int)
df["prefix"] = df["ticker"].str.split("-").str[0]

print(f"Loaded {len(df):,} settled markets across {df['prefix'].nunique()} categories")

# Filter to mid-range prices (not settled to 0/1)
mid = df[(df["price"] > 0.05) & (df["price"] < 0.95)].copy()
print(f"Markets with price in 5-95% range: {len(mid):,}")

# Category summary
cat_summary = mid.groupby("prefix").agg(
    n=("price", "count"),
    total_vol=("volume", "sum"),
    avg_price=("price", "mean"),
    yes_rate=("resolved_yes", "mean"),
).reset_index()
cat_summary = cat_summary.sort_values("n", ascending=False)

print(f"\n{'='*80}")
print("ALL CATEGORIES WITH 100+ IN-RANGE MARKETS")
print(f"{'='*80}")
print(f"\n{'Category':<20} {'Markets':>8} {'Volume':>14} {'Avg Price':>10} {'Yes Rate':>9}")
print("-" * 65)
for _, row in cat_summary[cat_summary["n"] >= 100].iterrows():
    print(f"{row['prefix']:<20} {int(row['n']):>8,} {row['total_vol']:>14,.0f} "
          f"{row['avg_price']:>10.3f} {row['yes_rate']:>8.1%}")

# Calibration analysis per category
print(f"\n{'='*80}")
print("CALIBRATION ANALYSIS — EDGE BY CATEGORY")
print(f"{'='*80}")

FRICTION = 0.03
bins = np.linspace(0, 1, 11)

results = []

for prefix, group in mid.groupby("prefix"):
    if len(group) < 100:
        continue

    group = group.copy()
    group["bucket"] = pd.cut(group["price"], bins=bins, include_lowest=True)

    cal = group.groupby("bucket", observed=True).agg(
        P=("price", "mean"),
        Q=("resolved_yes", "mean"),
        n=("resolved_yes", "count"),
        vol=("volume", "sum"),
    ).reset_index()
    cal = cal[cal["n"] >= 5]

    if len(cal) == 0:
        continue

    cal["edge"] = cal["Q"] - cal["P"]

    wmae = (cal["edge"].abs() * cal["n"]).sum() / cal["n"].sum()
    total_n = cal["n"].sum()
    total_vol = cal["vol"].sum()

    # Favorite vs longshot bias
    favs = cal[cal["P"] > 0.5]
    longs = cal[cal["P"] <= 0.5]

    fav_edge = (favs["edge"] * favs["n"]).sum() / favs["n"].sum() if len(favs) > 0 and favs["n"].sum() > 0 else 0
    long_edge = (longs["edge"] * longs["n"]).sum() / longs["n"].sum() if len(longs) > 0 and longs["n"].sum() > 0 else 0

    # Count tradeable buckets (edge > friction)
    tradeable_buckets = cal[cal["edge"].abs() > FRICTION]
    n_tradeable = len(tradeable_buckets)
    tradeable_n = tradeable_buckets["n"].sum() if n_tradeable > 0 else 0

    # Net EV for tradeable buckets
    net_ev = 0
    for _, row in tradeable_buckets.iterrows():
        if row["edge"] > 0:
            ev = row["Q"] - (row["P"] + FRICTION)
        else:
            ev = (1 - row["Q"]) - ((1 - row["P"]) + FRICTION)
        net_ev += ev * row["n"]

    bias_parts = []
    if abs(fav_edge) > 0.01:
        d = "underpriced" if fav_edge > 0 else "overpriced"
        bias_parts.append(f"Favs {d} ({fav_edge:+.1%})")
    if abs(long_edge) > 0.01:
        d = "underpriced" if long_edge > 0 else "overpriced"
        bias_parts.append(f"Longs {d} ({long_edge:+.1%})")
    bias = " | ".join(bias_parts) if bias_parts else "Well calibrated"

    results.append({
        "prefix": prefix,
        "n": int(total_n),
        "wmae": wmae,
        "wmae_cents": wmae * 100,
        "volume": total_vol,
        "fav_edge": fav_edge,
        "long_edge": long_edge,
        "bias": bias,
        "n_tradeable": n_tradeable,
        "tradeable_n": int(tradeable_n),
        "net_ev": net_ev,
        "buckets": cal,
    })

rdf = pd.DataFrame([{k: v for k, v in r.items() if k != "buckets"} for r in results])
rdf = rdf.sort_values("wmae", ascending=False)

print(f"\n{'Rank':<5} {'Category':<18} {'Markets':>8} {'Edge(c)':>8} {'Tradeable':>10} "
      f"{'Net EV($)':>10} {'Volume':>14}  Bias")
print("-" * 120)

for i, (_, row) in enumerate(rdf.iterrows()):
    flag = " ***" if row["wmae_cents"] > 3 else ""
    print(f"{i+1:<5} {row['prefix']:<18} {row['n']:>8,} {row['wmae_cents']:>7.1f}c "
          f"{row['n_tradeable']:>4} bkts/{row['tradeable_n']:>5} mkts "
          f"${row['net_ev']:>9.2f} {row['volume']:>14,.0f}  {row['bias']}{flag}")

# Detailed breakdown of top edge categories
print(f"\n{'='*80}")
print("DETAILED BREAKDOWN — CATEGORIES WITH EDGE > 3 CENTS")
print(f"{'='*80}")

for r in sorted(results, key=lambda x: -x["wmae"]):
    if r["wmae_cents"] <= 3:
        break

    print(f"\n{'─'*60}")
    print(f"  {r['prefix']}  |  {r['n']:,} markets  |  Edge: {r['wmae_cents']:.1f}¢  |  Vol: {r['volume']:,.0f}")
    print(f"  Bias: {r['bias']}")
    print(f"  Net EV (tradeable buckets after fees): ${r['net_ev']:.2f}")
    print(f"{'─'*60}")

    cal = r["buckets"]
    print(f"  {'Price':>8} {'Actual':>8} {'Edge':>8} {'Edge(c)':>8} {'N':>6} {'Signal':>12}")
    for _, row in cal.iterrows():
        ec = row["edge"] * 100
        if abs(ec) > 3:
            signal = "BUY YES" if row["edge"] > 0 else "BUY NO"
            marker = " <=="
        else:
            signal = ""
            marker = ""
        print(f"  {row['P']:>8.3f} {row['Q']:>8.3f} {row['edge']:>+8.3f} {ec:>+7.1f}c {int(row['n']):>6} {signal:>12}{marker}")

# Executive summary
tradeable = rdf[rdf["wmae_cents"] > 3]
print(f"\n{'='*80}")
print("EXECUTIVE SUMMARY")
print(f"{'='*80}")
print(f"\nCategories analyzed: {len(results)}")
print(f"Categories with edge > 3¢: {len(tradeable)}")
print(f"Total tradeable markets: {tradeable['tradeable_n'].sum():,}")
print(f"Total net EV (all tradeable): ${tradeable['net_ev'].sum():.2f}")

if len(tradeable) > 0:
    print(f"\nTop opportunities:")
    for _, row in tradeable.head(10).iterrows():
        print(f"  {row['prefix']:<18} {row['wmae_cents']:.1f}¢ edge | {row['n']:,} markets | "
              f"${row['net_ev']:.2f} net EV | {row['bias']}")

print("\nDone.")
