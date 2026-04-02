"""
Quick Data Explorer
Run after collect_data.py to see what we got and spot-check the data.

Usage: python explore_data.py
"""

import sqlite3
import pandas as pd

DB_PATH = "kalshi_nba.db"

def main():
    conn = sqlite3.connect(DB_PATH)
    
    # ---------------------------------------------------------------
    # Basic counts
    # ---------------------------------------------------------------
    market_count = conn.execute("SELECT COUNT(*) FROM markets").fetchone()[0]
    settled_count = conn.execute("SELECT COUNT(*) FROM markets WHERE result IS NOT NULL").fetchone()[0]
    yes_count = conn.execute("SELECT COUNT(*) FROM markets WHERE result='yes'").fetchone()[0]
    no_count = conn.execute("SELECT COUNT(*) FROM markets WHERE result='no'").fetchone()[0]
    
    print(f"Total markets: {market_count}")
    print(f"Settled with result: {settled_count}")
    print(f"  YES: {yes_count}")
    print(f"  NO:  {no_count}")
    
    # ---------------------------------------------------------------
    # Sample markets
    # ---------------------------------------------------------------
    print("\n--- Sample Markets (top 10 by volume) ---")
    df = pd.read_sql_query("""
        SELECT ticker, title, result, last_price_dollars, volume, settlement_ts
        FROM markets
        WHERE result IS NOT NULL AND volume > 0
        ORDER BY volume DESC
        LIMIT 10
    """, conn)
    print(df.to_string(index=False))
    
    # ---------------------------------------------------------------
    # Series/category distribution  
    # ---------------------------------------------------------------
    print("\n--- Markets by Series Ticker ---")
    series_dist = pd.read_sql_query("""
        SELECT 
            SUBSTR(ticker, 1, INSTR(ticker, '-') - 1) as series_prefix,
            COUNT(*) as count,
            SUM(CASE WHEN result='yes' THEN 1 ELSE 0 END) as yes_count,
            AVG(volume) as avg_volume
        FROM markets
        WHERE result IS NOT NULL
        GROUP BY series_prefix
        ORDER BY count DESC
        LIMIT 15
    """, conn)
    print(series_dist.to_string(index=False))
    
    # ---------------------------------------------------------------
    # Quick calibration sanity check
    # ---------------------------------------------------------------
    print("\n--- Quick Calibration Check ---")
    cal = pd.read_sql_query("""
        SELECT 
            CASE 
                WHEN last_price_dollars < 0.20 THEN '0.00-0.20'
                WHEN last_price_dollars < 0.40 THEN '0.20-0.40'
                WHEN last_price_dollars < 0.60 THEN '0.40-0.60'
                WHEN last_price_dollars < 0.80 THEN '0.60-0.80'
                ELSE '0.80-1.00'
            END as price_bucket,
            COUNT(*) as n,
            AVG(last_price_dollars) as avg_price,
            AVG(CASE WHEN result='yes' THEN 1.0 ELSE 0.0 END) as actual_yes_rate,
            AVG(CASE WHEN result='yes' THEN 1.0 ELSE 0.0 END) - AVG(last_price_dollars) as edge
        FROM markets
        WHERE result IN ('yes', 'no') AND last_price_dollars IS NOT NULL
        GROUP BY price_bucket
        ORDER BY price_bucket
    """, conn)
    print(cal.to_string(index=False))
    
    # ---------------------------------------------------------------
    # Candlestick coverage
    # ---------------------------------------------------------------
    candle_count = conn.execute("SELECT COUNT(*) FROM candlesticks").fetchone()[0]
    candle_markets = conn.execute("SELECT COUNT(DISTINCT ticker) FROM candlesticks").fetchone()[0]
    trade_count = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
    trade_markets = conn.execute("SELECT COUNT(DISTINCT ticker) FROM trades").fetchone()[0]
    
    print(f"\n--- Data Coverage ---")
    print(f"Candlesticks: {candle_count} rows across {candle_markets} markets")
    print(f"Trades: {trade_count} rows across {trade_markets} markets")
    
    # ---------------------------------------------------------------
    # Check for the Lakers specifically (user's example)
    # ---------------------------------------------------------------
    print("\n--- Lakers Markets ---")
    lakers = pd.read_sql_query("""
        SELECT ticker, title, result, last_price_dollars, volume
        FROM markets
        WHERE (title LIKE '%Lakers%' OR title LIKE '%Los Angeles L%')
          AND result IS NOT NULL
        ORDER BY settlement_ts DESC
        LIMIT 10
    """, conn)
    if len(lakers) > 0:
        print(lakers.to_string(index=False))
        
        lakers_80 = pd.read_sql_query("""
            SELECT COUNT(*) as total,
                   SUM(CASE WHEN result='yes' THEN 1 ELSE 0 END) as won,
                   AVG(last_price_dollars) as avg_price,
                   AVG(CASE WHEN result='yes' THEN 1.0 ELSE 0.0 END) as actual_win_rate
            FROM markets
            WHERE (title LIKE '%Lakers%' OR title LIKE '%Los Angeles L%')
              AND result IS NOT NULL
              AND last_price_dollars BETWEEN 0.70 AND 0.90
        """, conn)
        if lakers_80.iloc[0]["total"] > 0:
            row = lakers_80.iloc[0]
            print(f"\nLakers markets priced $0.70-$0.90:")
            print(f"  Games: {int(row['total'])}")
            print(f"  Won: {int(row['won'])}")
            print(f"  Avg price: ${row['avg_price']:.3f}")
            print(f"  Actual win rate: {row['actual_win_rate']:.3f}")
            print(f"  Edge: {row['actual_win_rate'] - row['avg_price']:+.3f}")
    else:
        print("No Lakers markets found yet.")
    
    conn.close()


if __name__ == "__main__":
    main()
