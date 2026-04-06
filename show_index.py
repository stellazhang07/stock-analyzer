import pandas as pd
from datetime import datetime

# 读取沪深300指数数据
df = pd.read_parquet('data/indices/000300.parquet')
print("="*60)
print("沪深300指数数据")
print("="*60)
print(f"数据范围: {df['date'].min()} 至 {df['date'].max()}")
print(f"数据条数: {len(df)}")
print("\n最近10个交易日:")
print(df.tail(10)[['date', 'close']].to_string(index=False))

# 计算20日涨跌幅
if len(df) >= 20:
    last_close = df['close'].iloc[-1]
    close_20d_ago = df['close'].iloc[-21]
    pct_20d = (last_close - close_20d_ago) / close_20d_ago * 100
    print(f"\n20日涨跌幅: {pct_20d:.2f}%")

# 计算今日涨跌幅
if len(df) >= 2:
    yesterday_close = df['close'].iloc[-2]
    today_pct = (last_close - yesterday_close) / yesterday_close * 100
    print(f"今日涨跌幅: {today_pct:.2f}%")

# 计算RSI（最近14天）
if len(df) >= 15:
    close_prices = df['close'].values
    gains = []
    losses = []
    for i in range(1, 15):
        change = close_prices[-i] - close_prices[-i-1]
        if change > 0:
            gains.append(change)
            losses.append(0)
        else:
            gains.append(0)
            losses.append(abs(change))
    avg_gain = sum(gains) / 14
    avg_loss = sum(losses) / 14
    if avg_loss == 0:
        rsi = 100
    else:
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
    print(f"RSI(14): {rsi:.1f}")
