import pandas as pd
from pathlib import Path
from datetime import datetime

data_dir = Path("E:/tare project/traedeepv1/data/indices")

print("="*60)
print("指数数据文件状态")
print("="*60)

for code, name in [("000300", "沪深300"), ("000905", "中证500"), ("399006", "创业板指")]:
    file_path = data_dir / f"{code}.parquet"
    if file_path.exists():
        mtime = datetime.fromtimestamp(file_path.stat().st_mtime)
        df = pd.read_parquet(file_path)
        last_date = df["date"].max()
        
        print(f"\n{name} ({code}):")
        print(f"  文件修改时间: {mtime.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"  数据最后日期: {last_date.strftime('%Y-%m-%d')}")
        print(f"  数据条数: {len(df)}")
        
        if len(df) >= 5:
            last_5 = df.tail(5)
            print("  最近5日收盘价:")
            for _, row in last_5.iterrows():
                print(f"    {row['date'].strftime('%Y-%m-%d')}: {row['close']:.2f}")
    else:
        print(f"\n{name}: 文件不存在")

print("\n" + "="*60)
print("请在更新指数数据后再次运行此命令对比")
print("="*60)
