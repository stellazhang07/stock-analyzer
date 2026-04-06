import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from config import TUSHARE_TOKEN
import tushare as ts

ts.set_token(TUSHARE_TOKEN)
pro = ts.pro_api()

print("使用 index_weight 获取指数成分股...\n")

# 获取全市场股票名称映射
print("加载股票名称映射...")
stock_names = {}
try:
    stocks = pro.stock_basic(exchange="", list_status="L", fields="ts_code,name")
    for _, row in stocks.iterrows():
        code = row["ts_code"].replace(".SH", "").replace(".SZ", "")
        stock_names[code] = row["name"]
    print(f"   ✅ 加载 {len(stock_names)} 只股票名称")
except Exception as e:
    print(f"   ⚠️ 加载失败: {e}")

# 获取沪深300成分股
print("\n1. 获取沪深300成分股...")
try:
    df = pro.index_weight(index_code="000300.SH")
    if df is not None and len(df) > 0:
        df_unique = df.drop_duplicates(subset=["con_code"]).copy()
        df_unique["code"] = df_unique["con_code"].str.replace(".SH", "").str.replace(".SZ", "")
        df_unique["name"] = df_unique["code"].map(stock_names).fillna(df_unique["code"])
        hs300 = df_unique[["code", "name", "weight"]].copy()
        print(f"   ✅ 成功！获取 {len(hs300)} 只成分股")
        print("   示例:")
        for _, row in hs300.head(5).iterrows():
            print(f"     - {row['code']} {row['name']} 权重: {row['weight']}%")
        
        from src.data_manager import DataManager
        manager = DataManager()
        manager.save_stock_list("hs300", hs300[["code", "name"]])
        print(f"   ✅ 已保存到股票池")
    else:
        print("   ❌ 获取失败")
except Exception as e:
    print(f"   ❌ 失败: {e}")

# 获取中证500成分股
print("\n2. 获取中证500成分股...")
try:
    df = pro.index_weight(index_code="000905.SH")
    if df is not None and len(df) > 0:
        df_unique = df.drop_duplicates(subset=["con_code"]).copy()
        df_unique["code"] = df_unique["con_code"].str.replace(".SH", "").str.replace(".SZ", "")
        df_unique["name"] = df_unique["code"].map(stock_names).fillna(df_unique["code"])
        zz500 = df_unique[["code", "name", "weight"]].copy()
        print(f"   ✅ 成功！获取 {len(zz500)} 只成分股")
        
        from src.data_manager import DataManager
        manager = DataManager()
        manager.save_stock_list("zz500", zz500[["code", "name"]])
        print(f"   ✅ 已保存到股票池")
    else:
        print("   ❌ 获取失败")
except Exception as e:
    print(f"   ❌ 失败: {e}")

# 获取创业板指成分股
print("\n3. 获取创业板指成分股...")
try:
    df = pro.index_weight(index_code="399006.SZ")
    if df is not None and len(df) > 0:
        df_unique = df.drop_duplicates(subset=["con_code"]).copy()
        df_unique["code"] = df_unique["con_code"].str.replace(".SH", "").str.replace(".SZ", "")
        df_unique["name"] = df_unique["code"].map(stock_names).fillna(df_unique["code"])
        cyb = df_unique[["code", "name", "weight"]].copy()
        print(f"   ✅ 成功！获取 {len(cyb)} 只成分股")
        
        from src.data_manager import DataManager
        manager = DataManager()
        manager.save_stock_list("cyb", cyb[["code", "name"]])
        print(f"   ✅ 已保存到股票池")
    else:
        print("   ❌ 获取失败")
except Exception as e:
    print(f"   ❌ 失败: {e}")

print("\n" + "="*60)
print("股票池创建完成！")
print("="*60)

# 显示所有股票池文件
from src.data_manager import DataManager
manager = DataManager()
print("\n当前股票池文件:")
for f in manager.data_dir.glob("stock_list_*.parquet"):
    df = pd.read_parquet(f)
    print(f"  - {f.name}: {len(df)} 只")
