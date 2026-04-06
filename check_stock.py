import pandas as pd
from src.data_manager import DataManager

manager = DataManager()
stock_list = manager.get_stock_list()

print("="*60)
print("股票代码检查")
print("="*60)

# 查找包含235的代码
result = stock_list[stock_list['code'].str.contains('235', na=False)]
print(f'\n包含"235"的股票:')
if len(result) > 0:
    print(result.to_string())
else:
    print("  未找到")

# 检查000235是否存在
exact = stock_list[stock_list['code'] == '000235']
if len(exact) > 0:
    print(f'\n✅ 000235 存在: {exact.iloc[0]["name"]}')
else:
    print('\n❌ 000235 不存在')

print("\n" + "="*60)
print("已缓存股票数据")
print("="*60)

from pathlib import Path
stocks_dir = Path('data/stocks')
if stocks_dir.exists():
    files = list(stocks_dir.glob('*.parquet'))
    print(f'已缓存股票数量: {len(files)}')
    if len(files) > 0:
        print('前10个已缓存代码:')
        for f in sorted(files)[:10]:
            print(f'  {f.stem}')
else:
    print('data/stocks 目录不存在')

print("\n" + "="*60)
print("建议")
print("="*60)
print("1. 尝试输入有效代码: 000001 (平安银行)")
print("2. 如需分析其他股票，请在数据管理页面下载数据")
