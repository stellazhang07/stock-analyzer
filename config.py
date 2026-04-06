"""
股票分析应用 - 全局配置文件
"""

import os
from pathlib import Path

# ==================== 路径配置 ====================
BASE_DIR = Path(__file__).parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CLEANED_DIR = DATA_DIR / "cleaned"
FACTORS_DIR = DATA_DIR / "factors"
CACHE_DIR = DATA_DIR / "cache"
STRATEGIES_DIR = DATA_DIR / "strategies"

# 子目录
DAILY_DIR = CLEANED_DIR / "daily"
FINANCIAL_DIR = CLEANED_DIR / "financial"
NEWS_DIR = CLEANED_DIR / "news"

# 缓存子目录
CACHE_FUNDAMENTAL = CACHE_DIR / "fundamental"
CACHE_TECHNICAL = CACHE_DIR / "technical"
CACHE_SENTIMENT = CACHE_DIR / "sentiment"

# ==================== 数据源配置 ====================
# Tushare Token (请替换为你的实际 Token)
TUSHARE_TOKEN = "473f47e94ca9ecac74a436062de44ddf559306b018082d00d12753ec"

# 请求控制
REQUEST_INTERVAL = (2, 4)  # 单次请求间隔 2-4 秒
BATCH_PAUSE = 15  # 每20只股票后暂停15秒
BATCH_SIZE = 20

# 重试配置
MAX_RETRIES = 3
RETRY_WAIT = (2, 5, 10)  # 指数退避等待时间

# ==================== 股票池配置 ====================
# 市值分类阈值（单位：亿元）
LARGE_CAP_THRESHOLD = 100   # ≥100亿 大盘
MID_CAP_THRESHOLD = 40      # 40-100亿 中盘
# <40亿 小盘/微盘

# 指数代码
INDEX_CODES = {
    "hs300": "000300.SH",
    "zz500": "000905.SH",
    "zz1000": "000852.SH"
}

# ==================== 因子配置 ====================
# 22个因子列表
FACTORS = {
    "fundamental": ["roe", "revenue_growth", "profit_growth", "gross_margin", "debt_ratio"],
    "technical": ["momentum_20d", "rsi_14", "macd", "boll_position", "ma_bias",
                  "volume_ratio", "volatility_20d", "max_drawdown_60d", "turnover_rate",
                  "money_flow", "ma5", "ma20", "ma60", "atr_20"],
    "sentiment": ["sentiment_score", "sentiment_trend", "news_count"]
}

# ==================== 缓存配置 ====================
CACHE_TTL = {
    "fundamental": 86400,   # 24小时
    "technical": 2592000,   # 30天
    "sentiment": 604800     # 7天
}

# ==================== 页面配置 ====================
PAGE_TITLE = "股票分析应用"
PAGE_ICON = "📊"
PAGE_LAYOUT = "wide"

# ==================== 回测配置 ====================
BACKTEST_CONFIG = {
    "start_date": "2023-01-01",
    "end_date": None,  # None 表示最新
    "initial_capital": 1000000,  # 初始资金
    "commission_rate": 0.0003,   # 手续费率
    "slippage": 0.0001           # 滑点
}

# ==================== 日志配置 ====================
LOG_LEVEL = "INFO"
LOG_FILE = BASE_DIR / "logs" / "app.log"

# 确保日志目录存在
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)