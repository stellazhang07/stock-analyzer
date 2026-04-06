"""
市场状态识别模块
识别沪深300、中证500、创业板指的市场状态
"""
import pandas as pd
import numpy as np
from enum import Enum
from typing import Tuple, Dict
import logging

logger = logging.getLogger(__name__)


class MarketState(Enum):
    """市场状态枚举"""
    BULL = "牛市"
    BULL_WEAK = "慢牛"
    BEAR = "熊市"
    BEAR_WEAK = "慢熊"
    OSCILLATION = "震荡"
    REBOUND = "反弹"
    PULLBACK = "回调"
    UNKNOWN = "未知"


class MarketStateRecognizer:
    """市场状态识别器"""
    
    def __init__(self):
        pass
    
    def recognize_state(self, df: pd.DataFrame) -> Tuple[MarketState, Dict]:
        """
        识别市场状态
        
        Args:
            df: 指数日线数据
            
        Returns:
            (市场状态, 特征字典)
        """
        if df is None or len(df) < 60:
            return MarketState.UNKNOWN, {}
        
        # 计算各项指标
        features = self._calc_features(df)
        
        # 根据特征判定状态
        state = self._determine_state(features)
        
        return state, features
    
    def _calc_features(self, df: pd.DataFrame) -> Dict:
        """计算市场特征指标"""
        df = df.copy()
        df = df.sort_values('date')
        
        # 基础数据
        close = df['close'].values
        volume = df['volume'].values
        
        # 20日涨跌幅
        if len(close) >= 20:
            trend_20d = (close[-1] - close[-21]) / close[-21] * 100 if len(close) >= 21 else 0
        else:
            trend_20d = 0
        
        # 60日涨跌幅
        if len(close) >= 60:
            trend_60d = (close[-1] - close[-61]) / close[-61] * 100 if len(close) >= 61 else 0
        else:
            trend_60d = 0
        
        # RSI(14)
        delta = np.diff(close)
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        
        if len(gain) >= 14:
            avg_gain = np.mean(gain[-14:])
            avg_loss = np.mean(loss[-14:])
            if avg_loss == 0:
                rsi = 100
            else:
                rs = avg_gain / avg_loss
                rsi = 100 - (100 / (1 + rs))
        else:
            rsi = 50
        
        # 成交量状态和量比
        if len(volume) >= 20:
            vol_ma20 = np.mean(volume[-20:])
            vol_ratio = volume[-1] / vol_ma20 if vol_ma20 > 0 else 1.0
            if vol_ratio >= 1.5:
                vol_state = "放量"
            elif vol_ratio <= 0.7:
                vol_state = "缩量"
            else:
                vol_state = "平量"
        else:
            vol_ratio = 1.0
            vol_state = "未知"
        
        # ATR波动率
        if len(df) >= 14:
            high = df['high'].values
            low = df['low'].values
            tr = np.maximum(high - low, np.abs(high - np.roll(close, 1)), np.abs(low - np.roll(close, 1)))
            atr = np.mean(tr[-14:])
            atr_pct = atr / close[-1] * 100 if close[-1] > 0 else 0
        else:
            atr_pct = 0
        
        # 均线排列
        if len(close) >= 60:
            ma5 = np.mean(close[-5:])
            ma10 = np.mean(close[-10:])
            ma20 = np.mean(close[-20:])
            ma60 = np.mean(close[-60:])
            ma_bullish = ma5 > ma10 > ma20 > ma60
            ma_bearish = ma5 < ma10 < ma20 < ma60
        else:
            ma_bullish = False
            ma_bearish = False
        
        # MACD
        if len(close) >= 26:
            exp1 = self._ema(close, 12)
            exp2 = self._ema(close, 26)
            macd = exp1 - exp2
            macd_signal = self._ema(macd, 9)
            macd_hist = macd - macd_signal
            macd_val = macd[-1] if len(macd) > 0 else 0
            macd_signal_val = macd_signal[-1] if len(macd_signal) > 0 else 0
        else:
            macd_val = 0
            macd_signal_val = 0
        
        # 布林带宽度
        if len(close) >= 20:
            ma20 = np.mean(close[-20:])
            std20 = np.std(close[-20:])
            bb_width = (2 * std20) / ma20 * 100 if ma20 > 0 else 0
        else:
            bb_width = 0
        
        return {
            'trend_20d': trend_20d,
            'trend_60d': trend_60d,
            'rsi': rsi,
            'vol_state': vol_state,
            'vol_ratio': vol_ratio,
            'atr_pct': atr_pct,
            'ma_bullish': ma_bullish,
            'ma_bearish': ma_bearish,
            'macd': macd_val,
            'macd_signal': macd_signal_val,
            'macd_hist': macd_hist[-1] if len(macd_hist) > 0 else 0,
            'bb_width': bb_width
        }
    
    def _ema(self, data, span):
        """计算EMA"""
        return pd.Series(data).ewm(span=span, adjust=False).mean().values
    
    def _determine_state(self, features: Dict) -> MarketState:
        """根据特征判定市场状态"""
        trend_20d = features.get('trend_20d', 0)
        trend_60d = features.get('trend_60d', 0)
        rsi = features.get('rsi', 50)
        ma_bullish = features.get('ma_bullish', False)
        ma_bearish = features.get('ma_bearish', False)
        macd_val = features.get('macd', 0)
        macd_signal = features.get('macd_signal', 0)
        
        # 牛市判定
        if trend_20d > 5 and rsi > 60 and ma_bullish:
            return MarketState.BULL
        elif 0 < trend_20d <= 5 and 50 < rsi <= 60:
            return MarketState.BULL_WEAK
        
        # 熊市判定
        if trend_20d < -8 and rsi < 35 and ma_bearish:
            return MarketState.BEAR
        elif -8 <= trend_20d < -3 and 35 <= rsi < 45:
            return MarketState.BEAR_WEAK
        
        # 反弹判定
        if trend_20d > 0 and trend_60d < -5 and macd_val > macd_signal:
            return MarketState.REBOUND
        
        # 回调判定
        if trend_20d < -3 and trend_60d > 5 and macd_val < macd_signal:
            return MarketState.PULLBACK
        
        # 默认震荡
        return MarketState.OSCILLATION


# 测试代码
if __name__ == "__main__":
    recognizer = MarketStateRecognizer()
    print("市场状态识别器已加载")