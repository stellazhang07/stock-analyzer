"""
智能选股模块
多层漏斗式选股系统 - 支持自定义筛选顺序和权重
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


class StockScreener:
    """智能选股器 - 多层漏斗式筛选"""
    
    def __init__(self, data_fetcher, data_manager):
        """
        初始化选股器
        
        Args:
            data_fetcher: 数据采集器
            data_manager: 数据管理器
        """
        self.fetcher = data_fetcher
        self.manager = data_manager
        
    def screen_by_strategy(self, 
                           strategy: str, 
                           market_state: str,
                           stock_list: Optional[pd.DataFrame] = None,
                           limit: int = 20) -> pd.DataFrame:
        """
        单策略选股（兼容旧版）
        
        Args:
            strategy: 策略名称
            market_state: 市场状态
            stock_list: 股票列表
            limit: 返回数量限制
            
        Returns:
            选股结果DataFrame
        """
        if stock_list is None:
            stock_list = self.fetcher.get_stock_list()
        
        strategy_func = self._get_strategy_func(strategy, market_state)
        results = strategy_func(stock_list, limit)
        
        return results
    
    def multi_layer_screen(self,
                           stock_list: pd.DataFrame,
                           exclude_st: bool = True,
                           exclude_suspend: bool = True,
                           exclude_limit: bool = False,
                           exclude_new: bool = False,
                           min_market_cap: int = 50,
                           max_market_cap: int = 2000,
                           tech_config: Dict = None,
                           fund_config: Dict = None,
                           money_config: Dict = None,
                           sentiment_config: Dict = None,
                           layer_order: List[str] = None,
                           total_weights: Dict = None) -> pd.DataFrame:
        """
        多层漏斗式选股
        """
        df = stock_list.copy()
        
        # 第1层：基础硬性条件
        df = self._apply_base_filters(
            df, 
            exclude_st=exclude_st,
            exclude_suspend=exclude_suspend,
            exclude_limit=exclude_limit,
            exclude_new=exclude_new,
            min_market_cap=min_market_cap,
            max_market_cap=max_market_cap
        )
        
        if len(df) == 0:
            logger.warning("基础筛选后无股票")
            return pd.DataFrame()
        
        result_df = df.copy()
        layer_scores = {layer: {} for layer in ['技术面', '基本面', '资金面', '情绪面']}
        
        for layer_name in layer_order:
            if layer_name == '技术面' and tech_config and tech_config.get('enabled'):
                result_df, scores = self._apply_tech_layer(result_df, tech_config)
                layer_scores['技术面'] = scores
            elif layer_name == '基本面' and fund_config and fund_config.get('enabled'):
                result_df, scores = self._apply_fund_layer(result_df, fund_config)
                layer_scores['基本面'] = scores
            elif layer_name == '资金面' and money_config and money_config.get('enabled'):
                result_df, scores = self._apply_money_layer(result_df, money_config)
                layer_scores['资金面'] = scores
            elif layer_name == '情绪面' and sentiment_config and sentiment_config.get('enabled'):
                result_df, scores = self._apply_sentiment_layer(result_df, sentiment_config)
                layer_scores['情绪面'] = scores
            
            if len(result_df) == 0:
                logger.warning(f"{layer_name}筛选后无股票")
                return pd.DataFrame()
        
        final_scores = {}
        total_weight = 0
        
        for layer_name, config in [
            ('技术面', tech_config), ('基本面', fund_config), 
            ('资金面', money_config), ('情绪面', sentiment_config)
        ]:
            if config and config.get('enabled'):
                weight = total_weights.get(
                    'tech' if layer_name == '技术面' else 
                    'fund' if layer_name == '基本面' else
                    'money' if layer_name == '资金面' else 'sent', 0
                )
                total_weight += weight
                
                for code, score in layer_scores.get(layer_name, {}).items():
                    if code in final_scores:
                        final_scores[code] += score * weight / 100
                    else:
                        final_scores[code] = score * weight / 100
        
        result_df['final_score'] = result_df['code'].map(final_scores).fillna(0)
        result_df = result_df.sort_values('final_score', ascending=False).reset_index(drop=True)
        
        return result_df
    
    def _apply_base_filters(self, 
                            df: pd.DataFrame,
                            exclude_st: bool = True,
                            exclude_suspend: bool = True,
                            exclude_limit: bool = False,
                            exclude_new: bool = False,
                            min_market_cap: int = 50,
                            max_market_cap: int = 2000) -> pd.DataFrame:
        """应用基础硬性条件筛选"""
        result = df.copy()
        
        if exclude_st and 'name' in result.columns:
            result = result[~result['name'].str.contains('ST|\\*ST', na=False)]
        
        if exclude_new:
            pass
        
        logger.info(f"基础筛选后剩余: {len(result)} 只股票")
        return result
    
    def _apply_tech_layer(self, df: pd.DataFrame, config: Dict) -> Tuple[pd.DataFrame, Dict]:
        """
        应用技术面筛选（含MACD底背离）
        
        Returns:
            (筛选后的DataFrame, 各股票得分字典)
        """
        results = []
        scores = {}
        factors = config.get('factors', {})
        price_min = config.get('price_min')
        price_max = config.get('price_max')
        rsi_min = config.get('rsi_min')
        rsi_max = config.get('rsi_max')
        
        for idx, row in df.iterrows():
            try:
                code = row['code']
                stock_df = self.manager.load_stock_data(code)
                
                if stock_df is None or len(stock_df) < 60:
                    continue
                
                # 计算技术指标
                stock_df = self._calc_indicators(stock_df)
                latest = stock_df.iloc[-1]
                
                # 计算技术面得分
                score = 0
                factor_weights = []
                
                # 均线多头排列
                if factors.get('ma_bullish', 0) > 0:
                    cond = (latest['ma5'] > latest['ma10'] > latest['ma20'] > latest['ma60'])
                    if cond:
                        score += factors['ma_bullish']
                    factor_weights.append(factors['ma_bullish'])
                
                # RSI超卖
                if factors.get('rsi_oversold', 0) > 0:
                    cond = latest['rsi'] < 30
                    if cond:
                        score += factors['rsi_oversold']
                    factor_weights.append(factors['rsi_oversold'])
                
                # MACD金叉
                if factors.get('macd_golden', 0) > 0:
                    cond = latest['macd'] > latest['macd_signal'] and latest['macd_hist'] > 0
                    if cond:
                        score += factors['macd_golden']
                    factor_weights.append(factors['macd_golden'])
                
                # MACD底背离（新增）
                if factors.get('macd_divergence', 0) > 0:
                    cond = latest['macd_divergence'] == 1
                    if cond:
                        score += factors['macd_divergence']
                    factor_weights.append(factors['macd_divergence'])
                
                # 20日涨跌幅区间
                if factors.get('price_range', 0) > 0 and price_min is not None and price_max is not None:
                    cond = price_min <= latest['pct_change_20d'] <= price_max
                    if cond:
                        score += factors['price_range']
                    factor_weights.append(factors['price_range'])
                
                # RSI范围
                if factors.get('rsi_range', 0) > 0 and rsi_min is not None and rsi_max is not None:
                    cond = rsi_min <= latest['rsi'] <= rsi_max
                    if cond:
                        score += factors['rsi_range']
                    factor_weights.append(factors['rsi_range'])
                
                # 放量突破
                if factors.get('volume_break', 0) > 0:
                    cond = latest['vol_ratio'] > 1.5 and latest['close'] > latest['ma20']
                    if cond:
                        score += factors['volume_break']
                    factor_weights.append(factors['volume_break'])
                
                # 低波动
                if factors.get('low_volatility', 0) > 0:
                    cond = latest['atr_pct'] < 3
                    if cond:
                        score += factors['low_volatility']
                    factor_weights.append(factors['low_volatility'])
                
                # 布林带下轨
                if factors.get('bb_lower', 0) > 0:
                    cond = latest['close'] < latest['bb_lower'] * 1.02
                    if cond:
                        score += factors['bb_lower']
                    factor_weights.append(factors['bb_lower'])
                
                # 布林带上轨
                if factors.get('bb_upper', 0) > 0:
                    cond = latest['close'] > latest['bb_upper'] * 0.98
                    if cond:
                        score += factors['bb_upper']
                    factor_weights.append(factors['bb_upper'])
                
                # 如果有因子权重总和为0，跳过
                if sum(factor_weights) == 0:
                    continue
                
                # 归一化得分
                normalized_score = score / sum(factor_weights) * 100
                
                # 技术面得分低于50分的不保留
                if normalized_score >= 50:
                    results.append({
                        'code': code,
                        'name': row.get('name', code),
                        'tech_score': normalized_score,
                        'close': latest['close'],
                        'pct_20d': latest['pct_change_20d'],
                        'rsi': latest['rsi'],
                        'vol_ratio': latest['vol_ratio'],
                        'macd_divergence': latest['macd_divergence'],
                        'reason': f'技术面得分: {normalized_score:.1f}'
                    })
                    scores[code] = normalized_score
                    
            except Exception as e:
                logger.debug(f"{code} 技术面分析失败: {e}")
                continue
        
        if results:
            result_df = pd.DataFrame(results)
            return result_df, scores
        
        return pd.DataFrame(), scores
    
    def _apply_fund_layer(self, df: pd.DataFrame, config: Dict) -> Tuple[pd.DataFrame, Dict]:
        """应用基本面筛选"""
        results = []
        scores = {}
        factors = config.get('factors', {})
        thresholds = config.get('thresholds', {})
        pe_max = thresholds.get('pe_max', 20)
        pb_max = thresholds.get('pb_max', 2)
        roe_min = thresholds.get('roe_min', 15)
        revenue_growth_min = thresholds.get('revenue_growth_min', 20)
        profit_growth_min = thresholds.get('profit_growth_min', 20)
        gross_margin_min = thresholds.get('gross_margin_min', 30)
        debt_ratio_max = thresholds.get('debt_ratio_max', 70)
        
        for idx, row in df.iterrows():
            try:
                code = row['code']
                financial = self.fetcher.get_financial_data(code)
                
                score = 0
                factor_weights = []
                
                if factors.get('pe', 0) > 0:
                    pe = financial.get('pe')
                    if pe is not None and pe > 0:
                        if pe <= pe_max:
                            pe_score = (pe_max - pe) / pe_max * 100
                            score += factors['pe'] * (pe_score / 100)
                        factor_weights.append(factors['pe'])
                    else:
                        factor_weights.append(factors['pe'])
                
                if factors.get('pb', 0) > 0:
                    pb = financial.get('pb')
                    if pb is not None and pb > 0:
                        if pb <= pb_max:
                            pb_score = (pb_max - pb) / pb_max * 100
                            score += factors['pb'] * (pb_score / 100)
                        factor_weights.append(factors['pb'])
                    else:
                        factor_weights.append(factors['pb'])
                
                if factors.get('roe', 0) > 0:
                    roe = financial.get('roe')
                    if roe is not None:
                        if roe >= roe_min:
                            roe_score = min((roe - roe_min) / (30 - roe_min) * 100, 100)
                            score += factors['roe'] * (roe_score / 100)
                        factor_weights.append(factors['roe'])
                    else:
                        factor_weights.append(factors['roe'])
                
                if factors.get('revenue_growth', 0) > 0:
                    revenue_yoy = financial.get('revenue_yoy')
                    if revenue_yoy is not None:
                        if revenue_yoy >= revenue_growth_min:
                            growth_score = min((revenue_yoy - revenue_growth_min) / 50 * 100, 100)
                            score += factors['revenue_growth'] * (growth_score / 100)
                        factor_weights.append(factors['revenue_growth'])
                    else:
                        factor_weights.append(factors['revenue_growth'])
                
                if factors.get('profit_growth', 0) > 0:
                    profit_yoy = financial.get('profit_yoy')
                    if profit_yoy is not None:
                        if profit_yoy >= profit_growth_min:
                            growth_score = min((profit_yoy - profit_growth_min) / 50 * 100, 100)
                            score += factors['profit_growth'] * (growth_score / 100)
                        factor_weights.append(factors['profit_growth'])
                    else:
                        factor_weights.append(factors['profit_growth'])
                
                if factors.get('gross_margin', 0) > 0:
                    gross_margin = financial.get('gross_margin')
                    if gross_margin is not None:
                        if gross_margin >= gross_margin_min:
                            margin_score = min((gross_margin - gross_margin_min) / 30 * 100, 100)
                            score += factors['gross_margin'] * (margin_score / 100)
                        factor_weights.append(factors['gross_margin'])
                    else:
                        factor_weights.append(factors['gross_margin'])
                
                if factors.get('debt_ratio', 0) > 0:
                    debt_ratio = financial.get('debt_ratio')
                    if debt_ratio is not None:
                        if debt_ratio <= debt_ratio_max:
                            debt_score = (debt_ratio_max - debt_ratio) / debt_ratio_max * 100
                            score += factors['debt_ratio'] * (debt_score / 100)
                        factor_weights.append(factors['debt_ratio'])
                    else:
                        factor_weights.append(factors['debt_ratio'])
                
                if sum(factor_weights) == 0:
                    continue
                
                normalized_score = score / sum(factor_weights) * 100
                
                if normalized_score >= 50:
                    results.append({
                        'code': code,
                        'name': row.get('name', code),
                        'fund_score': normalized_score,
                        'pe': financial.get('pe'),
                        'pb': financial.get('pb'),
                        'roe': financial.get('roe'),
                        'revenue_yoy': financial.get('revenue_yoy'),
                        'profit_yoy': financial.get('profit_yoy'),
                        'reason': f'基本面得分: {normalized_score:.1f}'
                    })
                    scores[code] = normalized_score
                    
            except Exception as e:
                logger.debug(f"{code} 基本面分析失败: {e}")
                continue
        
        if results:
            result_df = pd.DataFrame(results)
            return result_df, scores
        
        return pd.DataFrame(), scores
    
    def _apply_money_layer(self, df: pd.DataFrame, config: Dict) -> Tuple[pd.DataFrame, Dict]:
        """应用资金面筛选"""
        results = []
        scores = {}
        factors = config.get('factors', {})
        thresholds = config.get('thresholds', {})
        north_days = thresholds.get('north_days', 3)
        main_days = thresholds.get('main_days', 1)
        margin_days = thresholds.get('margin_days', 3)
        turnover_min = thresholds.get('turnover_min', 3)
        turnover_max = thresholds.get('turnover_max', 15)
        
        for idx, row in df.iterrows():
            try:
                code = row['code']
                ts_code = f"{code}.SH" if code.startswith('6') else f"{code}.SZ"
                
                score = 0
                factor_weights = []
                
                if factors.get('north_money', 0) > 0:
                    north_data = self._get_north_money(ts_code, north_days)
                    if north_data is not None:
                        if north_data.get('is_buying', False):
                            score += factors['north_money']
                        factor_weights.append(factors['north_money'])
                    else:
                        factor_weights.append(factors['north_money'])
                
                if factors.get('main_money', 0) > 0:
                    main_data = self._get_main_money(ts_code, main_days)
                    if main_data is not None:
                        if main_data.get('is_inflow', False):
                            score += factors['main_money']
                        factor_weights.append(factors['main_money'])
                    else:
                        factor_weights.append(factors['main_money'])
                
                if factors.get('margin_money', 0) > 0:
                    margin_data = self._get_margin(ts_code, margin_days)
                    if margin_data is not None:
                        if margin_data.get('is_increasing', False):
                            score += factors['margin_money']
                        factor_weights.append(factors['margin_money'])
                    else:
                        factor_weights.append(factors['margin_money'])
                
                if factors.get('turnover', 0) > 0:
                    turnover = self._get_turnover(ts_code)
                    if turnover is not None:
                        if turnover_min <= turnover <= turnover_max:
                            score += factors['turnover']
                        factor_weights.append(factors['turnover'])
                    else:
                        factor_weights.append(factors['turnover'])
                
                if sum(factor_weights) == 0:
                    continue
                
                normalized_score = score / sum(factor_weights) * 100
                
                if normalized_score >= 50:
                    results.append({
                        'code': code,
                        'name': row.get('name', code),
                        'money_score': normalized_score,
                        'reason': f'资金面得分: {normalized_score:.1f}'
                    })
                    scores[code] = normalized_score
                    
            except Exception as e:
                logger.debug(f"{code} 资金面分析失败: {e}")
                continue
        
        if results:
            result_df = pd.DataFrame(results)
            return result_df, scores
        
        return pd.DataFrame(), scores
    
    def _apply_sentiment_layer(self, df: pd.DataFrame, config: Dict) -> Tuple[pd.DataFrame, Dict]:
        """应用情绪面筛选 - 开发中"""
        results = []
        scores = {}
        
        for idx, row in df.iterrows():
            code = row['code']
            results.append({
                'code': code,
                'name': row.get('name', code),
                'sent_score': 50,
                'reason': '情绪面功能开发中，暂不筛选'
            })
            scores[code] = 50
        
        result_df = pd.DataFrame(results)
        return result_df, scores
    
    # ========== 资金面数据获取方法 ==========
    
    def _get_north_money(self, ts_code: str, days: int = 3) -> Optional[Dict]:
        """获取北向资金数据"""
        try:
            df = self.fetcher.ts_pro.moneyflow_hsgt(ts_code=ts_code)
            if df is not None and len(df) >= days:
                recent = df.head(days)
                is_buying = all(recent['buy_amount'] > recent['sell_amount'])
                net_inflow = sum(recent['buy_amount'] - recent['sell_amount'])
                return {'is_buying': is_buying, 'net_inflow': net_inflow}
        except Exception as e:
            logger.debug(f"获取北向资金失败 {ts_code}: {e}")
        return None
    
    def _get_main_money(self, ts_code: str, days: int = 1) -> Optional[Dict]:
        """获取主力资金数据"""
        try:
            df = self.fetcher.ts_pro.moneyflow(ts_code=ts_code)
            if df is not None and len(df) >= days:
                recent = df.head(days)
                net_inflow = sum(
                    recent['buy_elg_amount'] + recent['buy_lg_amount'] 
                    - recent['sell_elg_amount'] - recent['sell_lg_amount']
                )
                is_inflow = net_inflow > 0
                return {'is_inflow': is_inflow, 'net_amount': net_inflow}
        except Exception as e:
            logger.debug(f"获取主力资金失败 {ts_code}: {e}")
        return None
    
    def _get_margin(self, ts_code: str, days: int = 3) -> Optional[Dict]:
        """获取融资融券数据"""
        try:
            df = self.fetcher.ts_pro.margin(ts_code=ts_code)
            if df is not None and len(df) >= days:
                recent = df.head(days)
                rzye = recent['rzye'].values
                is_increasing = all(rzye[i] > rzye[i+1] for i in range(len(rzye)-1))
                return {'is_increasing': is_increasing, 'balance': rzye[0]}
        except Exception as e:
            logger.debug(f"获取融资融券失败 {ts_code}: {e}")
        return None
    
    def _get_turnover(self, ts_code: str) -> Optional[float]:
        """获取换手率数据"""
        try:
            df = self.fetcher.ts_pro.daily_basic(ts_code=ts_code, fields='turnover_rate')
            if df is not None and len(df) > 0:
                return df.iloc[0]['turnover_rate']
        except Exception as e:
            logger.debug(f"获取换手率失败 {ts_code}: {e}")
        return None
    
    def _get_strategy_func(self, strategy: str, market_state: str):
        """根据策略名和市场状态返回对应的选股函数"""
        strategies = {
            "趋势跟踪": self._trend_following,
            "超跌反弹": self._oversold_rebound,
            "价值投资": self._value_investing,
            "成长股": self._growth_stocks,
            "放量突破": self._volume_breakout,
            "均线多头": self._ma_bullish,
            "低波动": self._low_volatility,
            "高股息": self._high_dividend,
        }
        
        base_func = strategies.get(strategy, self._trend_following)
        
        def wrapped_func(stock_list, limit):
            params = self._get_strategy_params(strategy, market_state)
            return base_func(stock_list, limit, params)
        
        return wrapped_func
    
    def _get_strategy_params(self, strategy: str, market_state: str) -> Dict:
        """根据市场状态获取策略参数"""
        params = {}
        
        if market_state in ["牛市初期", "牛市中期"]:
            params = {"aggressive": True, "min_score": 70}
        elif market_state in ["牛市末期"]:
            params = {"aggressive": False, "min_score": 80, "risk_control": True}
        elif market_state in ["熊市初期", "熊市中期"]:
            params = {"aggressive": False, "min_score": 60, "defensive": True}
        elif market_state in ["熊市末期"]:
            params = {"aggressive": True, "min_score": 50, "contrarian": True}
        else:
            params = {"aggressive": False, "min_score": 65, "range_trading": True}
        
        return params
    
    def _calc_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算技术指标（含MACD底背离）"""
        df = df.copy()
        
        if 'date' in df.columns:
            df = df.sort_values('date')
        
        # 均线
        df['ma5'] = df['close'].rolling(5).mean()
        df['ma10'] = df['close'].rolling(10).mean()
        df['ma20'] = df['close'].rolling(20).mean()
        df['ma60'] = df['close'].rolling(60).mean()
        
        # 涨跌幅
        df['pct_change'] = df['close'].pct_change() * 100
        df['pct_change_20d'] = (df['close'] / df['close'].shift(20) - 1) * 100
        
        # RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['close'].ewm(span=12, adjust=False).mean()
        exp2 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # MACD底背离检测
        df['macd_divergence'] = 0
        if len(df) >= 20:
            recent = df.tail(20)
            # 找到价格最低点
            price_min_idx = recent['close'].idxmin()
            price_min = recent.loc[price_min_idx, 'close']
            price_min_macd = recent.loc[price_min_idx, 'macd']
            
            # 找到MACD最低点
            macd_min_idx = recent['macd'].idxmin()
            macd_min = recent.loc[macd_min_idx, 'macd']
            
            # 底背离：价格新低但MACD未新低
            if price_min_idx == recent.index[-1]:  # 最新价格是最近20日最低
                if price_min_macd > macd_min:
                    df.loc[df.index[-1], 'macd_divergence'] = 1
        
        # 成交量
        df['vol_ma20'] = df['volume'].rolling(20).mean()
        df['vol_ratio'] = df['volume'] / df['vol_ma20']
        
        # 布林带
        df['bb_mid'] = df['close'].rolling(20).mean()
        bb_std = df['close'].rolling(20).std()
        df['bb_upper'] = df['bb_mid'] + 2 * bb_std
        df['bb_lower'] = df['bb_mid'] - 2 * bb_std
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_mid'] * 100
        
        # ATR
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df['atr'] = true_range.rolling(14).mean()
        df['atr_pct'] = df['atr'] / df['close'] * 100
        
        return df
    
    # ========== 单策略方法 ==========
    
    def _trend_following(self, stock_list: pd.DataFrame, limit: int = 20, params: Dict = None) -> pd.DataFrame:
        """趋势跟踪策略"""
        results = []
        
        for idx, row in stock_list.iterrows():
            try:
                code = row['code']
                df = self.manager.load_stock_data(code)
                
                if df is None or len(df) < 60:
                    continue
                
                df = self._calc_indicators(df)
                latest = df.iloc[-1]
                
                cond1 = latest['close'] > latest['ma60']
                cond2 = latest['pct_change_20d'] > 0
                cond3 = (latest['ma5'] > latest['ma10'] > latest['ma20'])
                cond4 = 50 <= latest['rsi'] <= 80
                
                if cond1 and cond2 and cond3 and cond4:
                    score = self._calc_trend_score(latest)
                    results.append({
                        'code': code,
                        'name': row['name'],
                        'score': score,
                        'close': latest['close'],
                        'pct_20d': latest['pct_change_20d'],
                        'rsi': latest['rsi'],
                        'reason': '趋势向上，均线多头'
                    })
            except Exception as e:
                continue
        
        if results:
            df_results = pd.DataFrame(results)
            return df_results.sort_values('score', ascending=False).head(limit)
        return pd.DataFrame()
    
    def _oversold_rebound(self, stock_list: pd.DataFrame, limit: int = 20, params: Dict = None) -> pd.DataFrame:
        """超跌反弹策略"""
        results = []
        
        for idx, row in stock_list.iterrows():
            try:
                code = row['code']
                df = self.manager.load_stock_data(code)
                
                if df is None or len(df) < 60:
                    continue
                
                df = self._calc_indicators(df)
                latest = df.iloc[-1]
                
                if pd.isna(latest['rsi']) or pd.isna(latest['pct_change_20d']):
                    continue
                
                cond1 = latest['rsi'] < 30
                cond2 = latest['pct_change_20d'] < -15
                cond3 = latest['close'] < latest['bb_lower'] * 1.05
                
                if cond1 and cond2 and cond3:
                    score = self._calc_oversold_score(latest)
                    results.append({
                        'code': code,
                        'name': row['name'],
                        'score': score,
                        'close': latest['close'],
                        'pct_20d': latest['pct_change_20d'],
                        'rsi': latest['rsi'],
                        'reason': f'超跌反弹，RSI={latest["rsi"]:.0f}'
                    })
            except Exception as e:
                continue
        
        if results:
            df_results = pd.DataFrame(results)
            return df_results.sort_values('score', ascending=False).head(limit)
        return pd.DataFrame()
    
    def _value_investing(self, stock_list: pd.DataFrame, limit: int = 20, params: Dict = None) -> pd.DataFrame:
        """价值投资策略"""
        results = []
        
        for idx, row in stock_list.iterrows():
            try:
                code = row['code']
                financial = self.fetcher.get_financial_data(code)
                
                if financial['pe'] is None:
                    continue
                
                cond1 = financial['pe'] < 20 if financial['pe'] else False
                cond2 = financial['pb'] < 2 if financial['pb'] else False
                cond3 = financial['roe'] > 10 if financial['roe'] else False
                cond4 = financial['debt_ratio'] < 60 if financial['debt_ratio'] else True
                
                if cond1 and cond2 and cond3 and cond4:
                    score = self._calc_value_score(financial)
                    results.append({
                        'code': code,
                        'name': row['name'],
                        'score': score,
                        'pe': financial['pe'],
                        'pb': financial['pb'],
                        'roe': financial['roe'],
                        'reason': f'PE={financial["pe"]:.1f}, PB={financial["pb"]:.1f}'
                    })
            except Exception as e:
                continue
        
        if results:
            df_results = pd.DataFrame(results)
            return df_results.sort_values('score', ascending=False).head(limit)
        return pd.DataFrame()
    
    def _growth_stocks(self, stock_list: pd.DataFrame, limit: int = 20, params: Dict = None) -> pd.DataFrame:
        """成长股策略"""
        results = []
        
        for idx, row in stock_list.iterrows():
            try:
                code = row['code']
                financial = self.fetcher.get_financial_data(code)
                
                cond1 = financial['revenue_yoy'] > 20 if financial['revenue_yoy'] else False
                cond2 = financial['profit_yoy'] > 20 if financial['profit_yoy'] else False
                cond3 = financial['roe'] > 15 if financial['roe'] else False
                cond4 = financial['gross_margin'] > 30 if financial['gross_margin'] else True
                
                if cond1 and cond2 and cond3 and cond4:
                    score = self._calc_growth_score(financial)
                    results.append({
                        'code': code,
                        'name': row['name'],
                        'score': score,
                        'revenue_yoy': financial['revenue_yoy'],
                        'profit_yoy': financial['profit_yoy'],
                        'roe': financial['roe'],
                        'reason': f'营收+{financial["revenue_yoy"]:.0f}%, 利润+{financial["profit_yoy"]:.0f}%'
                    })
            except Exception as e:
                continue
        
        if results:
            df_results = pd.DataFrame(results)
            return df_results.sort_values('score', ascending=False).head(limit)
        return pd.DataFrame()
    
    def _volume_breakout(self, stock_list: pd.DataFrame, limit: int = 20, params: Dict = None) -> pd.DataFrame:
        """放量突破策略"""
        results = []
        
        for idx, row in stock_list.iterrows():
            try:
                code = row['code']
                df = self.manager.load_stock_data(code)
                
                if df is None or len(df) < 30:
                    continue
                
                df = self._calc_indicators(df)
                latest = df.iloc[-1]
                prev = df.iloc[-2]
                
                cond1 = latest['vol_ratio'] > 1.5
                cond2 = latest['close'] > latest['ma20'] and prev['close'] <= prev['ma20']
                cond3 = 3 <= latest['pct_change'] <= 8
                
                if cond1 and cond2 and cond3:
                    score = self._calc_breakout_score(latest)
                    results.append({
                        'code': code,
                        'name': row['name'],
                        'score': score,
                        'close': latest['close'],
                        'pct_change': latest['pct_change'],
                        'vol_ratio': latest['vol_ratio'],
                        'reason': f'放量突破，量比={latest["vol_ratio"]:.1f}'
                    })
            except Exception as e:
                continue
        
        if results:
            df_results = pd.DataFrame(results)
            return df_results.sort_values('score', ascending=False).head(limit)
        return pd.DataFrame()
    
    def _ma_bullish(self, stock_list: pd.DataFrame, limit: int = 20, params: Dict = None) -> pd.DataFrame:
        """均线多头策略"""
        results = []
        
        for idx, row in stock_list.iterrows():
            try:
                code = row['code']
                df = self.manager.load_stock_data(code)
                
                if df is None or len(df) < 60:
                    continue
                
                df = self._calc_indicators(df)
                latest = df.iloc[-1]
                
                cond1 = latest['ma5'] > latest['ma10'] > latest['ma20'] > latest['ma60']
                cond2 = latest['close'] > latest['ma5']
                cond3 = latest['vol_ratio'] > 0.8 and latest['vol_ratio'] < 1.5
                
                if cond1 and cond2 and cond3:
                    score = self._calc_ma_score(latest)
                    results.append({
                        'code': code,
                        'name': row['name'],
                        'score': score,
                        'close': latest['close'],
                        'ma20': latest['ma20'],
                        'vol_ratio': latest['vol_ratio'],
                        'reason': '均线多头排列'
                    })
            except Exception as e:
                continue
        
        if results:
            df_results = pd.DataFrame(results)
            return df_results.sort_values('score', ascending=False).head(limit)
        return pd.DataFrame()
    
    def _low_volatility(self, stock_list: pd.DataFrame, limit: int = 20, params: Dict = None) -> pd.DataFrame:
        """低波动策略"""
        results = []
        
        for idx, row in stock_list.iterrows():
            try:
                code = row['code']
                df = self.manager.load_stock_data(code)
                
                if df is None or len(df) < 60:
                    continue
                
                df = self._calc_indicators(df)
                latest = df.iloc[-1]
                
                cond1 = latest['atr_pct'] < 3
                cond2 = latest['bb_width'] < 15
                cond3 = -5 <= latest['pct_change_20d'] <= 5
                
                if cond1 and cond2 and cond3:
                    score = self._calc_lowvol_score(latest)
                    results.append({
                        'code': code,
                        'name': row['name'],
                        'score': score,
                        'close': latest['close'],
                        'atr_pct': latest['atr_pct'],
                        'bb_width': latest['bb_width'],
                        'reason': f'低波动，ATR={latest["atr_pct"]:.1f}%'
                    })
            except Exception as e:
                continue
        
        if results:
            df_results = pd.DataFrame(results)
            return df_results.sort_values('score', ascending=False).head(limit)
        return pd.DataFrame()
    
    def _high_dividend(self, stock_list: pd.DataFrame, limit: int = 20, params: Dict = None) -> pd.DataFrame:
        """高股息策略"""
        results = []
        
        for idx, row in stock_list.iterrows():
            try:
                code = row['code']
                financial = self.fetcher.get_financial_data(code)
                
                cond1 = financial['pe'] < 15 if financial['pe'] else False
                cond2 = financial['pb'] < 1.5 if financial['pb'] else False
                cond3 = financial['roe'] > 8 if financial['roe'] else False
                
                if cond1 and cond2 and cond3:
                    score = self._calc_dividend_score(financial)
                    results.append({
                        'code': code,
                        'name': row['name'],
                        'score': score,
                        'pe': financial['pe'],
                        'pb': financial['pb'],
                        'roe': financial['roe'],
                        'reason': f'PE={financial["pe"]:.1f}, PB={financial["pb"]:.1f}'
                    })
            except Exception as e:
                continue
        
        if results:
            df_results = pd.DataFrame(results)
            return df_results.sort_values('score', ascending=False).head(limit)
        return pd.DataFrame()
    
    # ========== 评分方法 ==========
    
    def _calc_trend_score(self, latest: pd.Series) -> float:
        score = 0
        if latest['pct_change_20d'] > 10:
            score += 30
        elif latest['pct_change_20d'] > 5:
            score += 20
        else:
            score += 10
        if 60 <= latest['rsi'] <= 70:
            score += 30
        elif 50 <= latest['rsi'] < 60:
            score += 20
        if latest['vol_ratio'] > 1.2:
            score += 20
        return min(score, 100)
    
    def _calc_oversold_score(self, latest: pd.Series) -> float:
        score = 0
        if latest['rsi'] < 20:
            score += 40
        elif latest['rsi'] < 25:
            score += 30
        elif latest['rsi'] < 30:
            score += 20
        if latest['pct_change_20d'] < -25:
            score += 40
        elif latest['pct_change_20d'] < -20:
            score += 30
        elif latest['pct_change_20d'] < -15:
            score += 20
        if latest['close'] < latest['bb_lower']:
            score += 20
        return min(score, 100)
    
    def _calc_value_score(self, financial: Dict) -> float:
        score = 0
        if financial['pe'] and financial['pe'] < 10:
            score += 30
        elif financial['pe'] and financial['pe'] < 15:
            score += 20
        if financial['pb'] and financial['pb'] < 1:
            score += 30
        elif financial['pb'] and financial['pb'] < 1.5:
            score += 20
        if financial['roe'] and financial['roe'] > 20:
            score += 40
        elif financial['roe'] and financial['roe'] > 15:
            score += 30
        return min(score, 100)
    
    def _calc_growth_score(self, financial: Dict) -> float:
        score = 0
        if financial['revenue_yoy'] and financial['revenue_yoy'] > 50:
            score += 35
        elif financial['revenue_yoy'] and financial['revenue_yoy'] > 30:
            score += 25
        if financial['profit_yoy'] and financial['profit_yoy'] > 50:
            score += 35
        elif financial['profit_yoy'] and financial['profit_yoy'] > 30:
            score += 25
        if financial['roe'] and financial['roe'] > 20:
            score += 30
        return min(score, 100)
    
    def _calc_breakout_score(self, latest: pd.Series) -> float:
        score = 0
        if latest['vol_ratio'] > 2:
            score += 40
        elif latest['vol_ratio'] > 1.5:
            score += 30
        if 5 <= latest['pct_change'] <= 7:
            score += 40
        elif 3 <= latest['pct_change'] < 5:
            score += 30
        return min(score, 100)
    
    def _calc_ma_score(self, latest: pd.Series) -> float:
        score = 0
        distance = (latest['close'] - latest['ma20']) / latest['ma20'] * 100
        if 0 < distance < 5:
            score += 50
        elif 5 <= distance < 10:
            score += 30
        if latest['vol_ratio'] > 1:
            score += 30
        return min(score, 100)
    
    def _calc_lowvol_score(self, latest: pd.Series) -> float:
        score = 0
        if latest['atr_pct'] < 2:
            score += 50
        elif latest['atr_pct'] < 3:
            score += 30
        if latest['bb_width'] < 10:
            score += 50
        elif latest['bb_width'] < 15:
            score += 30
        return min(score, 100)
    
    def _calc_dividend_score(self, financial: Dict) -> float:
        score = 0
        if financial['pe'] and financial['pe'] < 10:
            score += 40
        elif financial['pe'] and financial['pe'] < 15:
            score += 25
        if financial['pb'] and financial['pb'] < 1:
            score += 40
        if financial['roe'] and financial['roe'] > 10:
            score += 20
        return min(score, 100)