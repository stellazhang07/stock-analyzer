"""
个股诊断模块
对单只股票进行深度分析
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class StockAnalyzer:
    """个股分析器"""
    
    def __init__(self, data_fetcher, data_manager, market_recognizer):
        """
        初始化分析器
        
        Args:
            data_fetcher: 数据采集器
            data_manager: 数据管理器
            market_recognizer: 市场状态识别器
        """
        self.fetcher = data_fetcher
        self.manager = data_manager
        self.market = market_recognizer
        
    def analyze(self, stock_code: str, stock_name: str = None) -> Dict:
        """
        全面分析单只股票
        
        Args:
            stock_code: 股票代码
            stock_name: 股票名称
            
        Returns:
            分析结果字典
        """
        result = {
            'code': stock_code,
            'name': stock_name or stock_code,
            'technical': {},
            'fundamental': {},
            'sentiment': {},
            'risk': {},
            'summary': {},
            'score': 0,
            'rating': ''
        }
        
        # 获取数据
        df = self.manager.load_stock_data(stock_code)
        if df is None or len(df) < 60:
            result['error'] = '数据不足，无法分析'
            return result
        
        # 计算指标
        df = self._calc_indicators(df)
        
        # 技术面分析
        result['technical'] = self._analyze_technical(df)
        
        # 基本面分析
        result['fundamental'] = self._analyze_fundamental(stock_code)
        
        # 风险评估
        result['risk'] = self._analyze_risk(df, result['fundamental'])
        
        # 综合评分和评级
        result['score'] = self._calc_total_score(result)
        result['rating'] = self._get_rating(result['score'])
        
        # 投资建议
        result['summary'] = self._get_summary(result)
        
        return result
    
    def _calc_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算技术指标"""
        df = df.copy()
        
        if 'date' in df.columns:
            df = df.sort_values('date')
        
        # 均线
        df['ma5'] = df['close'].rolling(5).mean()
        df['ma10'] = df['close'].rolling(10).mean()
        df['ma20'] = df['close'].rolling(20).mean()
        df['ma60'] = df['close'].rolling(60).mean()
        df['ma120'] = df['close'].rolling(120).mean()
        
        # 涨跌幅
        df['pct_change'] = df['close'].pct_change() * 100
        df['pct_change_5d'] = (df['close'] / df['close'].shift(5) - 1) * 100
        df['pct_change_20d'] = (df['close'] / df['close'].shift(20) - 1) * 100
        df['pct_change_60d'] = (df['close'] / df['close'].shift(60) - 1) * 100
        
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
        
        # 成交量
        df['vol_ma20'] = df['volume'].rolling(20).mean()
        df['vol_ratio'] = df['volume'] / df['vol_ma20']
        
        # 布林带
        df['bb_mid'] = df['close'].rolling(20).mean()
        bb_std = df['close'].rolling(20).std()
        df['bb_upper'] = df['bb_mid'] + 2 * bb_std
        df['bb_lower'] = df['bb_mid'] - 2 * bb_std
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        # ATR
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df['atr'] = true_range.rolling(14).mean()
        df['atr_pct'] = df['atr'] / df['close'] * 100
        
        return df
    
    def _analyze_technical(self, df: pd.DataFrame) -> Dict:
        """技术面分析"""
        latest = df.iloc[-1]
        prev = df.iloc[-2]
        
        # 趋势分析
        trend = {}
        if latest['ma5'] > latest['ma10'] > latest['ma20']:
            trend['direction'] = '多头排列'
            trend['strength'] = '强'
        elif latest['ma5'] < latest['ma10'] < latest['ma20']:
            trend['direction'] = '空头排列'
            trend['strength'] = '弱'
        else:
            trend['direction'] = '震荡'
            trend['strength'] = '中'
        
        # 价格位置
        if latest['close'] > latest['ma60']:
            trend['position'] = '60日均线上方'
        else:
            trend['position'] = '60日均线下方'
        
        trend['ma20'] = latest['ma20']
        trend['ma60'] = latest['ma60']
        trend['pct_20d'] = latest['pct_change_20d']
        trend['pct_60d'] = latest['pct_change_60d']
        
        # 动量分析
        momentum = {}
        # RSI
        if latest['rsi'] > 80:
            momentum['rsi'] = f"超买 ({latest['rsi']:.1f})"
            momentum['rsi_signal'] = '卖出'
        elif latest['rsi'] > 70:
            momentum['rsi'] = f"强势 ({latest['rsi']:.1f})"
            momentum['rsi_signal'] = '谨慎'
        elif latest['rsi'] < 20:
            momentum['rsi'] = f"超卖 ({latest['rsi']:.1f})"
            momentum['rsi_signal'] = '买入'
        elif latest['rsi'] < 30:
            momentum['rsi'] = f"弱势 ({latest['rsi']:.1f})"
            momentum['rsi_signal'] = '关注'
        else:
            momentum['rsi'] = f"正常 ({latest['rsi']:.1f})"
            momentum['rsi_signal'] = '中性'
        
        # MACD
        if latest['macd'] > latest['macd_signal'] and latest['macd_hist'] > 0:
            momentum['macd'] = '金叉上行'
            momentum['macd_signal'] = '买入'
        elif latest['macd'] > latest['macd_signal']:
            momentum['macd'] = '金叉'
            momentum['macd_signal'] = '关注'
        elif latest['macd'] < latest['macd_signal'] and latest['macd_hist'] < 0:
            momentum['macd'] = '死叉下行'
            momentum['macd_signal'] = '卖出'
        elif latest['macd'] < latest['macd_signal']:
            momentum['macd'] = '死叉'
            momentum['macd_signal'] = '谨慎'
        else:
            momentum['macd'] = '震荡'
            momentum['macd_signal'] = '中性'
        
        # 成交量分析
        volume = {}
        if latest['vol_ratio'] > 1.5:
            volume['status'] = '放量'
            volume['signal'] = '活跃'
        elif latest['vol_ratio'] < 0.7:
            volume['status'] = '缩量'
            volume['signal'] = '低迷'
        else:
            volume['status'] = '平量'
            volume['signal'] = '正常'
        volume['ratio'] = latest['vol_ratio']
        
        # 波动分析
        volatility = {}
        if latest['atr_pct'] > 4:
            volatility['level'] = '高波动'
            volatility['risk'] = '高风险'
        elif latest['atr_pct'] > 2:
            volatility['level'] = '中波动'
            volatility['risk'] = '中风险'
        else:
            volatility['level'] = '低波动'
            volatility['risk'] = '低风险'
        volatility['atr_pct'] = latest['atr_pct']
        
        # 布林带位置
        bb_position = latest['bb_position']
        if bb_position > 0.8:
            bb_status = '上轨附近'
        elif bb_position > 0.5:
            bb_status = '中轨上方'
        elif bb_position > 0.2:
            bb_status = '中轨下方'
        else:
            bb_status = '下轨附近'
        
        return {
            'trend': trend,
            'momentum': momentum,
            'volume': volume,
            'volatility': volatility,
            'bb_position': bb_position,
            'bb_status': bb_status,
            'close': latest['close'],
            'high': latest['high'],
            'low': latest['low'],
            'date': df.index[-1] if 'date' not in df.columns else df['date'].iloc[-1]
        }
    
    def _analyze_fundamental(self, stock_code: str) -> Dict:
        """基本面分析"""
        financial = self.fetcher.get_financial_data(stock_code)
        
        result = {
            'pe': financial.get('pe'),
            'pb': financial.get('pb'),
            'ps': financial.get('ps'),
            'roe': financial.get('roe'),
            'revenue_yoy': financial.get('revenue_yoy'),
            'profit_yoy': financial.get('profit_yoy'),
            'gross_margin': financial.get('gross_margin'),
            'debt_ratio': financial.get('debt_ratio')
        }
        
        # 估值评级
        if result['pe']:
            if result['pe'] < 10:
                result['pe_rating'] = '低估'
            elif result['pe'] < 20:
                result['pe_rating'] = '合理'
            elif result['pe'] < 30:
                result['pe_rating'] = '偏高'
            else:
                result['pe_rating'] = '高估'
        else:
            result['pe_rating'] = '未知'
        
        if result['pb']:
            if result['pb'] < 1:
                result['pb_rating'] = '破净'
            elif result['pb'] < 2:
                result['pb_rating'] = '合理'
            else:
                result['pb_rating'] = '偏高'
        else:
            result['pb_rating'] = '未知'
        
        # 成长性评级
        if result['revenue_yoy'] and result['profit_yoy']:
            if result['revenue_yoy'] > 30 and result['profit_yoy'] > 30:
                result['growth_rating'] = '高成长'
            elif result['revenue_yoy'] > 15 and result['profit_yoy'] > 15:
                result['growth_rating'] = '稳定成长'
            else:
                result['growth_rating'] = '低成长'
        else:
            result['growth_rating'] = '未知'
        
        # 盈利能力
        if result['roe']:
            if result['roe'] > 20:
                result['profit_rating'] = '优秀'
            elif result['roe'] > 15:
                result['profit_rating'] = '良好'
            elif result['roe'] > 10:
                result['profit_rating'] = '一般'
            else:
                result['profit_rating'] = '较差'
        else:
            result['profit_rating'] = '未知'
        
        return result
    
    def _analyze_risk(self, df: pd.DataFrame, fundamental: Dict) -> Dict:
        """风险评估"""
        latest = df.iloc[-1]
        
        risks = []
        
        # 技术风险
        if latest['rsi'] > 80:
            risks.append('RSI超买，短期回调风险较大')
        if latest['close'] < latest['ma60']:
            risks.append('跌破60日均线，中期趋势转弱')
        if latest['vol_ratio'] > 2 and latest['pct_change'] < 0:
            risks.append('放量下跌，抛压较大')
        
        # 基本面风险
        if fundamental.get('debt_ratio') and fundamental['debt_ratio'] > 70:
            risks.append(f"资产负债率较高 ({fundamental['debt_ratio']:.1f}%)")
        if fundamental.get('pe') and fundamental['pe'] > 50:
            risks.append(f"市盈率过高 ({fundamental['pe']:.1f})")
        if fundamental.get('profit_yoy') and fundamental['profit_yoy'] < 0:
            risks.append('利润同比下滑')
        
        # 波动风险
        if latest['atr_pct'] > 5:
            risks.append(f"波动率较高 ({latest['atr_pct']:.1f}%)")
        
        risk_level = '低'
        if len(risks) >= 3:
            risk_level = '高'
        elif len(risks) >= 1:
            risk_level = '中'
        
        return {
            'level': risk_level,
            'items': risks,
            'count': len(risks)
        }
    
    def _calc_total_score(self, result: Dict) -> int:
        """计算综合评分 (0-100)"""
        score = 50  # 基础分
        
        technical = result.get('technical', {})
        fundamental = result.get('fundamental', {})
        risk = result.get('risk', {})
        
        # 趋势得分
        trend = technical.get('trend', {})
        if trend.get('direction') == '多头排列':
            score += 15
        elif trend.get('direction') == '空头排列':
            score -= 15
        
        # 动量得分
        momentum = technical.get('momentum', {})
        rsi_signal = momentum.get('rsi_signal', '')
        macd_signal = momentum.get('macd_signal', '')
        
        if rsi_signal == '买入':
            score += 10
        elif rsi_signal == '卖出':
            score -= 10
        
        if macd_signal == '买入':
            score += 10
        elif macd_signal == '卖出':
            score -= 10
        
        # 估值得分
        pe_rating = fundamental.get('pe_rating', '')
        if pe_rating == '低估':
            score += 10
        elif pe_rating == '高估':
            score -= 10
        
        pb_rating = fundamental.get('pb_rating', '')
        if pb_rating == '破净':
            score += 5
        
        # 成长得分
        growth = fundamental.get('growth_rating', '')
        if growth == '高成长':
            score += 15
        elif growth == '稳定成长':
            score += 8
        
        # 风险扣分
        risk_count = risk.get('count', 0)
        score -= risk_count * 5
        
        # 限制范围
        return max(0, min(100, score))
    
    def _get_rating(self, score: int) -> str:
        """获取评级"""
        if score >= 80:
            return '强烈推荐'
        elif score >= 70:
            return '推荐'
        elif score >= 60:
            return '中性偏多'
        elif score >= 50:
            return '中性'
        elif score >= 40:
            return '中性偏空'
        elif score >= 30:
            return '回避'
        else:
            return '强烈回避'
    
    def _get_summary(self, result: Dict) -> Dict:
        """生成投资建议摘要（含详细理由）"""
        score = result['score']
        rating = result['rating']
        technical = result.get('technical', {})
        fundamental = result.get('fundamental', {})
        risk = result.get('risk', {})
        
        # 收集分析理由
        reasons = {
            'positive': [],      # 积极因素
            'negative': [],      # 消极因素
            'neutral': []        # 中性因素
        }
        
        # ========== 技术面分析理由 ==========
        trend = technical.get('trend', {})
        momentum = technical.get('momentum', {})
        volume = technical.get('volume', {})
        volatility = technical.get('volatility', {})
        
        # 趋势分析
        if trend.get('direction') == '多头排列':
            reasons['positive'].append(f"均线呈多头排列（MA5>{trend.get('ma20',0):.2f}>{trend.get('ma60',0):.2f}）")
            reasons['positive'].append("股价处于上升趋势中")
        elif trend.get('direction') == '空头排列':
            reasons['negative'].append("均线呈空头排列（MA5<MA10<MA20）")
            reasons['negative'].append("股价处于下降趋势中")
        else:
            reasons['neutral'].append("均线交织，处于震荡整理阶段")
        
        # 价格位置
        if trend.get('position') == '60日均线上方':
            reasons['positive'].append(f"股价站稳60日均线（{trend.get('ma60',0):.2f}）上方")
        else:
            reasons['negative'].append(f"股价跌破60日均线（{trend.get('ma60',0):.2f}）")
        
        # 20日涨跌幅
        pct_20d = trend.get('pct_20d', 0)
        if pct_20d > 10:
            reasons['positive'].append(f"近20日涨幅达{pct_20d:.1f}%，表现强势")
        elif pct_20d > 0:
            reasons['positive'].append(f"近20日上涨{pct_20d:.1f}%，走势稳健")
        elif pct_20d > -10:
            reasons['negative'].append(f"近20日下跌{pct_20d:.1f}%，短期偏弱")
        else:
            reasons['negative'].append(f"近20日大幅下跌{pct_20d:.1f}%，超跌明显")
        
        # RSI动量
        rsi = momentum.get('rsi', '')
        rsi_signal = momentum.get('rsi_signal', '')
        if rsi_signal == '买入':
            reasons['positive'].append(f"RSI指标显示{rsi}，出现超卖信号")
        elif rsi_signal == '卖出':
            reasons['negative'].append(f"RSI指标显示{rsi}，出现超买信号")
        else:
            reasons['neutral'].append(f"RSI指标{rsi}")
        
        # MACD
        macd_signal = momentum.get('macd_signal', '')
        macd = momentum.get('macd', '')
        if macd_signal == '买入':
            reasons['positive'].append(f"MACD指标{macd}，发出买入信号")
        elif macd_signal == '卖出':
            reasons['negative'].append(f"MACD指标{macd}，发出卖出信号")
        else:
            reasons['neutral'].append(f"MACD指标{macd}")
        
        # 成交量
        vol_status = volume.get('status', '')
        vol_signal = volume.get('signal', '')
        vol_ratio = volume.get('ratio', 1)
        if vol_status == '放量' and vol_signal == '活跃':
            if pct_20d > 0:
                reasons['positive'].append(f"成交量放大（量比{vol_ratio:.1f}），量价配合良好")
            else:
                reasons['negative'].append(f"放量下跌（量比{vol_ratio:.1f}），抛压较大")
        elif vol_status == '缩量':
            reasons['neutral'].append(f"成交量萎缩（量比{vol_ratio:.1f}），市场关注度较低")
        
        # 波动率
        vol_level = volatility.get('level', '')
        if vol_level == '高波动':
            reasons['negative'].append(f"波动率较高（ATR {volatility.get('atr_pct',0):.1f}%），风险较大")
        elif vol_level == '低波动':
            reasons['positive'].append(f"波动率较低（ATR {volatility.get('atr_pct',0):.1f}%），走势稳定")
        
        # 布林带位置
        bb_status = technical.get('bb_status', '')
        if bb_status == '下轨附近':
            reasons['positive'].append("股价处于布林带下轨，具备反弹潜力")
        elif bb_status == '上轨附近':
            reasons['negative'].append("股价处于布林带上轨，短期可能回调")
        
        # ========== 基本面分析理由 ==========
        pe = fundamental.get('pe')
        pe_rating = fundamental.get('pe_rating', '')
        if pe and pe_rating:
            if pe_rating == '低估':
                reasons['positive'].append(f"市盈率{pe:.1f}倍，估值处于低位")
            elif pe_rating == '高估':
                reasons['negative'].append(f"市盈率{pe:.1f}倍，估值偏高")
            else:
                reasons['neutral'].append(f"市盈率{pe:.1f}倍，估值{pe_rating}")
        
        pb = fundamental.get('pb')
        pb_rating = fundamental.get('pb_rating', '')
        if pb and pb_rating:
            if pb_rating == '破净':
                reasons['positive'].append(f"市净率{pb:.2f}倍，股价低于净资产")
            elif pb_rating == '合理':
                reasons['neutral'].append(f"市净率{pb:.2f}倍，估值合理")
        
        roe = fundamental.get('roe')
        profit_rating = fundamental.get('profit_rating', '')
        if roe and profit_rating:
            if profit_rating == '优秀':
                reasons['positive'].append(f"净资产收益率ROE达{roe:.1f}%，盈利能力优秀")
            elif profit_rating == '良好':
                reasons['positive'].append(f"净资产收益率ROE达{roe:.1f}%，盈利能力良好")
            elif profit_rating == '较差':
                reasons['negative'].append(f"净资产收益率ROE仅{roe:.1f}%，盈利能力较差")
        
        growth = fundamental.get('growth_rating', '')
        revenue_yoy = fundamental.get('revenue_yoy')
        profit_yoy = fundamental.get('profit_yoy')
        if growth == '高成长':
            reasons['positive'].append(f"营收同比增长{revenue_yoy:.0f}%，利润同比增长{profit_yoy:.0f}%，高成长性")
        elif growth == '稳定成长':
            reasons['positive'].append(f"营收同比增长{revenue_yoy:.0f}%，利润同比增长{profit_yoy:.0f}%，稳定增长")
        elif growth == '低成长' and revenue_yoy and profit_yoy:
            reasons['negative'].append(f"成长性较弱（营收+{revenue_yoy:.0f}%，利润+{profit_yoy:.0f}%）")
        
        gross_margin = fundamental.get('gross_margin')
        if gross_margin and gross_margin > 40:
            reasons['positive'].append(f"毛利率{gross_margin:.1f}%，盈利空间较大")
        elif gross_margin and gross_margin < 20:
            reasons['negative'].append(f"毛利率{gross_margin:.1f}%，盈利空间较窄")
        
        debt_ratio = fundamental.get('debt_ratio')
        if debt_ratio and debt_ratio > 70:
            reasons['negative'].append(f"资产负债率{debt_ratio:.1f}%，负债水平偏高")
        elif debt_ratio and debt_ratio < 40:
            reasons['positive'].append(f"资产负债率{debt_ratio:.1f}%，财务结构稳健")
        
        # ========== 风险分析 ==========
        risk_items = risk.get('items', [])
        for item in risk_items:
            reasons['negative'].append(item)
        
        # ========== 生成建议和展望 ==========
        # 根据评分生成建议
        if score >= 80:
            advice = '买入'
            outlook = '技术面和基本面均表现优异，多项指标发出积极信号，建议积极配置'
        elif score >= 70:
            advice = '增持'
            outlook = '整体表现良好，具备上涨潜力，可在回调时适当加仓'
        elif score >= 60:
            advice = '持有'
            outlook = '基本面稳健，技术面中性，建议继续持有观察'
        elif score >= 50:
            advice = '观望'
            outlook = '多空因素交织，建议保持观望，等待明确信号'
        elif score >= 40:
            advice = '谨慎'
            outlook = '负面因素较多，存在一定风险，建议控制仓位'
        elif score >= 30:
            advice = '减持'
            outlook = '风险大于机会，建议逐步降低仓位'
        else:
            advice = '卖出'
            outlook = '多项指标发出卖出信号，风险较大，建议及时止损'
        
        # 亮点和风险（各取前5条）
        highlights = reasons['positive'][:5]
        main_risks = reasons['negative'][:5]
        
        return {
            'advice': advice,
            'rating': rating,
            'score': score,
            'outlook': outlook,
            'highlights': highlights,
            'risks': main_risks,
            'all_reasons': reasons  # 保留所有理由供详细展示
        }