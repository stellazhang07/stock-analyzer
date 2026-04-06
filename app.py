"""
股票分析应用 - 主入口（完整修复版）
修复：widget赋值、Tab显示、删除情绪因子、删除icon参数
"""
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import tempfile
import os
from datetime import datetime

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent))

from src.data_fetcher import DataFetcher
from src.data_manager import DataManager
from src.market_state import MarketStateRecognizer
from src.screener import StockScreener
from src.stock_analyzer import StockAnalyzer

# 页面配置
st.set_page_config(
    page_title="股票量化分析系统",
    page_icon="🦁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CSS样式 ====================
st.markdown("""
<style>
    html, body, .stApp { font-size: 13px !important; }
    .main-title {
        font-size: 22px !important; font-weight: 700;
        background: linear-gradient(135deg, #ff6b35 0%, #f7931e 100%);
        background-clip: text; -webkit-background-clip: text; color: transparent;
        margin-bottom: 12px; padding-bottom: 8px; border-bottom: 2px solid #f0f2f6;
        line-height: 1.3;
    }
    .section-title {
        font-size: 15px !important; font-weight: 600; color: #ff6b35;
        margin: 12px 0 8px 0; padding-left: 8px; border-left: 3px solid #ff6b35;
        line-height: 1.4;
    }
    .subsection-title {
        font-size: 14px !important; font-weight: 600; color: #495057;
        margin: 10px 0 6px 0; line-height: 1.4;
    }
    .info-card {
        background: linear-gradient(135deg, #f8f9fa 0%, #ffffff 100%);
        border-radius: 8px; padding: 12px; margin: 6px 0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08); border: 1px solid #e9ecef;
        font-size: 13px;
    }
    .metric-card {
        background: white; border-radius: 8px; padding: 10px 8px;
        text-align: center; box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        border: 1px solid #e9ecef; font-size: 13px;
    }
    .metric-value { font-size: 20px !important; font-weight: 700; color: #ff6b35; line-height: 1.2; }
    .metric-label { font-size: 12px !important; color: #6c757d; font-weight: 500; margin-bottom: 2px; }
    .strategy-card-horizontal {
        background: linear-gradient(135deg, #fff5eb 0%, #ffffff 100%);
        border-radius: 8px; padding: 12px; margin: 8px 0; border: 1px solid #ffe0b5;
        display: flex; gap: 16px; flex-wrap: wrap; font-size: 13px;
    }
    .strategy-left { flex: 1; min-width: 200px; }
    .strategy-right { flex: 2; min-width: 280px; }
    .stDataFrame { border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.08); font-size: 12px !important; }
    .stDataFrame th { font-size: 12px !important; padding: 6px 8px !important; }
    .stDataFrame td { font-size: 12px !important; padding: 6px 8px !important; }
    .stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] {
        border-radius: 6px; border: 1px solid #e9ecef; font-size: 13px !important; min-height: 32px !important;
    }
    .stSlider { padding: 0 0 8px 0 !important; }
    .stSlider div[data-baseweb="slider"] { height: 4px !important; }
    .stButton button {
        background: linear-gradient(180deg, #f0f2f6 0%, #e0e4e8 100%); border: 1px solid #cbd0d6;
        color: #4a5568; padding: 4px 12px; border-radius: 6px; font-size: 13px !important;
        font-weight: 500; box-shadow: 0 1px 2px rgba(0,0,0,0.05); transition: all 0.2s ease; min-height: 32px;
    }
    .stButton button:hover {
        background: linear-gradient(180deg, #ff6b35 0%, #e85d2a 100%); border-color: #ff6b35;
        color: white; transform: translateY(-1px); box-shadow: 0 2px 4px rgba(255,107,53,0.3);
    }
    .stButton button[kind="primary"] {
        background: linear-gradient(180deg, #ff6b35 0%, #e85d2a 100%) !important;
        border-color: #ff6b35 !important; color: white !important;
    }
    .streamlit-expanderHeader { font-size: 13px !important; font-weight: 600 !important; padding: 8px 12px !important; min-height: 36px !important; }
    .streamlit-expanderContent { font-size: 13px !important; padding: 8px 12px !important; }
    .stCheckbox, .stRadio { font-size: 13px !important; }
    div[data-testid="stCheckbox"] span, div[data-testid="stRadio"] span { font-size: 13px !important; }
    .row-widget.stHorizontal { gap: 8px !important; }
    .stAlert { padding: 8px 12px !important; font-size: 13px !important; margin: 8px 0 !important; }
    .stAlert > div { font-size: 13px !important; }
    hr { margin: 12px 0 !important; }
    .strategy-table { width: 100%; border-collapse: collapse; font-size: 12px !important; }
    .strategy-table th, .strategy-table td { border: 1px solid #e9ecef; padding: 6px 8px; text-align: left; }
    .strategy-table th { background-color: #f8f9fa; font-weight: 600; font-size: 12px !important; }
    @media (max-width: 1200px) {
        .strategy-card-horizontal { flex-direction: column; }
        .strategy-left, .strategy-right { min-width: 100%; }
    }
    .block-container { padding-top: 1rem !important; padding-bottom: 1rem !important; max-width: 100% !important; }
    p { margin-bottom: 8px !important; line-height: 1.5 !important; }
    ul, ol { margin: 6px 0 !important; padding-left: 20px !important; }
    li { margin: 2px 0 !important; line-height: 1.5 !important; }
</style>
""", unsafe_allow_html=True)

# ==================== 初始化 session state ====================
def init_session_state():
    defaults = {
        'initialized': False, 'fetcher': None, 'manager': None, 'market_recognizer': None,
        'screener': None, 'analyzer': None, 'custom_stock_pool': None, 'index_data': {},
        'last_result': None, 'current_pool_type': 'all', 'custom_pool_id': None,
        'custom_pool_df': None, 'current_tab': '选股', 'current_sentiment': '中性',
        'select_mode': "混合模式", 'recommended_mode': None, 'recommended_order': None,
        'tech_weight': 50, 'fund_weight': 30, 'money_weight': 20,
        'tech_mode': "软性打分", 'fund_mode': "软性打分", 'money_mode': "软性打分",
        'tech_min_score': 50, 'fund_min_score': 50, 'money_min_score': 50,
        'exclude_st': True, 'exclude_suspend': True, 'exclude_limit': False, 'exclude_new': True,
        'min_market_cap': 50, 'max_market_cap': 2000,
        'tech_ma_bullish': 20, 'tech_rsi_oversold': 0, 'tech_macd_golden': 20,
        'tech_price_range': 20, 'tech_rsi_range': 20, 'tech_volume_break': 10,
        'tech_low_volatility': 0, 'tech_bb_lower': 0, 'tech_bb_upper': 0, 'tech_macd_divergence': 10,
        'price_min': -10.0, 'price_max': 20.0, 'rsi_min': 30.0, 'rsi_max': 70.0,
        'fund_pe': 25, 'fund_pb': 25, 'fund_roe': 25, 'fund_revenue_growth': 15,
        'fund_profit_growth': 10, 'fund_gross_margin': 0, 'fund_debt_ratio': 0,
        'pe_max': 30, 'pb_max': 3.0, 'roe_min': 10, 'revenue_growth_min': 15,
        'profit_growth_min': 15, 'gross_margin_min': 25,
        'money_north': 35, 'money_main': 35, 'money_margin': 15, 'money_turnover': 15,
        'north_days': 3, 'main_days': 1, 'margin_days': 3,
        'turnover_min': 2.0, 'turnover_max': 15.0,
        'layer_order': ["技术面", "基本面", "资金面"],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()

def init_modules():
    with st.spinner('正在初始化系统...'):
        st.session_state.fetcher = DataFetcher()
        st.session_state.manager = DataManager()
        st.session_state.market_recognizer = MarketStateRecognizer()
        st.session_state.screener = StockScreener(st.session_state.fetcher, st.session_state.manager)
        st.session_state.analyzer = StockAnalyzer(st.session_state.fetcher, st.session_state.manager, st.session_state.market_recognizer)
        st.session_state.initialized = True

def load_index_data():
    index_config = {'000300': '沪深300', '000905': '中证500', '399006': '创业板指'}
    index_data = {}
    for code, name in index_config.items():
        df = st.session_state.manager.load_index_data(code)
        if df is not None and len(df) > 0:
            index_data[code] = {'df': df, 'name': name}
    return index_data, index_config

def get_index_state(index_data):
    states = {}
    for code, data in index_data.items():
        try:
            state, features = st.session_state.market_recognizer.recognize_state(data['df'])
            states[code] = {'name': data['name'], 'state': state.value, 'trend_20d': features.get('trend_20d', 0), 'rsi': features.get('rsi', 50), 'vol_state': features.get('vol_state', '未知')}
        except Exception as e:
            states[code] = {'name': data['name'], 'state': '计算失败', 'trend_20d': 0, 'rsi': 50, 'vol_state': '未知'}
    return states

def get_stock_pool(pool_type: str, custom_df=None, custom_pool_id=None) -> pd.DataFrame:
    fetcher = st.session_state.fetcher
    try:
        if pool_type == 'all': return fetcher.get_stock_list(list_type='all')
        elif pool_type == 'hs300': return fetcher.get_stock_list(list_type='hs300')
        elif pool_type == 'zz500': return fetcher.get_stock_list(list_type='zz500')
        elif pool_type == 'cyb': return fetcher.get_stock_list(list_type='cyb')
        elif pool_type == 'custom':
            if custom_pool_id: return st.session_state.manager.load_custom_pool(custom_pool_id)
            elif custom_df is not None and len(custom_df) > 0: return custom_df
            return pd.DataFrame()
        else: return fetcher.get_stock_list(list_type='all')
    except Exception as e:
        st.error(f"获取股票池失败: {e}")
        return pd.DataFrame()

# ==================== 侧边栏 ====================
with st.sidebar:
    st.markdown("""
    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 16px; padding: 8px 0; border-bottom: 2px solid #f0f2f6;">
        <span style="font-size: 36px;">🦁</span>
        <div>
            <div style="font-size: 18px; font-weight: 700; color: #ff6b35;">股票量化分析</div>
            <div style="font-size: 12px; color: #6c757d;">V1.2-2026 | 智能选股</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    if not st.session_state.initialized:
        if st.button("🚀 初始化系统", use_container_width=True):
            init_modules()
            st.rerun()
        st.info("点击初始化开始使用")
        st.stop()
    
    st.markdown('<div style="font-size: 14px; font-weight: 600; color: #ff6b35; margin-bottom: 8px;">📋 股票池</div>', unsafe_allow_html=True)
    
    all_pools = st.session_state.manager.get_all_pools()
    pool_options = {f"{info.get('name', pid)} ({info.get('stock_count', 0)}只)": pid for pid, info in all_pools.items()}
    pool_display_list = list(pool_options.keys())
    current_pool_info = st.session_state.manager.get_current_pool_info()
    current_pool_id = current_pool_info.get('id', 'all')
    current_index = next((i for i, (d, p) in enumerate(pool_options.items()) if p == current_pool_id), 0)
    
    selected_display = st.selectbox("选择股票池", options=pool_display_list, index=current_index, key="pool_selector", label_visibility="collapsed")
    selected_pool_id = pool_options[selected_display]
    if selected_pool_id != current_pool_id:
        if st.session_state.manager.set_current_pool(selected_pool_id):
            st.session_state.current_pool_type = selected_pool_id
            st.rerun()
    
    pool_info = st.session_state.manager.get_current_pool_info()
    stock_pool = get_stock_pool(pool_info.get('type', 'all'), custom_pool_id=selected_pool_id if pool_info.get('type') == 'custom' else None)
    st.caption(f"📊 当前共 {len(stock_pool)} 只股票")
    
    with st.expander("📤 上传自定义股票池", expanded=False):
        st.caption("支持 CSV 或 TXT 格式")
        uploaded_file = st.file_uploader("选择文件", type=['csv', 'txt'], label_visibility="collapsed")
        pool_name = st.text_input("股票池名称", placeholder="例如: 我的自选股", label_visibility="collapsed")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("📥 导入", use_container_width=True):
                if uploaded_file is not None and pool_name:
                    try:
                        with tempfile.NamedTemporaryFile(mode='wb', suffix=Path(uploaded_file.name).suffix, delete=False) as tmp_file:
                            tmp_file.write(uploaded_file.getbuffer())
                            tmp_path = tmp_file.name
                        df = st.session_state.fetcher.get_custom_stock_list(tmp_path, refresh=True)
                        if len(df) > 0:
                            pool_id = st.session_state.manager.save_custom_pool(pool_name=pool_name, df=df, description=f"从 {uploaded_file.name} 导入", file_source=uploaded_file.name)
                            st.session_state.manager.set_current_pool(pool_id)
                            st.success(f"✅ 导入 {len(df)} 只")
                            st.rerun()
                        else:
                            st.error("文件解析失败")
                        os.unlink(tmp_path)
                    except Exception as e:
                        st.error(f"导入失败: {e}")
                else:
                    if not uploaded_file: st.warning("请选择文件")
                    if not pool_name: st.warning("请输入名称")
        
        with col2:
            custom_pools = {k: v for k, v in all_pools.items() if v.get('type') == 'custom'}
            if custom_pools:
                st.caption("已导入的池:")
                for pool_id, info in custom_pools.items():
                    col_a, col_b = st.columns([3, 1])
                    with col_a: st.caption(f"📁 {info.get('name')} ({info.get('stock_count', 0)}只)")
                    with col_b:
                        if st.button("🗑️", key=f"del_{pool_id}", help="删除"):
                            if st.session_state.manager.delete_custom_pool(pool_id):
                                st.success(f"已删除")
                                st.rerun()
    
    st.markdown("---")
    st.markdown('<div style="font-size: 14px; font-weight: 600; color: #ff6b35; margin-bottom: 8px;">📈 指数全景</div>', unsafe_allow_html=True)
    
    index_data, _ = load_index_data()
    
    if index_data:
        for code, data in index_data.items():
            try:
                state, features = st.session_state.market_recognizer.recognize_state(data['df'])
                state_value = state.value
                icon, state_color = ("🔴", "#dc3545") if ("牛" in state_value or "涨" in state_value) else ("🟢", "#28a745") if ("熊" in state_value or "跌" in state_value) else ("🟡", "#ffc107")
                trend_20d, rsi, vol_ratio, atr_pct = features.get('trend_20d', 0), features.get('rsi', 50), features.get('vol_ratio', 1.0), features.get('atr_pct', 2.5)
                ma_bullish = features.get('ma_bullish', False)
                trend_desc, trend_color = ("多头", "#dc3545") if ma_bullish else ("空头", "#28a745") if trend_20d < -5 else ("纠缠", "#ffc107")
                macd_val, macd_signal = features.get('macd', 0), features.get('macd_signal', 0)
                macd_status, macd_color = ("金叉", "#dc3545") if macd_val > macd_signal else ("死叉", "#28a745")
                vol_desc, vol_color = (f"放量{vol_ratio:.1f}x", "#dc3545") if vol_ratio >= 1.5 else (f"缩量{vol_ratio:.1f}x", "#28a745") if vol_ratio <= 0.7 else (f"平量{vol_ratio:.1f}x", "#6c757d")
                vol_level, vol_level_color = ("低", "#28a745") if atr_pct < 2 else ("高", "#dc3545") if atr_pct > 4 else ("中", "#6c757d")
                
                st.markdown(f'<div style="font-size: 13px; margin-bottom: 2px;"><strong>{data["name"]}</strong> <span style="color:{state_color}; font-size: 12px;">{icon} {state_value}</span></div>', unsafe_allow_html=True)
                st.markdown(f'<div style="font-size: 11px; color: #6c757d; margin-bottom: 2px;">趋势:<span style="color:{trend_color}">{trend_desc}</span>({trend_20d:+.1f}%) | 动量:RSI{rsi:.0f} <span style="color:{macd_color}">{macd_status}</span></div>', unsafe_allow_html=True)
                st.markdown(f'<div style="font-size: 11px; color: #6c757d; margin-bottom: 8px;">量能:<span style="color:{vol_color}">{vol_desc}</span> | 波动:<span style="color:{vol_level_color}">{vol_level}</span></div>', unsafe_allow_html=True)
            except Exception as e:
                st.markdown(f'<div style="font-size: 13px;"><strong>{data["name"]}</strong> ⚠️ 失败</div>', unsafe_allow_html=True)
    else:
        st.warning("暂无指数数据")
    
    st.caption("数据源: Tushare Pro")

# ==================== 页面导航 ====================
# 添加顶部间距防止标题被遮挡
st.markdown('<div style="padding-top: 30px;"></div>', unsafe_allow_html=True)
st.markdown('<div class="main-title">🦁 股票量化分析系统</div>', unsafe_allow_html=True)

nav_col1, nav_col2, nav_col3, nav_col4 = st.columns(4)

with nav_col1:
    is_active = st.session_state.current_tab == "选股"
    if st.button("🎯 智能选股", use_container_width=True, type="primary" if is_active else "secondary", key="nav_stock_pick"):
        st.session_state.current_tab = "选股"
        st.rerun()

with nav_col2:
    is_active = st.session_state.current_tab == "诊断"
    if st.button("🔍 个股诊断", use_container_width=True, type="primary" if is_active else "secondary", key="nav_diagnosis"):
        st.session_state.current_tab = "诊断"
        st.rerun()

with nav_col3:
    is_active = st.session_state.current_tab == "市场"
    if st.button("📈 市场状态", use_container_width=True, type="primary" if is_active else "secondary", key="nav_market"):
        st.session_state.current_tab = "市场"
        st.rerun()

with nav_col4:
    is_active = st.session_state.current_tab == "数据"
    if st.button("⚙️ 数据管理", use_container_width=True, type="primary" if is_active else "secondary", key="nav_data"):
        st.session_state.current_tab = "数据"
        st.rerun()

st.markdown("---")

# ==================== 智能选股 ====================
if st.session_state.current_tab == "选股":
    select_mode = st.radio("选择选股模式", options=["权重选股", "层级筛选", "混合模式"], index=["权重选股", "层级筛选", "混合模式"].index(st.session_state.select_mode), horizontal=True, label_visibility="collapsed")
    
    if select_mode != st.session_state.select_mode:
        st.session_state.select_mode = select_mode
        st.rerun()
    
    if select_mode == "权重选股":
        st.info("📌 **权重选股**：所有层级软性打分，按权重计算综合得分排序")
        st.session_state.tech_mode = "软性打分"
        st.session_state.fund_mode = "软性打分"
        st.session_state.money_mode = "软性打分"
        show_weights = True
    elif select_mode == "层级筛选":
        st.info("📌 **层级筛选**：所有层级硬性筛选，层层递进，不计算得分")
        st.session_state.tech_mode = "硬性筛选"
        st.session_state.fund_mode = "硬性筛选"
        st.session_state.money_mode = "硬性筛选"
        show_weights = False
    else:
        st.info("📌 **混合模式**：为每个层级独立选择筛选模式")
        show_weights = True

    st.markdown("---")
    st.markdown('<div class="section-title">💡 策略指导</div>', unsafe_allow_html=True)
    
    pool_info = st.session_state.manager.get_current_pool_info()
    pool_type = pool_info.get('type', 'all')
    pool_index_map = {'all': '000300', 'hs300': '000300', 'zz500': '000905', 'cyb': '399006'}
    index_code = pool_index_map.get(pool_type, None)
    
    sentiment = "中性"
    is_custom = pool_type == 'custom'
    
    if not is_custom and index_code and index_code in index_data:
        data = index_data[index_code]
        try:
            state, features = st.session_state.market_recognizer.recognize_state(data['df'])
            state_value = state.value
            if "牛" in state_value: sentiment = "乐观"
            elif "涨" in state_value and "慢" not in state_value: sentiment = "偏乐观"
            elif "熊" in state_value: sentiment = "悲观"
            elif "跌" in state_value: sentiment = "偏悲观"
            else: sentiment = "中性"
        except:
            is_custom = True
    
    st.session_state.current_sentiment = sentiment
    
    if sentiment == "乐观":
        recommended_mode, recommended_weights, recommended_order = "权重选股", {"技术面": 60, "资金面": 25, "基本面": 15}, ["技术面", "资金面", "基本面"]
    elif sentiment == "偏乐观":
        recommended_mode, recommended_mode_config, recommended_order = "混合模式", {"技术面": {"mode": "硬性筛选", "min_score": 50}, "基本面": {"mode": "软性打分", "min_score": 0}, "资金面": {"mode": "软性打分", "min_score": 0}}, ["技术面", "基本面", "资金面"]
    elif sentiment == "中性":
        recommended_mode, recommended_mode_config, recommended_order = "混合模式", {"技术面": {"mode": "软性打分", "min_score": 0}, "基本面": {"mode": "硬性筛选", "min_score": 50}, "资金面": {"mode": "软性打分", "min_score": 0}}, ["基本面", "技术面", "资金面"]
    else:
        recommended_mode, recommended_order = "层级筛选", ["技术面", "基本面", "资金面"]
    
    sentiment_display = {"乐观": "乐观 🔴", "偏乐观": "偏乐观 🔴", "中性": "中性 🟡", "偏悲观": "偏悲观 🟢", "悲观": "悲观 🟢"}.get(sentiment, "中性 🟡")
    
    st.markdown('<div class="strategy-card-horizontal">', unsafe_allow_html=True)
    col_left, col_right = st.columns([1, 1.5])
    
    with col_left:
        if not is_custom:
            st.markdown(f"**当前股票池**: {pool_info.get('name', '未知')}")
            st.markdown(f"**对应指数**: {data['name'] if index_code in index_data else '无'}")
            st.markdown(f"**市场情绪**: <span style='font-weight:600;'>{sentiment_display}</span>", unsafe_allow_html=True)
        else:
            st.markdown(f"**当前股票池**: {pool_info.get('name', '未知')}")
            st.markdown(f"**类型**: 自定义股票池")
    
    with col_right:
        if not is_custom:
            st.markdown(f"**推荐模式**: <strong>{recommended_mode}</strong> <span style='color: #6c757d; font-size: 12px;'>（基于{sentiment}市场）</span>", unsafe_allow_html=True)
            
            if recommended_mode == "权重选股":
                weights_str = " | ".join([f"{k}{v}%" for k, v in recommended_weights.items() if v > 0])
                st.markdown(f"**建议权重**: {weights_str}")
                st.markdown(f"**执行顺序**: {' → '.join(recommended_order)}")
                if st.button("✨ 应用推荐配置", key="apply_weight", type="primary"):
                    st.session_state.select_mode = recommended_mode
                    st.session_state.tech_weight = recommended_weights["技术面"]
                    st.session_state.fund_weight = recommended_weights["基本面"]
                    st.session_state.money_weight = recommended_weights["资金面"]
                    st.session_state.layer_order = recommended_order
                    st.rerun()
            elif recommended_mode == "层级筛选":
                st.markdown(f"**执行顺序**: {' → '.join(recommended_order)}")
                st.caption("每层硬性筛选，不达标直接淘汰")
                if st.button("✨ 应用推荐配置", key="apply_layer", type="primary"):
                    st.session_state.select_mode = recommended_mode
                    st.session_state.layer_order = recommended_order
                    st.rerun()
            else:
                mode_items = [f"{k}{v['mode']}" for k, v in recommended_mode_config.items() if v['mode'] != "软性打分"]
                st.markdown(f"**配置**: {' | '.join(mode_items)}")
                st.markdown(f"**执行顺序**: {' → '.join(recommended_order)}")
                if st.button("✨ 应用推荐配置", key="apply_mix", type="primary"):
                    st.session_state.select_mode = recommended_mode
                    st.session_state.layer_order = recommended_order
                    for k, v in recommended_mode_config.items():
                        if k == "技术面": st.session_state.tech_mode, st.session_state.tech_min_score = v['mode'], v['min_score']
                        elif k == "基本面": st.session_state.fund_mode, st.session_state.fund_min_score = v['mode'], v['min_score']
                        elif k == "资金面": st.session_state.money_mode, st.session_state.money_min_score = v['mode'], v['min_score']
                    st.rerun()
        else:
            st.info("自定义股票池，请手动配置参数")
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    with st.expander("🎯 完整策略说明", expanded=False):
        st.markdown("""
        <table class="strategy-table">
            <tr><th>市场状态</th><th>推荐模式</th><th>筛选逻辑</th></tr>
            <tr><td>🔴 乐观</td><td>权重选股</td><td>所有层级软性打分，按权重综合排序</td></tr>
            <tr><td>🔴 偏乐观</td><td>混合模式</td><td>技术面硬性筛选 + 基本面/资金面软性打分</td></tr>
            <tr><td>🟡 中性</td><td>混合模式</td><td>基本面硬性筛选 + 技术面/资金面软性打分</td></tr>
            <tr><td>🟢 偏悲观</td><td>层级筛选</td><td>所有层级硬性筛选，层层淘汰</td></tr>
            <tr><td>🟢 悲观</td><td>层级筛选</td><td>所有层级硬性筛选，层层淘汰</td></tr>
        </table>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # 基础硬性条件 - 修复widget赋值
    with st.expander("📌 第1层：基础硬性条件", expanded=True):
        col1, col2 = st.columns([1, 1])
        with col1:
            st.markdown('<div class="subsection-title">🚫 剔除条件</div>', unsafe_allow_html=True)
            st.checkbox("ST股票", value=st.session_state.exclude_st, key="exclude_st")
            st.checkbox("停牌股票", value=st.session_state.exclude_suspend, key="exclude_suspend")
            st.checkbox("涨跌停股票", value=st.session_state.exclude_limit, key="exclude_limit")
            st.checkbox("次新股(<60天)", value=st.session_state.exclude_new, key="exclude_new")
        with col2:
            st.markdown('<div class="subsection-title">💰 市值范围（亿）</div>', unsafe_allow_html=True)
            cap_col1, cap_col2 = st.columns(2)
            with cap_col1: 
                st.number_input("最小市值", min_value=0, max_value=10000, value=st.session_state.min_market_cap, step=50, key="min_market_cap")
            with cap_col2: 
                st.number_input("最大市值", min_value=0, max_value=10000, value=st.session_state.max_market_cap, step=50, key="max_market_cap")
            exclude_list = []
            if st.session_state.exclude_st: exclude_list.append('ST')
            if st.session_state.exclude_suspend: exclude_list.append('停牌')
            if st.session_state.exclude_limit: exclude_list.append('涨跌停')
            if st.session_state.exclude_new: exclude_list.append('次新股')
            exclude_text = "、".join(exclude_list) if exclude_list else "无"
            st.caption(f"市值 {st.session_state.min_market_cap}亿 - {st.session_state.max_market_cap}亿，剔除：{exclude_text}")
    
    st.markdown("---")
    
    # 混合模式配置 - 修复widget赋值
    if select_mode == "混合模式":
        st.markdown('<div class="section-title">🔧 各层筛选模式</div>', unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        with col1:
            tech_mode_selected = st.selectbox("技术面", options=["软性打分", "硬性筛选"], index=0 if st.session_state.tech_mode == "软性打分" else 1, key="tech_mode_mix")
            if tech_mode_selected != st.session_state.tech_mode:
                st.session_state.tech_mode = tech_mode_selected
            if st.session_state.tech_mode == "硬性筛选": 
                st.slider("技术面最低得分", min_value=0, max_value=100, value=st.session_state.tech_min_score, step=5, key="tech_min_score_mix")
        with col2:
            fund_mode_selected = st.selectbox("基本面", options=["软性打分", "硬性筛选"], index=0 if st.session_state.fund_mode == "软性打分" else 1, key="fund_mode_mix")
            if fund_mode_selected != st.session_state.fund_mode:
                st.session_state.fund_mode = fund_mode_selected
            if st.session_state.fund_mode == "硬性筛选": 
                st.slider("基本面最低得分", min_value=0, max_value=100, value=st.session_state.fund_min_score, step=5, key="fund_min_score_mix")
        with col3:
            money_mode_selected = st.selectbox("资金面", options=["软性打分", "硬性筛选"], index=0 if st.session_state.money_mode == "软性打分" else 1, key="money_mode_mix")
            if money_mode_selected != st.session_state.money_mode:
                st.session_state.money_mode = money_mode_selected
            if st.session_state.money_mode == "硬性筛选": 
                st.slider("资金面最低得分", min_value=0, max_value=100, value=st.session_state.money_min_score, step=5, key="money_min_score_mix")
        st.markdown("---")
    
    # 权重配置 - 修复widget赋值
    if show_weights:
        with st.expander("⚖️ 各层权重配置（总和必须为100%）", expanded=True):
            st.caption("设置技术面、基本面、资金面在最终得分中的权重")
            w_col1, w_col2, w_col3 = st.columns(3)
            with w_col1: 
                st.number_input("技术面(%)", min_value=0, max_value=100, value=st.session_state.tech_weight, step=5, key="tech_weight")
            with w_col2: 
                st.number_input("基本面(%)", min_value=0, max_value=100, value=st.session_state.fund_weight, step=5, key="fund_weight")
            with w_col3: 
                st.number_input("资金面(%)", min_value=0, max_value=100, value=st.session_state.money_weight, step=5, key="money_weight")
            
            total_weight = st.session_state.tech_weight + st.session_state.fund_weight + st.session_state.money_weight
            
            if total_weight == 100: 
                st.success(f"✅ 权重总和: {total_weight}%")
            else: 
                st.error(f"❌ 权重总和: {total_weight}%，必须为100%")
            
            if total_weight != 100:
                if st.button("🔧 自动平衡权重", key="auto_balance"):
                    active_layers, weights = [], []
                    if st.session_state.tech_weight > 0: active_layers.append("tech"); weights.append(st.session_state.tech_weight)
                    if st.session_state.fund_weight > 0: active_layers.append("fund"); weights.append(st.session_state.fund_weight)
                    if st.session_state.money_weight > 0: active_layers.append("money"); weights.append(st.session_state.money_weight)
                    
                    if len(active_layers) > 0:
                        total = sum(weights)
                        new_weights = [int(w/total*100) for w in weights]
                        remainder = 100 - sum(new_weights)
                        if remainder > 0: new_weights[0] += remainder
                        
                        for i, layer in enumerate(active_layers):
                            if layer == "tech": st.session_state.tech_weight = new_weights[i]
                            elif layer == "fund": st.session_state.fund_weight = new_weights[i]
                            elif layer == "money": st.session_state.money_weight = new_weights[i]
                        st.rerun()
        
        st.markdown("---")
    else:
        st.info("📌 **层级筛选模式**：不计算权重得分，仅按硬性条件层层筛选")
        st.markdown("---")
    
    # 筛选顺序配置
    active_layers = []
    if st.session_state.tech_weight > 0 or st.session_state.tech_mode == "硬性筛选": active_layers.append("技术面")
    if st.session_state.fund_weight > 0 or st.session_state.fund_mode == "硬性筛选": active_layers.append("基本面")
    if st.session_state.money_weight > 0 or st.session_state.money_mode == "硬性筛选": active_layers.append("资金面")
    
    with st.expander("📋 筛选顺序配置", expanded=True):
        if len(active_layers) == 0: 
            st.warning("请至少为一个层级设置权重>0或选择硬性筛选")
        else:
            st.caption(f"配置各层级的执行顺序（当前：基础层 → {' → '.join(st.session_state.layer_order)}）")
            new_order = []
            for i, layer in enumerate(st.session_state.layer_order):
                if layer in active_layers:
                    idx = active_layers.index(layer) if layer in active_layers else 0
                    selected = st.selectbox(f"第{i+2}层", options=active_layers, index=idx, key=f"order_{i}")
                    new_order.append(selected)
            
            if len(set(new_order)) != len(new_order): 
                st.error("❌ 顺序重复，请确保每个层级只出现一次")
            else:
                st.session_state.layer_order = new_order
                st.info(f"📌 当前顺序：基础层 → {' → '.join(new_order)}")
    
    st.markdown("---")
    
    # 技术面配置 - 完全修复widget赋值
    tech_active = st.session_state.tech_weight > 0 or st.session_state.tech_mode == "硬性筛选"
    
    with st.expander("📊 技术面筛选", expanded=tech_active):
        if not tech_active: 
            st.info("技术面权重为0且未启用硬性筛选，本层不参与筛选")
        else:
            if st.session_state.tech_weight > 0: 
                st.markdown(f"**本层权重**: {st.session_state.tech_weight}% | 因子权重总和需为100")
            st.markdown(f"**筛选模式**: {st.session_state.tech_mode}" + (f" | 最低得分: {st.session_state.tech_min_score}分" if st.session_state.tech_mode == "硬性筛选" else ""))
            
            # 因子权重输入 - 紧凑3列布局（按相关性分组）
            f_col1, f_col2, f_col3 = st.columns(3)
            with f_col1:
                st.caption("📈 趋势类")
                st.number_input("均线多头排列", min_value=0, max_value=100, value=st.session_state.tech_ma_bullish, step=5, key="tech_ma_bullish")
                st.number_input("MACD金叉", min_value=0, max_value=100, value=st.session_state.tech_macd_golden, step=5, key="tech_macd_golden")
                st.number_input("放量突破", min_value=0, max_value=100, value=st.session_state.tech_volume_break, step=5, key="tech_volume_break")
            with f_col2:
                st.caption("⚡ 动量类")
                st.number_input("RSI超卖(<30)", min_value=0, max_value=100, value=st.session_state.tech_rsi_oversold, step=5, key="tech_rsi_oversold")
                st.number_input("RSI范围(30-70)", min_value=0, max_value=100, value=st.session_state.tech_rsi_range, step=5, key="tech_rsi_range")
                st.number_input("MACD底背离", min_value=0, max_value=100, value=st.session_state.tech_macd_divergence, step=5, key="tech_macd_divergence", help="价格新低但MACD未新低，熊市重要信号")
            with f_col3:
                st.caption("📊 波动/区间")
                st.number_input("低波动(ATR<3%)", min_value=0, max_value=100, value=st.session_state.tech_low_volatility, step=5, key="tech_low_volatility")
                st.number_input("布林带下轨", min_value=0, max_value=100, value=st.session_state.tech_bb_lower, step=5, key="tech_bb_lower")
                st.number_input("20日涨跌幅区间", min_value=0, max_value=100, value=st.session_state.tech_price_range, step=5, key="tech_price_range")

            if st.session_state.tech_rsi_oversold > 0 and st.session_state.tech_rsi_range > 0: 
                st.warning("⚠️ **因子冲突**：RSI超卖和RSI范围同时启用会导致逻辑冲突")

            st.markdown("---")
            st.markdown('<div class="subsection-title">📏 技术面阈值</div>', unsafe_allow_html=True)
            t_col1, t_col2 = st.columns(2)
            with t_col1:
                st.slider("20日最小涨幅(%)", min_value=-50.0, max_value=50.0, value=st.session_state.price_min, step=5.0, key="price_min")
                st.slider("20日最大涨幅(%)", min_value=-50.0, max_value=50.0, value=st.session_state.price_max, step=5.0, key="price_max")
                st.caption(f"当前区间: {st.session_state.price_min:.0f}% ~ {st.session_state.price_max:.0f}%")
            with t_col2:
                st.slider("RSI最小值", min_value=0.0, max_value=100.0, value=st.session_state.rsi_min, step=5.0, key="rsi_min")
                st.slider("RSI最大值", min_value=0.0, max_value=100.0, value=st.session_state.rsi_max, step=5.0, key="rsi_max")
                st.caption(f"当前范围: {st.session_state.rsi_min:.0f} ~ {st.session_state.rsi_max:.0f}")
            
            tech_total = sum([st.session_state.tech_ma_bullish, st.session_state.tech_rsi_oversold, st.session_state.tech_macd_golden, st.session_state.tech_price_range, st.session_state.tech_rsi_range, st.session_state.tech_volume_break, st.session_state.tech_low_volatility, st.session_state.tech_bb_lower, st.session_state.tech_macd_divergence])
            if tech_total != 100 and tech_total > 0: 
                st.warning(f"⚠️ 技术面因子权重总和: {tech_total}/100")
            elif tech_total == 100: 
                st.success(f"✅ 技术面因子权重总和: {tech_total}")
    
    st.markdown("---")
    
    # 基本面配置 - 完全修复widget赋值
    fund_active = st.session_state.fund_weight > 0 or st.session_state.fund_mode == "硬性筛选"
    
    with st.expander("💰 基本面筛选", expanded=fund_active):
        if not fund_active: 
            st.info("基本面权重为0且未启用硬性筛选，本层不参与筛选")
        else:
            if st.session_state.fund_weight > 0: 
                st.markdown(f"**本层权重**: {st.session_state.fund_weight}% | 因子权重总和需为100")
            st.markdown(f"**筛选模式**: {st.session_state.fund_mode}" + (f" | 最低得分: {st.session_state.fund_min_score}分" if st.session_state.fund_mode == "硬性筛选" else ""))
            
            f_col1, f_col2, f_col3 = st.columns(3)
            with f_col1:
                st.number_input("PE(市盈率)", min_value=0, max_value=100, value=st.session_state.fund_pe, step=5, key="fund_pe")
                st.number_input("PB(市净率)", min_value=0, max_value=100, value=st.session_state.fund_pb, step=5, key="fund_pb")
                st.number_input("ROE(净资产收益率)", min_value=0, max_value=100, value=st.session_state.fund_roe, step=5, key="fund_roe")
            with f_col2:
                st.number_input("营收增长率", min_value=0, max_value=100, value=st.session_state.fund_revenue_growth, step=5, key="fund_revenue_growth")
                st.number_input("利润增长率", min_value=0, max_value=100, value=st.session_state.fund_profit_growth, step=5, key="fund_profit_growth")
                st.number_input("毛利率", min_value=0, max_value=100, value=st.session_state.fund_gross_margin, step=5, key="fund_gross_margin")
            with f_col3:
                st.number_input("资产负债率(越低越好)", min_value=0, max_value=100, value=st.session_state.fund_debt_ratio, step=5, key="fund_debt_ratio")
            
            st.markdown("---")
            st.markdown('<div class="subsection-title">📏 基本面阈值</div>', unsafe_allow_html=True)
            th_col1, th_col2, th_col3 = st.columns(3)
            with th_col1:
                st.number_input("PE最大值", min_value=0, max_value=100, value=st.session_state.pe_max, step=5, key="pe_max")
                st.number_input("PB最大值", min_value=0.0, max_value=10.0, value=st.session_state.pb_max, step=0.5, key="pb_max")
            with th_col2:
                st.number_input("ROE最小值(%)", min_value=0, max_value=50, value=st.session_state.roe_min, step=5, key="roe_min")
                st.number_input("营收增长率最小值(%)", min_value=0, max_value=100, value=st.session_state.revenue_growth_min, step=5, key="revenue_min")
            with th_col3:
                st.number_input("利润增长率最小值(%)", min_value=0, max_value=100, value=st.session_state.profit_growth_min, step=5, key="profit_min")
                st.number_input("毛利率最小值(%)", min_value=0, max_value=100, value=st.session_state.gross_margin_min, step=5, key="margin_min")
            
            fund_total = sum([st.session_state.fund_pe, st.session_state.fund_pb, st.session_state.fund_roe, st.session_state.fund_revenue_growth, st.session_state.fund_profit_growth, st.session_state.fund_gross_margin, st.session_state.fund_debt_ratio])
            if fund_total != 100 and fund_total > 0: 
                st.warning(f"⚠️ 基本面因子权重总和: {fund_total}/100")
            elif fund_total == 100: 
                st.success(f"✅ 基本面因子权重总和: {fund_total}")
    
    st.markdown("---")
    
    # 资金面配置 - 完全修复widget赋值
    money_active = st.session_state.money_weight > 0 or st.session_state.money_mode == "硬性筛选"
    
    with st.expander("💵 资金面筛选", expanded=money_active):
        if not money_active: 
            st.info("资金面权重为0且未启用硬性筛选，本层不参与筛选")
        else:
            if st.session_state.money_weight > 0: 
                st.markdown(f"**本层权重**: {st.session_state.money_weight}% | 因子权重总和需为100")
            st.markdown(f"**筛选模式**: {st.session_state.money_mode}" + (f" | 最低得分: {st.session_state.money_min_score}分" if st.session_state.money_mode == "硬性筛选" else ""))
            
            m_col1, m_col2 = st.columns(2)
            with m_col1:
                st.number_input("北向资金", min_value=0, max_value=100, value=st.session_state.money_north, step=5, key="money_north")
                st.number_input("主力资金", min_value=0, max_value=100, value=st.session_state.money_main, step=5, key="money_main")
            with m_col2:
                st.number_input("融资余额", min_value=0, max_value=100, value=st.session_state.money_margin, step=5, key="money_margin")
                st.number_input("换手率", min_value=0, max_value=100, value=st.session_state.money_turnover, step=5, key="money_turnover")
            
            st.markdown("---")
            st.markdown('<div class="subsection-title">📏 资金面阈值</div>', unsafe_allow_html=True)
            mt_col1, mt_col2 = st.columns(2)
            with mt_col1:
                st.number_input("北向资金连续净买入天数", min_value=1, max_value=10, value=st.session_state.north_days, step=1, key="north_days")
                st.number_input("主力资金连续净流入天数", min_value=1, max_value=10, value=st.session_state.main_days, step=1, key="main_days")
            with mt_col2:
                st.number_input("融资余额连续增加天数", min_value=1, max_value=10, value=st.session_state.margin_days, step=1, key="margin_days")
                st.number_input("最小换手率(%)", min_value=0.0, max_value=30.0, value=st.session_state.turnover_min, step=1.0, key="turnover_min")
                st.number_input("最大换手率(%)", min_value=0.0, max_value=50.0, value=st.session_state.turnover_max, step=1.0, key="turnover_max")
            
            money_total = sum([st.session_state.money_north, st.session_state.money_main, st.session_state.money_margin, st.session_state.money_turnover])
            if money_total != 100 and money_total > 0: 
                st.warning(f"⚠️ 资金面因子权重总和: {money_total}/100")
            elif money_total == 100: 
                st.success(f"✅ 资金面因子权重总和: {money_total}")
    
    st.markdown("---")
    
    # 执行选股
    total_weight = st.session_state.tech_weight + st.session_state.fund_weight + st.session_state.money_weight
    
    run_col1, run_col2, run_col3 = st.columns([1, 1, 1])
    with run_col2:
        can_run = True
        if show_weights and total_weight != 100: 
            can_run = False
        
        if st.button("🚀 开始组合选股", type="primary", use_container_width=True, disabled=not can_run):
            if show_weights and total_weight != 100: 
                st.error("❌ 各层权重总和必须为100%")
            else:
                with st.spinner('正在执行多层漏斗选股...'):
                    try:
                        pool_info = st.session_state.manager.get_current_pool_info()
                        pool_type = pool_info.get('type', 'all')
                        pool_id = pool_info.get('id', 'all')
                        stock_pool_df = get_stock_pool(pool_type, custom_pool_id=pool_id if pool_type == 'custom' else None)
                        
                        if len(stock_pool_df) == 0: 
                            st.warning("股票池为空，请先更新数据")
                        else:
                            tech_config = {
                                'enabled': (st.session_state.tech_weight > 0 or st.session_state.tech_mode == "硬性筛选"),
                                'weight': st.session_state.tech_weight, 'mode': st.session_state.tech_mode, 'min_score': st.session_state.tech_min_score,
                                'factors': {'ma_bullish': st.session_state.tech_ma_bullish, 'rsi_oversold': st.session_state.tech_rsi_oversold, 'macd_golden': st.session_state.tech_macd_golden, 'macd_divergence': st.session_state.tech_macd_divergence, 'price_range': st.session_state.tech_price_range, 'rsi_range': st.session_state.tech_rsi_range, 'volume_break': st.session_state.tech_volume_break, 'low_volatility': st.session_state.tech_low_volatility, 'bb_lower': st.session_state.tech_bb_lower, 'bb_upper': st.session_state.tech_bb_upper},
                                'price_min': st.session_state.price_min, 'price_max': st.session_state.price_max, 'rsi_min': st.session_state.rsi_min, 'rsi_max': st.session_state.rsi_max
                            }
                            fund_config = {
                                'enabled': (st.session_state.fund_weight > 0 or st.session_state.fund_mode == "硬性筛选"),
                                'weight': st.session_state.fund_weight, 'mode': st.session_state.fund_mode, 'min_score': st.session_state.fund_min_score,
                                'factors': {'pe': st.session_state.fund_pe, 'pb': st.session_state.fund_pb, 'roe': st.session_state.fund_roe, 'revenue_growth': st.session_state.fund_revenue_growth, 'profit_growth': st.session_state.fund_profit_growth, 'gross_margin': st.session_state.fund_gross_margin, 'debt_ratio': st.session_state.fund_debt_ratio},
                                'thresholds': {'pe_max': st.session_state.pe_max, 'pb_max': st.session_state.pb_max, 'roe_min': st.session_state.roe_min, 'revenue_growth_min': st.session_state.revenue_growth_min, 'profit_growth_min': st.session_state.profit_growth_min, 'gross_margin_min': st.session_state.gross_margin_min, 'debt_ratio_max': 70.0}
                            }
                            money_config = {
                                'enabled': (st.session_state.money_weight > 0 or st.session_state.money_mode == "硬性筛选"),
                                'weight': st.session_state.money_weight, 'mode': st.session_state.money_mode, 'min_score': st.session_state.money_min_score,
                                'factors': {'north_money': st.session_state.money_north, 'main_money': st.session_state.money_main, 'margin_money': st.session_state.money_margin, 'turnover': st.session_state.money_turnover},
                                'thresholds': {'north_days': st.session_state.north_days, 'main_days': st.session_state.main_days, 'margin_days': st.session_state.margin_days, 'turnover_min': st.session_state.turnover_min, 'turnover_max': st.session_state.turnover_max}
                            }
                            sentiment_config = {'enabled': False, 'weight': 0, 'mode': '软性打分', 'min_score': 0, 'factors': {}}
                            
                            result = st.session_state.screener.multi_layer_screen(
                                stock_pool_df,
                                exclude_st=st.session_state.exclude_st, exclude_suspend=st.session_state.exclude_suspend,
                                exclude_limit=st.session_state.exclude_limit, exclude_new=st.session_state.exclude_new,
                                min_market_cap=st.session_state.min_market_cap, max_market_cap=st.session_state.max_market_cap,
                                tech_config=tech_config, fund_config=fund_config, money_config=money_config,
                                sentiment_config=sentiment_config, layer_order=st.session_state.layer_order,
                                total_weights={'tech': st.session_state.tech_weight, 'fund': st.session_state.fund_weight, 'money': st.session_state.money_weight, 'sent': 0}
                            )
                            
                            if len(result) > 0:
                                result = result.sort_values('final_score', ascending=False).head(50)
                                st.session_state.last_result = result
                                st.rerun()
                            else: 
                                st.warning("⚠️ 无符合条件的股票，请调整筛选条件")
                    except Exception as e: 
                        st.error(f"选股失败: {e}")
    
    # 选股结果展示
    if 'last_result' in st.session_state and st.session_state.last_result is not None and len(st.session_state.last_result) > 0:
        st.markdown("---")
        st.markdown('<div class="section-title">📊 选股结果</div>', unsafe_allow_html=True)
        result = st.session_state.last_result
        
        r_col1, r_col2, r_col3, r_col4 = st.columns(4)
        with r_col1:
            st.markdown(f'<div class="metric-card"><div class="metric-label">最终结果</div><div class="metric-value">{len(result)} 只</div></div>', unsafe_allow_html=True)
        with r_col2:
            pool_info = st.session_state.manager.get_current_pool_info()
            st.markdown(f'<div class="metric-card"><div class="metric-label">股票池</div><div class="metric-value" style="font-size: 16px;">{pool_info.get("name", "未知")}</div></div>', unsafe_allow_html=True)
        with r_col3:
            st.markdown(f'<div class="metric-card"><div class="metric-label">选股模式</div><div class="metric-value" style="font-size: 16px;">{select_mode}</div></div>', unsafe_allow_html=True)
        with r_col4:
            avg_score = result['final_score'].mean() if 'final_score' in result.columns else 0
            st.markdown(f'<div class="metric-card"><div class="metric-label">平均得分</div><div class="metric-value" style="font-size: 18px;">{avg_score:.1f}</div></div>', unsafe_allow_html=True)
        
        display_cols = ['code', 'name', 'final_score', 'tech_score', 'fund_score', 'money_score', 'pct_20d', 'rsi']
        available_cols = [c for c in display_cols if c in result.columns]
        
        if len(available_cols) > 0:
            formatted_df = result[available_cols].copy()
            if 'final_score' in formatted_df.columns: formatted_df['final_score'] = formatted_df['final_score'].apply(lambda x: f"{x:.1f}")
            if 'tech_score' in formatted_df.columns: formatted_df['tech_score'] = formatted_df['tech_score'].apply(lambda x: f"{x:.0f}" if pd.notna(x) else "-")
            if 'fund_score' in formatted_df.columns: formatted_df['fund_score'] = formatted_df['fund_score'].apply(lambda x: f"{x:.0f}" if pd.notna(x) else "-")
            if 'money_score' in formatted_df.columns: formatted_df['money_score'] = formatted_df['money_score'].apply(lambda x: f"{x:.0f}" if pd.notna(x) else "-")
            if 'pct_20d' in formatted_df.columns: formatted_df['pct_20d'] = formatted_df['pct_20d'].apply(lambda x: f"{x:+.1f}%" if pd.notna(x) else "-")
            if 'rsi' in formatted_df.columns: formatted_df['rsi'] = formatted_df['rsi'].apply(lambda x: f"{x:.0f}" if pd.notna(x) else "-")
            
            column_names = {'code': '代码', 'name': '名称', 'final_score': '最终得分', 'tech_score': '技术分', 'fund_score': '基本面分', 'money_score': '资金面分', 'pct_20d': '20日涨跌', 'rsi': 'RSI'}
            st.dataframe(formatted_df, use_container_width=True, height=400, column_config={col: column_names.get(col, col) for col in available_cols})
            
            csv = result.to_csv(index=False)
            st.download_button(label="📥 导出结果 (CSV)", data=csv, file_name=f"选股结果_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.csv", mime="text/csv")

# ==================== 个股诊断 ====================
elif st.session_state.current_tab == "诊断":
    st.markdown('<div class="main-title">🔍 个股诊断</div>', unsafe_allow_html=True)
    st.caption("输入股票代码，获取详细分析和投资建议")
    
    col_input1, col_input2, col_input3 = st.columns([1, 2, 1])
    with col_input2:
        stock_code = st.text_input("股票代码", placeholder="例如: 000001, 600000, 300001", help="输入6位股票代码", label_visibility="collapsed").strip().upper()
        
        if st.button("🔍 开始诊断", type="primary", use_container_width=True):
            if stock_code:
                with st.spinner(f'正在分析 {stock_code}...'):
                    try:
                        stock_list = st.session_state.fetcher.get_stock_list(list_type='all')
                        stock_info = stock_list[stock_list['code'] == stock_code]
                        stock_name = stock_info.iloc[0]['name'] if len(stock_info) > 0 else stock_code
                        result = st.session_state.analyzer.analyze(stock_code, stock_name)
                        
                        if 'error' in result: 
                            st.error(result['error'])
                        else:
                            score, rating, advice = result['score'], result['rating'], result['summary']['advice']
                            st.markdown("---")
                            score_col1, score_col2, score_col3 = st.columns(3)
                            with score_col1: 
                                st.markdown(f'<div class="metric-card"><div class="metric-label">股票代码</div><div class="metric-value" style="font-size: 20px;">{result["code"]}</div></div>', unsafe_allow_html=True)
                            with score_col2: 
                                st.markdown(f'<div class="metric-card"><div class="metric-label">股票名称</div><div class="metric-value" style="font-size: 20px;">{result["name"]}</div></div>', unsafe_allow_html=True)
                            with score_col3:
                                score_color = '#28a745' if score >= 70 else '#ffc107' if score >= 50 else '#dc3545'
                                st.markdown(f'<div class="metric-card"><div class="metric-label">综合评分</div><div class="metric-value" style="font-size: 24px; color: {score_color};">{score}分</div><div style="font-size: 12px; color: #6c757d;">{rating}</div></div>', unsafe_allow_html=True)
                            
                            st.markdown(f'<div class="info-card" style="margin-top: 12px;"><div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap;"><span style="font-size: 14px; font-weight: 600; color: #ff6b35;">📋 投资建议</span><span style="font-size: 14px; font-weight: 600;">{advice}</span></div><div style="margin-top: 8px; font-size: 13px; color: #6c757d;">{result["summary"]["outlook"]}</div></div>', unsafe_allow_html=True)
                            
                            pos_col, risk_col = st.columns(2)
                            with pos_col:
                                with st.expander("✅ 积极因素", expanded=True):
                                    for item in result['summary']['highlights']: 
                                        st.markdown(f"<div style='font-size: 13px; margin: 2px 0;'>• {item}</div>", unsafe_allow_html=True)
                            with risk_col:
                                with st.expander("⚠️ 风险提示", expanded=True):
                                    for item in result['summary']['risks']: 
                                        st.markdown(f"<div style='font-size: 13px; margin: 2px 0;'>• {item}</div>", unsafe_allow_html=True)
                            
                            tech_col, fund_col = st.columns(2)
                            with tech_col:
                                with st.expander("📊 技术面分析", expanded=True):
                                    tech = result['technical']
                                    st.markdown(f"<div style='font-size: 13px;'><b>最新价格</b>: {tech.get('close', 'N/A')}</div>", unsafe_allow_html=True)
                                    st.markdown(f"<div style='font-size: 13px;'><b>趋势</b>: {tech.get('trend', {}).get('direction', 'N/A')}</div>", unsafe_allow_html=True)
                                    st.markdown(f"<div style='font-size: 13px;'><b>RSI(14)</b>: {tech.get('momentum', {}).get('rsi', 'N/A')}</div>", unsafe_allow_html=True)
                                    st.markdown(f"<div style='font-size: 13px;'><b>MACD</b>: {tech.get('momentum', {}).get('macd', 'N/A')}</div>", unsafe_allow_html=True)
                                    st.markdown(f"<div style='font-size: 13px;'><b>20日涨跌幅</b>: {tech.get('pct_20d', 'N/A')}%</div>", unsafe_allow_html=True)
                            with fund_col:
                                with st.expander("💰 基本面分析", expanded=True):
                                    fund = result['fundamental']
                                    st.markdown(f"<div style='font-size: 13px;'><b>市盈率(PE)</b>: {fund.get('pe', 'N/A')}</div>", unsafe_allow_html=True)
                                    st.markdown(f"<div style='font-size: 13px;'><b>市净率(PB)</b>: {fund.get('pb', 'N/A')}</div>", unsafe_allow_html=True)
                                    st.markdown(f"<div style='font-size: 13px;'><b>ROE</b>: {fund.get('roe', 'N/A')}%</div>", unsafe_allow_html=True)
                                    st.markdown(f"<div style='font-size: 13px;'><b>营收增长率</b>: {fund.get('revenue_yoy', 'N/A')}%</div>", unsafe_allow_html=True)
                                    st.markdown(f"<div style='font-size: 13px;'><b>利润增长率</b>: {fund.get('profit_yoy', 'N/A')}%</div>", unsafe_allow_html=True)
                    except Exception as e: 
                        st.error(f"分析失败: {e}")
            else: 
                st.warning("请输入股票代码")
    
    with st.expander("💡 使用提示"):
        st.markdown("<div style='font-size: 13px;'><div>• 输入6位股票代码即可获取详细分析</div><div>• 支持沪深两市及创业板股票</div><div>• 分析内容包括技术面、基本面、投资建议</div><div>• 确保股票数据已下载（可在数据管理页面更新）</div></div>", unsafe_allow_html=True)

# ==================== 市场状态 ====================
elif st.session_state.current_tab == "市场":
    st.markdown('<div class="main-title">📈 市场状态分析</div>', unsafe_allow_html=True)
    st.caption("三大指数独立市场状态识别")
    
    index_data, _ = load_index_data()
    
    if index_data:
        states = get_index_state(index_data)
        idx_cols = st.columns(3)
        for i, (code, state) in enumerate(states.items()):
            with idx_cols[i]:
                status_color, status_icon = ("#28a745", "🟢") if "牛" in state['state'] else ("#dc3545", "🔴") if "熊" in state['state'] else ("#ffc107", "🟡")
                st.markdown(f'<div class="info-card" style="text-align: center; padding: 16px 12px;"><div style="font-size: 16px; font-weight: 600; margin-bottom: 8px;">{state["name"]}</div><div style="font-size: 14px; color: {status_color}; margin-bottom: 12px;">{status_icon} {state["state"]}</div><div style="display: flex; justify-content: space-around;"><div><div class="metric-label">20日涨跌</div><div style="font-size: 16px; font-weight: 600; color: {"#28a745" if state["trend_20d"] > 0 else "#dc3545"};">{state["trend_20d"]:+.1f}%</div></div><div><div class="metric-label">RSI</div><div style="font-size: 16px; font-weight: 600;">{state["rsi"]:.0f}</div></div><div><div class="metric-label">量能</div><div style="font-size: 14px; color: #6c757d;">{state["vol_state"]}</div></div></div></div>', unsafe_allow_html=True)
    else: 
        st.warning("暂无指数数据，请先更新指数数据")

# ==================== 数据管理 ====================
elif st.session_state.current_tab == "数据":
    st.markdown('<div class="main-title">⚙️ 数据管理</div>', unsafe_allow_html=True)
    st.caption("管理股票数据和指数数据缓存")
    
    st.markdown('<div class="section-title">📈 指数数据状态</div>', unsafe_allow_html=True)
    index_list = [{'code': '000300', 'name': '沪深300'}, {'code': '000905', 'name': '中证500'}, {'code': '399006', 'name': '创业板指'}]
    index_status = []
    for idx_info in index_list:
        code, name = idx_info['code'], idx_info['name']
        df = st.session_state.manager.load_index_data(code)
        if df is not None and len(df) > 0: 
            index_status.append({'name': name, 'code': code, 'has_data': True, 'data_count': len(df), 'last_date': df['date'].max()})
        else: 
            index_status.append({'name': name, 'code': code, 'has_data': False})
    
    idx_cols = st.columns(3)
    for i, status in enumerate(index_status):
        with idx_cols[i]:
            if status['has_data']: 
                st.markdown(f'<div class="metric-card" style="text-align: left; padding: 12px;"><div style="font-size: 14px; font-weight: 600; margin-bottom: 8px;">{status["name"]}</div><div style="font-size: 12px; color: #6c757d;"><div>数据条数: <b>{status["data_count"]}</b></div><div>最后更新: <b>{status["last_date"].strftime("%Y-%m-%d")}</b></div></div></div>', unsafe_allow_html=True)
            else: 
                st.markdown(f'<div class="metric-card" style="text-align: left; padding: 12px; border-color: #dc3545;"><div style="font-size: 14px; font-weight: 600; margin-bottom: 8px;">{status["name"]}</div><div style="font-size: 12px; color: #dc3545;"><div>状态: ❌ 无数据</div><div>建议: 点击下方更新</div></div></div>', unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown('<div class="section-title">📊 股票数据状态</div>', unsafe_allow_html=True)
    pool_info = st.session_state.manager.get_current_pool_info()
    pool_name, pool_type, pool_id = pool_info.get('name', '未知'), pool_info.get('type', 'all'), pool_info.get('id', 'all')
    stock_pool_df = get_stock_pool(pool_type, custom_pool_id=pool_id if pool_type == 'custom' else None)
    pool_total = len(stock_pool_df)
    
    cached_count, outdated_count, missing_count, latest_update = 0, 0, 0, None
    check_limit = min(pool_total, 200)
    for _, row in stock_pool_df.head(check_limit).iterrows():
        code, file_path = row['code'], st.session_state.manager.stock_dir / f"{row['code']}.parquet"
        if not file_path.exists(): 
            missing_count += 1
        else:
            try:
                df = pd.read_parquet(file_path)
                if not df.empty:
                    cached_count += 1
                    last_date = df['date'].max()
                    if latest_update is None or last_date > latest_update: 
                        latest_update = last_date
                    if (datetime.now() - last_date).days > 5: 
                        outdated_count += 1
            except: 
                missing_count += 1
    
    if pool_total > check_limit:
        ratio = check_limit / pool_total
        missing_count, outdated_count = int(missing_count / ratio), int(outdated_count / ratio)
        cached_count = pool_total - missing_count
    
    cache_rate = (cached_count / pool_total * 100) if pool_total > 0 else 0
    
    stat_cols = st.columns(4)
    with stat_cols[0]: 
        st.markdown(f'<div class="metric-card"><div class="metric-label">当前股票池</div><div class="metric-value" style="font-size: 16px;">{pool_name}</div></div>', unsafe_allow_html=True)
    with stat_cols[1]: 
        st.markdown(f'<div class="metric-card"><div class="metric-label">股票池总数</div><div class="metric-value" style="font-size: 20px;">{pool_total}</div></div>', unsafe_allow_html=True)
    with stat_cols[2]: 
        st.markdown(f'<div class="metric-card"><div class="metric-label">已缓存</div><div class="metric-value" style="font-size: 20px;">{cached_count}</div></div>', unsafe_allow_html=True)
    with stat_cols[3]: 
        st.markdown(f'<div class="metric-card"><div class="metric-label">缓存率</div><div class="metric-value" style="font-size: 20px;">{cache_rate:.1f}%</div></div>', unsafe_allow_html=True)
    
    if latest_update: 
        st.caption(f"📅 股票数据最后更新: {latest_update.strftime('%Y-%m-%d')} | 过期: {outdated_count}只 | 缺失: {missing_count}只（估算）")
    
    st.markdown("---")
    st.markdown('<div class="section-title">🔄 数据更新操作</div>', unsafe_allow_html=True)
    op_col1, op_col2 = st.columns(2)
    
    with op_col1:
        st.markdown("### 📈 更新指数数据")
        st.caption("更新沪深300、中证500、创业板指日线数据")
        need_update = [s['name'] for s in index_status if not s['has_data'] or (datetime.now() - s['last_date']).days > 5]
        if need_update: 
            st.warning(f"需更新: {', '.join(need_update)}")
        if st.button("🔄 更新指数数据", type="primary", use_container_width=True):
            with st.spinner('正在更新指数数据...'):
                try:
                    progress_bar = st.progress(0)
                    for i, (code, name) in enumerate([('000300', '沪深300'), ('000905', '中证500'), ('399006', '创业板指')]):
                        df = st.session_state.fetcher.get_index_data(code, refresh=True)
                        if df is not None and len(df) > 0:
                            st.session_state.manager.save_index_data(code, df)
                            st.success(f"✅ {name}: {len(df)}条")
                        else: 
                            st.error(f"❌ {name} 失败")
                        progress_bar.progress((i + 1) / 3)
                    st.success("✅ 指数数据更新完成")
                    st.rerun()
                except Exception as e: 
                    st.error(f"更新失败: {e}")
    
    with op_col2:
        st.markdown("### 📊 更新股票数据")
        st.caption("更新股票日线数据，支持批量下载")
        update_pools = {info.get('name', pid): pid for pid, info in st.session_state.manager.get_all_pools().items()}
        selected_update_pool = st.selectbox("选择股票池", options=list(update_pools.keys()), index=0, key="update_pool_selector", label_visibility="collapsed")
        selected_update_pool_id = update_pools[selected_update_pool]
        selected_pool_info = all_pools[selected_update_pool_id]
        pool_df = get_stock_pool(selected_pool_info.get('type', 'all'), custom_pool_id=selected_update_pool_id if selected_pool_info.get('type') == 'custom' else None)
        pool_size = len(pool_df)
        st.info(f"📌 **{selected_update_pool}**: {pool_size}只")
        use_limit = st.checkbox("限制数量（测试用）", value=False)
        if use_limit: 
            download_limit = st.number_input("下载数量", min_value=1, max_value=min(pool_size, 500), value=min(50, pool_size), step=10)
        else: 
            download_limit = None
        if st.button("🔄 开始下载", type="primary", use_container_width=True):
            if pool_size == 0: 
                st.warning("股票池为空")
            else:
                with st.spinner(f'正在下载...'):
                    try:
                        stock_list = pool_df if download_limit is None else pool_df.head(download_limit)
                        st.info(f"准备下载 {len(stock_list)} 只...")
                        success, fail = st.session_state.fetcher.update_all_stock_data(stock_list, limit=None)
                        st.success(f"✅ 完成: 成功{success}, 失败{fail}")
                        st.rerun()
                    except Exception as e: 
                        st.error(f"下载失败: {e}")
    
    st.markdown("---")
    st.markdown('<div class="section-title">📁 股票池列表管理</div>', unsafe_allow_html=True)
    mgmt_col1, mgmt_col2 = st.columns(2)
    with mgmt_col1:
        if st.button("🔄 更新股票池列表", use_container_width=True):
            with st.spinner('正在更新...'):
                try:
                    all_stocks = st.session_state.fetcher.get_stock_list(list_type='all', refresh=True)
                    st.session_state.manager.save_stock_list('all', all_stocks)
                    st.success(f"✅ 全市场: {len(all_stocks)}只")
                    for pool_type, pool_name, index_code in [('hs300', '沪深300', '000300'), ('zz500', '中证500', '000905'), ('cyb', '创业板指', '399006')]:
                        try:
                            constituents = st.session_state.fetcher.get_index_constituents(index_code, refresh=True)
                            if not constituents.empty:
                                st.session_state.manager.save_stock_list(pool_type, constituents[['code', 'name']])
                                st.success(f"✅ {pool_name}: {len(constituents)}只")
                        except Exception as e: 
                            st.warning(f"{pool_name}失败: {e}")
                    st.success("✅ 股票池列表更新完成")
                    st.rerun()
                except Exception as e: 
                    st.error(f"更新失败: {e}")
    with mgmt_col2:
        st.markdown('<div class="info-card" style="font-size: 12px;"><b>💡 使用提示</b><br>• 指数数据更新较快（约10秒）<br>• 股票数据下载较慢（每只约0.3秒）<br>• 建议先更新指数，再更新股票<br>• 自定义股票池支持CSV/TXT格式</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.caption("💡 提示：指数数据更新快，股票数据慢，建议先更新指数再按需更新股票")