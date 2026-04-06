"""
数据采集模块 - 优化版
支持 AKShare 和 Tushare 双数据源
优化点：前复权数据、批量接口、字段统一
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import logging
from pathlib import Path
import warnings
import hashlib
warnings.filterwarnings('ignore')

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 尝试导入数据源
try:
    import akshare as ak
    AKSHARE_AVAILABLE = True
except ImportError:
    AKSHARE_AVAILABLE = False
    logger.warning("AKShare 未安装")

try:
    import tushare as ts
    TUSHARE_AVAILABLE = True
except ImportError:
    TUSHARE_AVAILABLE = False
    logger.warning("Tushare 未安装")

# 导入配置
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import TUSHARE_TOKEN, DATA_DIR


class DataFetcher:
    """数据采集器 - 优化版"""
    
    def __init__(self, use_tushare=True):
        """
        初始化数据采集器
        
        Args:
            use_tushare: 是否优先使用 Tushare（需要 Token）
        """
        self.use_tushare = use_tushare and TUSHARE_AVAILABLE
        self.data_dir = Path(DATA_DIR)
        self.data_dir.mkdir(exist_ok=True)
        
        # 初始化 Tushare
        self.ts_pro = None
        if self.use_tushare and TUSHARE_AVAILABLE:
            try:
                ts.set_token(TUSHARE_TOKEN)
                self.ts_pro = ts.pro_api()
                # 测试连接
                test_df = self.ts_pro.stock_basic(limit=1)
                if test_df is not None:
                    logger.info(f"Tushare 初始化成功 (SDK版本: {ts.__version__})")
                else:
                    logger.warning("Tushare 连接测试失败，切换到 AKShare")
                    self.use_tushare = False
            except Exception as e:
                logger.error(f"Tushare 初始化失败: {e}")
                self.use_tushare = False
        
        # 股票列表缓存
        self._stock_list = None
        self._stock_name_map = None
        self._stock_basic = None  # 包含行业等详细信息
        
        # 请求限流控制
        self._last_request_time = 0
        self._min_interval = 0.05  # 最小请求间隔50ms，避免触发限流
        
    def _rate_limit(self):
        """简单的请求限流"""
        now = time.time()
        elapsed = now - self._last_request_time
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request_time = time.time()
    
    def _get_ts_code(self, stock_code):
        """转换为 Tushare 格式的 ts_code"""
        if stock_code.startswith('6'):
            return f"{stock_code}.SH"
        else:
            return f"{stock_code}.SZ"
    
    def _get_stock_name_map(self, refresh=False):
        """获取股票代码到名称的映射"""
        if self._stock_name_map is not None and not refresh:
            return self._stock_name_map
        
        stock_list = self.get_stock_list(list_type='all', refresh=refresh)
        self._stock_name_map = dict(zip(stock_list['code'], stock_list['name']))
        return self._stock_name_map
    
    def get_stock_basic(self, refresh=False):
        """
        获取股票基础信息（包含行业、市值等）
        
        Returns:
            DataFrame: 包含 code, name, industry, area, list_date 等字段
        """
        if self._stock_basic is not None and not refresh:
            return self._stock_basic
        
        cache_file = self.data_dir / "stock_basic.parquet"
        
        if not refresh and cache_file.exists():
            logger.info("从缓存加载股票基础信息")
            self._stock_basic = pd.read_parquet(cache_file)
            return self._stock_basic
        
        logger.info("获取股票基础信息...")
        
        if self.use_tushare:
            try:
                self._rate_limit()
                df = self.ts_pro.stock_basic(
                    exchange='',
                    list_status='L',
                    fields='ts_code,symbol,name,area,industry,list_date,fullname,enname,market,exchange,curr_type,list_status,delist_date,is_hs'
                )
                if df is not None and len(df) > 0:
                    df.rename(columns={'ts_code': 'code', 'symbol': 'code_short'}, inplace=True)
                    df['code'] = df['code'].str.replace('.SZ', '').str.replace('.SH', '')
                    df['list_date'] = pd.to_datetime(df['list_date'])
                    self._stock_basic = df
                    df.to_parquet(cache_file)
                    logger.info(f"Tushare 获取股票基础信息成功，共 {len(df)} 只")
                    return df
            except Exception as e:
                logger.error(f"Tushare 获取股票基础信息失败: {e}")
        
        # 备用：使用 AKShare
        if AKSHARE_AVAILABLE:
            try:
                df = ak.stock_info_a_code_name()
                df['code'] = df['code'].astype(str).str.zfill(6)
                df['name'] = df['name']
                # AKShare 没有行业信息，需要另外获取
                try:
                    industry_df = ak.stock_industry_category_name()
                    # 合并行业信息...
                except:
                    pass
                self._stock_basic = df
                df.to_parquet(cache_file)
                logger.info(f"AKShare 获取股票基础信息成功，共 {len(df)} 只")
                return df
            except Exception as e:
                logger.error(f"AKShare 获取股票基础信息失败: {e}")
        
        raise Exception("所有数据源均无法获取股票基础信息")
    
    def get_stock_list(self, list_type: str = 'all', refresh: bool = False, **kwargs) -> pd.DataFrame:
        """
        获取股票列表（统一接口）
        
        Args:
            list_type: 列表类型
                - 'all': 全市场A股
                - 'hs300': 沪深300成分股
                - 'zz500': 中证500成分股
                - 'cyb': 创业板指成分股
                - 'index': 指定指数成分股，需要传入 index_code
                - 'custom': 自定义股票池，需要传入 file_path
                
        Returns:
            DataFrame: 股票列表，包含 code, name 字段
        """
        if list_type == 'all':
            return self._get_all_stocks(refresh)
        
        elif list_type == 'hs300':
            return self.get_index_constituents('000300', refresh=refresh)[['code', 'name']]
        
        elif list_type == 'zz500':
            return self.get_index_constituents('000905', refresh=refresh)[['code', 'name']]
        
        elif list_type == 'cyb':
            return self.get_index_constituents('399006', refresh=refresh)[['code', 'name']]
        
        elif list_type == 'index':
            index_code = kwargs.get('index_code')
            if not index_code:
                raise ValueError("指数模式需要指定 index_code")
            return self.get_index_constituents(index_code, refresh=refresh)[['code', 'name']]
        
        elif list_type == 'custom':
            file_path = kwargs.get('file_path')
            if not file_path:
                raise ValueError("自定义模式需要指定 file_path")
            return self.get_custom_stock_list(file_path, refresh=refresh)
        
        else:
            raise ValueError(f"不支持的列表类型: {list_type}")
    
    def _get_all_stocks(self, refresh: bool = False) -> pd.DataFrame:
        """获取全市场股票列表（内部方法）"""
        cache_file = self.data_dir / "stock_list.parquet"
        
        if not refresh and cache_file.exists():
            logger.info("从缓存加载全市场股票列表")
            return pd.read_parquet(cache_file)
        
        logger.info("获取全市场股票列表...")
        
        if self.use_tushare:
            try:
                self._rate_limit()
                df = self.ts_pro.stock_basic(
                    exchange='',
                    list_status='L',
                    fields='ts_code,symbol,name,area,industry,list_date'
                )
                if df is not None and len(df) > 0:
                    df.rename(columns={'ts_code': 'code', 'symbol': 'code_short'}, inplace=True)
                    df['code'] = df['code'].str.replace('.SZ', '').str.replace('.SH', '')
                    df = df[['code', 'name']]
                    df.to_parquet(cache_file)
                    logger.info(f"Tushare 获取全市场股票列表成功，共 {len(df)} 只")
                    return df
            except Exception as e:
                logger.error(f"Tushare 获取股票列表失败: {e}")
        
        # 备用：使用 AKShare
        if AKSHARE_AVAILABLE:
            try:
                df = ak.stock_info_a_code_name()
                df.rename(columns={'code': 'code', 'name': 'name'}, inplace=True)
                df['code'] = df['code'].astype(str).str.zfill(6)
                df.to_parquet(cache_file)
                logger.info(f"AKShare 获取全市场股票列表成功，共 {len(df)} 只")
                return df
            except Exception as e:
                logger.error(f"AKShare 获取股票列表失败: {e}")
        
        raise Exception("所有数据源均无法获取股票列表")
    
    def get_index_constituents(self, index_code: str, trade_date: str = None, refresh: bool = False) -> pd.DataFrame:
        """
        获取指数成分股（优化版，支持指定日期）
        
        Args:
            index_code: 指数代码 
                - '000300': 沪深300
                - '000905': 中证500
                - '399006': 创业板指
            trade_date: 指定日期（YYYYMMDD），None则获取最新
            refresh: 是否强制刷新
            
        Returns:
            DataFrame: 成分股列表，包含 code, name, weight 等字段
        """
        # 指数名称映射
        index_map = {
            'hs300': '000300',
            'zz500': '000905',
            'cyb': '399006',
            '沪深300': '000300',
            '中证500': '000905',
            '创业板指': '399006'
        }
        
        # 标准化指数代码
        orig_code = index_code
        if index_code in index_map:
            index_code = index_map[index_code]
        
        cache_file = self.data_dir / f"index_{index_code}_constituents.parquet"
        
        if not refresh and cache_file.exists():
            logger.info(f"从缓存加载指数 {index_code} 成分股")
            df = pd.read_parquet(cache_file)
            return df
        
        logger.info(f"获取指数 {index_code} 成分股...")
        
        df = None
        
        if self.use_tushare:
            try:
                # 添加交易所后缀
                if index_code.startswith('000'):
                    ts_code = f"{index_code}.SH"
                else:
                    ts_code = f"{index_code}.SZ"
                
                self._rate_limit()
                
                # 如果指定了日期，使用该日期；否则获取最新
                if trade_date:
                    df_weight = self.ts_pro.index_weight(index_code=ts_code, trade_date=trade_date)
                else:
                    # 获取最新日期的数据
                    df_weight = self.ts_pro.index_weight(index_code=ts_code)
                
                if df_weight is not None and len(df_weight) > 0:
                    # 去重获取唯一成分股（取最新日期的）
                    if 'trade_date' in df_weight.columns:
                        latest_date = df_weight['trade_date'].max()
                        df_weight = df_weight[df_weight['trade_date'] == latest_date]
                    
                    df_weight = df_weight.drop_duplicates(subset=['con_code'])
                    # 提取股票代码（去掉后缀）
                    df_weight['code'] = df_weight['con_code'].str.replace('.SH', '').str.replace('.SZ', '')
                    
                    # 获取股票名称映射
                    name_map = self._get_stock_name_map()
                    df_weight['name'] = df_weight['code'].map(name_map).fillna(df_weight['con_code'])
                    
                    df = df_weight[['code', 'name', 'weight']].copy()
                    df['weight'] = df['weight'].astype(float)
                    logger.info(f"Tushare 获取指数 {index_code} 成分股成功，共 {len(df)} 只")
                    
            except Exception as e:
                logger.error(f"Tushare 获取指数成分股失败: {e}")
        
        # 备用方案：使用 AKShare
        if df is None and AKSHARE_AVAILABLE:
            try:
                index_names = {
                    '000300': '沪深300',
                    '000905': '中证500',
                    '399006': '创业板指'
                }
                index_name = index_names.get(index_code, index_code)
                
                df_ak = ak.index_stock_cons_csindex(index_name)
                df_ak.rename(columns={'成分券代码': 'code', '成分券名称': 'name'}, inplace=True)
                df_ak['code'] = df_ak['code'].astype(str).str.zfill(6)
                df = df_ak[['code', 'name']].copy()
                df['weight'] = None
                
                logger.info(f"AKShare 获取指数 {index_code} 成分股成功，共 {len(df)} 只")
                
            except Exception as e:
                logger.error(f"AKShare 获取指数成分股失败: {e}")
        
        if df is None:
            raise Exception(f"无法获取指数 {orig_code} 成分股")
        
        # 添加指数代码标识
        df['index_code'] = index_code
        
        # 保存缓存
        df.to_parquet(cache_file)
        return df
    
    def get_index_constituents_all(self, refresh: bool = False) -> dict:
        """
        获取所有主要指数的成分股
        
        Returns:
            dict: {
                'hs300': DataFrame (沪深300),
                'zz500': DataFrame (中证500),
                'cyb': DataFrame (创业板指)
            }
        """
        indices = {
            'hs300': '000300',
            'zz500': '000905',
            'cyb': '399006'
        }
        
        result = {}
        for name, code in indices.items():
            try:
                result[name] = self.get_index_constituents(code, refresh=refresh)
                logger.info(f"获取 {name} 成分股成功: {len(result[name])} 只")
            except Exception as e:
                logger.error(f"获取 {name} 成分股失败: {e}")
                result[name] = pd.DataFrame()
        
        return result
    
    def get_custom_stock_list(self, file_path: str, refresh: bool = False) -> pd.DataFrame:
        """
        获取用户自定义股票列表
        
        Args:
            file_path: 文件路径（支持 CSV 或 TXT）
            refresh: 是否强制刷新（重新读取文件）
            
        Returns:
            DataFrame: 股票列表，包含 code, name 字段
        """
        file_path_obj = Path(file_path)
        
        if not file_path_obj.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        # 计算文件哈希作为缓存标识
        file_hash = hashlib.md5(file_path_obj.read_bytes()).hexdigest()[:8]
        cache_file = self.data_dir / f"custom_list_{file_hash}.parquet"
        
        if not refresh and cache_file.exists():
            logger.info(f"从缓存加载自定义股票列表")
            df = pd.read_parquet(cache_file)
            return df
        
        logger.info(f"读取自定义股票列表: {file_path}")
        
        file_ext = file_path_obj.suffix.lower()
        
        if file_ext == '.csv':
            df = pd.read_csv(file_path_obj)
        elif file_ext == '.txt':
            # TXT 文件：每行一个股票代码
            with open(file_path_obj, 'r', encoding='utf-8') as f:
                lines = [line.strip() for line in f.readlines() if line.strip() and not line.startswith('#')]
            
            codes = []
            names = []
            for line in lines:
                if line.startswith('#'):
                    continue
                    
                parts = line.split()
                code = parts[0]
                code = code.replace('.SZ', '').replace('.SH', '').replace('.sz', '').replace('.sh', '')
                code = code.zfill(6)
                codes.append(code)
                
                if len(parts) > 1:
                    names.append(parts[1])
                else:
                    names.append(code)
            
            df = pd.DataFrame({'code': codes, 'name': names})
        else:
            raise ValueError(f"不支持的文件格式: {file_ext}，请使用 CSV 或 TXT")
        
        # 标准化列名
        if 'code' not in df.columns:
            for col in df.columns:
                if 'code' in col.lower() or '股票代码' in col or '代码' in col:
                    df.rename(columns={col: 'code'}, inplace=True)
                    break
            else:
                raise ValueError("CSV 文件必须包含代码列")
        
        if 'name' not in df.columns:
            for col in df.columns:
                if 'name' in col.lower() or '股票名称' in col or '名称' in col:
                    df.rename(columns={col: 'name'}, inplace=True)
                    break
            else:
                df['name'] = df['code']
        
        # 确保代码是6位字符串
        df['code'] = df['code'].astype(str).str.zfill(6)
        
        # 去重
        df = df.drop_duplicates(subset=['code']).reset_index(drop=True)
        
        # 保存缓存
        df.to_parquet(cache_file)
        logger.info(f"自定义股票列表加载成功，共 {len(df)} 只")
        
        return df
    
    def get_index_data(self, index_code, start_date=None, end_date=None, refresh=False):
        """
        获取指数日线数据（支持增量更新）
        
        Args:
            index_code: 指数代码 ('000300' 沪深300, '000905' 中证500, '399006' 创业板指)
            start_date: 开始日期
            end_date: 结束日期
            refresh: 是否强制刷新（忽略缓存）
            
        Returns:
            DataFrame: 日线数据
        """
        indices_dir = self.data_dir / "indices"
        indices_dir.mkdir(exist_ok=True)
        cache_file = indices_dir / f"{index_code}.parquet"
        
        # 检查缓存
        if not refresh and cache_file.exists():
            df = pd.read_parquet(cache_file)
            if not df.empty:
                last_date = pd.to_datetime(df['date']).max()
                days_ago = (datetime.now() - last_date).days
                
                if days_ago == 0:
                    logger.info(f"指数 {index_code} 数据已是最新")
                    return df
                elif days_ago <= 30:
                    logger.info(f"指数 {index_code} 数据距今 {days_ago} 天，只获取增量数据")
                    new_start = (last_date + timedelta(days=1)).strftime('%Y%m%d')
                    new_end = datetime.now().strftime('%Y%m%d')
                    new_df = self._fetch_index_data(index_code, new_start, new_end)
                    
                    if new_df is not None and len(new_df) > 0:
                        combined = pd.concat([df, new_df], ignore_index=True)
                        combined = combined.drop_duplicates(subset=['date']).sort_values('date')
                        combined.to_parquet(cache_file)
                        logger.info(f"指数 {index_code} 增量更新完成，新增 {len(new_df)} 条")
                        return combined
                    else:
                        logger.info(f"指数 {index_code} 无新数据，返回缓存数据")
                        return df
                else:
                    logger.info(f"指数 {index_code} 数据距今 {days_ago} 天（>30天），将重新获取全部数据")
        
        # 获取全部数据
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365 * 3)).strftime('%Y%m%d')
        if end_date is None:
            end_date = datetime.now().strftime('%Y%m%d')
        
        df = self._fetch_index_data(index_code, start_date, end_date)
        
        if df is not None and len(df) > 0:
            df.to_parquet(cache_file)
            logger.info(f"指数 {index_code} 全量更新完成，共 {len(df)} 条")
            return df
        
        raise Exception(f"无法获取指数 {index_code} 数据")
    
    def _fetch_index_data(self, index_code, start_date, end_date):
        """内部方法：获取指数数据"""
        logger.info(f"获取指数 {index_code} 数据，日期范围: {start_date} - {end_date}")
        
        if self.use_tushare:
            try:
                if index_code.startswith('000'):
                    ts_code = f"{index_code}.SH"
                else:
                    ts_code = f"{index_code}.SZ"
                
                self._rate_limit()
                df = self.ts_pro.index_daily(
                    ts_code=ts_code,
                    start_date=start_date,
                    end_date=end_date,
                    fields='trade_date,open,high,low,close,vol,amount'
                )
                if df is not None and len(df) > 0:
                    df.rename(columns={
                        'trade_date': 'date',
                        'vol': 'volume'
                    }, inplace=True)
                    df['date'] = pd.to_datetime(df['date'])
                    df.sort_values('date', inplace=True)
                    # 确保数值类型正确
                    numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'amount']
                    for col in numeric_cols:
                        if col in df.columns:
                            df[col] = pd.to_numeric(df[col], errors='coerce')
                    return df
            except Exception as e:
                logger.error(f"Tushare 获取指数数据失败: {e}")
        
        # 备用：使用 AKShare
        if AKSHARE_AVAILABLE:
            try:
                symbol = f"sh{index_code}" if index_code.startswith('000') else f"sz{index_code}"
                df = ak.stock_zh_index_daily(symbol=symbol)
                df['date'] = pd.to_datetime(df['date'])
                df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]
                df.sort_values('date', inplace=True)
                return df
            except Exception as e:
                logger.error(f"AKShare 获取指数数据失败: {e}")
        
        return None
    
    def get_stock_daily(self, stock_code, start_date=None, end_date=None, refresh=False, adj='qfq'):
        """
        获取股票日线数据（优化版，支持前复权）
        
        Args:
            stock_code: 股票代码（6位数字）
            start_date: 开始日期
            end_date: 结束日期
            refresh: 是否强制刷新（忽略缓存）
            adj: 复权类型，'qfq'前复权, 'hfq'后复权, None不复权
            
        Returns:
            DataFrame: 日线数据（前复权）
        """
        stocks_dir = self.data_dir / "stocks"
        stocks_dir.mkdir(exist_ok=True)
        
        # 复权标识加入文件名
        adj_suffix = f"_{adj}" if adj else "_none"
        cache_file = stocks_dir / f"{stock_code}{adj_suffix}.parquet"
        
        # 检查缓存
        if not refresh and cache_file.exists():
            df = pd.read_parquet(cache_file)
            if not df.empty:
                last_date = pd.to_datetime(df['date']).max()
                days_ago = (datetime.now() - last_date).days
                
                if days_ago == 0:
                    logger.info(f"股票 {stock_code} 数据已是最新")
                    return df
                elif days_ago <= 30:
                    logger.info(f"股票 {stock_code} 数据距今 {days_ago} 天，只获取增量数据")
                    new_start = (last_date + timedelta(days=1)).strftime('%Y%m%d')
                    new_end = datetime.now().strftime('%Y%m%d')
                    new_df = self._fetch_stock_data(stock_code, new_start, new_end, adj)
                    
                    if new_df is not None and len(new_df) > 0:
                        combined = pd.concat([df, new_df], ignore_index=True)
                        combined = combined.drop_duplicates(subset=['date']).sort_values('date')
                        combined.to_parquet(cache_file)
                        logger.info(f"股票 {stock_code} 增量更新完成，新增 {len(new_df)} 条")
                        return combined
                    else:
                        return df
        
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365 * 2)).strftime('%Y%m%d')
        if end_date is None:
            end_date = datetime.now().strftime('%Y%m%d')
        
        df = self._fetch_stock_data(stock_code, start_date, end_date, adj)
        
        if df is not None and len(df) > 0:
            df.to_parquet(cache_file)
            logger.info(f"股票 {stock_code} 全量更新完成，共 {len(df)} 条")
            return df
        
        raise Exception(f"无法获取股票 {stock_code} 数据")
    
    def _fetch_stock_data(self, stock_code, start_date, end_date, adj='qfq'):
        """
        内部方法：获取股票数据（支持复权）
        
        优化：使用 pro_bar 获取前复权数据（Tushare SDK >= 1.2.26）
        """
        logger.info(f"获取股票 {stock_code} 数据（复权: {adj}），日期范围: {start_date} - {end_date}")
        
        if self.use_tushare:
            try:
                ts_code = self._get_ts_code(stock_code)
                
                # 使用 pro_bar 获取复权数据（推荐方式）
                if adj and hasattr(ts, 'pro_bar'):
                    self._rate_limit()
                    df = ts.pro_bar(
                        ts_code=ts_code,
                        adj=adj,  # 'qfq' 前复权
                        start_date=start_date,
                        end_date=end_date,
                        freq='D'
                    )
                    if df is not None and len(df) > 0:
                        df.rename(columns={
                            'trade_date': 'date',
                            'vol': 'volume'
                        }, inplace=True)
                        df['date'] = pd.to_datetime(df['date'])
                        df.sort_values('date', inplace=True)
                        # 确保数值类型
                        numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'amount']
                        for col in numeric_cols:
                            if col in df.columns:
                                df[col] = pd.to_numeric(df[col], errors='coerce')
                        return df
                else:
                    # 不复权或 pro_bar 不可用，使用 daily 接口
                    self._rate_limit()
                    df = self.ts_pro.daily(
                        ts_code=ts_code,
                        start_date=start_date,
                        end_date=end_date,
                        fields='trade_date,open,high,low,close,vol,amount'
                    )
                    if df is not None and len(df) > 0:
                        df.rename(columns={
                            'trade_date': 'date',
                            'vol': 'volume'
                        }, inplace=True)
                        df['date'] = pd.to_datetime(df['date'])
                        df.sort_values('date', inplace=True)
                        return df
                        
            except Exception as e:
                logger.error(f"Tushare 获取股票数据失败: {e}")
        
        # 备用：使用 AKShare（AKShare 默认返回前复权数据）
        if AKSHARE_AVAILABLE:
            try:
                symbol = f"sh{stock_code}" if stock_code.startswith('6') else f"sz{stock_code}"
                df = ak.stock_zh_a_daily(symbol=symbol, adjust="qfq" if adj == 'qfq' else None)
                df['date'] = pd.to_datetime(df['date'])
                df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]
                df.sort_values('date', inplace=True)
                return df
            except Exception as e:
                logger.error(f"AKShare 获取股票数据失败: {e}")
        
        return None
    
    def get_daily_basic_batch(self, trade_date=None, ts_code=None):
        """
        批量获取每日指标（市值、换手率等）
        
        Args:
            trade_date: 交易日期（YYYYMMDD），None则获取最新
            ts_code: 指定股票代码，None则获取全市场
            
        Returns:
            DataFrame: 包含 pe, pb, total_mv, circ_mv, turnover_rate 等字段
        """
        if not self.use_tushare:
            logger.warning("Tushare 不可用，无法获取每日指标")
            return None
        
        try:
            if trade_date is None:
                trade_date = datetime.now().strftime('%Y%m%d')
            
            self._rate_limit()
            
            if ts_code:
                # 单只股票
                df = self.ts_pro.daily_basic(
                    ts_code=self._get_ts_code(ts_code),
                    trade_date=trade_date
                )
            else:
                # 全市场（分页获取）
                df_list = []
                offset = 0
                limit = 5000
                
                while True:
                    self._rate_limit()
                    df_part = self.ts_pro.daily_basic(
                        trade_date=trade_date,
                        offset=offset,
                        limit=limit
                    )
                    if df_part is None or len(df_part) == 0:
                        break
                    
                    df_list.append(df_part)
                    if len(df_part) < limit:
                        break
                    
                    offset += limit
                    logger.info(f"已获取 {offset} 条每日指标数据...")
                
                df = pd.concat(df_list, ignore_index=True) if df_list else None
            
            if df is not None and len(df) > 0:
                # 统一列名
                df['code'] = df['ts_code'].str.replace('.SZ', '').str.replace('.SH', '')
                # 市值单位转换（万元 -> 亿元）
                if 'total_mv' in df.columns:
                    df['total_mv'] = df['total_mv'] / 10000  # 转换为亿元
                if 'circ_mv' in df.columns:
                    df['circ_mv'] = df['circ_mv'] / 10000  # 转换为亿元
                
                logger.info(f"获取每日指标成功，共 {len(df)} 条")
                return df
                
        except Exception as e:
            logger.error(f"获取每日指标失败: {e}")
        
        return None
    
    def get_financial_data(self, stock_code, report_date=None):
        """
        获取财务数据（优化版，支持指定报告期）
        
        Args:
            stock_code: 股票代码
            report_date: 指定报告期（如 '20241231'），None则获取最新
            
        Returns:
            dict: 财务指标
        """
        logger.info(f"获取股票 {stock_code} 财务数据...")
        
        financial = {
            'pe': None, 'pb': None, 'ps': None,
            'total_mv': None, 'circ_mv': None,  # 新增市值字段
            'roe': None, 'revenue_yoy': None, 'profit_yoy': None,
            'gross_margin': None, 'debt_ratio': None
        }
        
        if self.use_tushare:
            try:
                ts_code = self._get_ts_code(stock_code)
                
                # 获取每日指标（包含PE/PB/市值等）
                self._rate_limit()
                daily_params = {'ts_code': ts_code}
                if report_date:
                    daily_params['trade_date'] = report_date
                
                daily_df = self.ts_pro.daily_basic(**daily_params)
                if daily_df is not None and len(daily_df) > 0:
                    latest = daily_df.iloc[0]
                    financial['pe'] = latest.get('pe_ttm') if 'pe_ttm' in daily_df.columns else latest.get('pe')
                    financial['pb'] = latest.get('pb')
                    financial['ps'] = latest.get('ps_ttm') if 'ps_ttm' in daily_df.columns else latest.get('ps')
                    # 市值转换为亿元
                    if 'total_mv' in daily_df.columns:
                        financial['total_mv'] = latest.get('total_mv', 0) / 10000
                    if 'circ_mv' in daily_df.columns:
                        financial['circ_mv'] = latest.get('circ_mv', 0) / 10000
                
                # 获取财务指标
                self._rate_limit()
                fin_params = {
                    'ts_code': ts_code,
                    'fields': 'roe,revenue_yoy,profit_yoy,grossprofit_margin,debt_to_assets'
                }
                if report_date:
                    fin_params['end_date'] = report_date
                    fin_params['limit'] = 1
                
                fin_df = self.ts_pro.fina_indicator(**fin_params)
                if fin_df is not None and len(fin_df) > 0:
                    latest = fin_df.iloc[0]
                    financial['roe'] = latest.get('roe')
                    financial['revenue_yoy'] = latest.get('revenue_yoy')
                    financial['profit_yoy'] = latest.get('profit_yoy')
                    financial['gross_margin'] = latest.get('grossprofit_margin')
                    financial['debt_ratio'] = latest.get('debt_to_assets')
                    
            except Exception as e:
                logger.error(f"Tushare 获取财务数据失败: {e}")
        
        # AKShare 备用方案
        if not self.use_tushare and AKSHARE_AVAILABLE:
            try:
                df = ak.stock_zh_a_spot_em()
                stock_data = df[df['代码'] == stock_code]
                if len(stock_data) > 0:
                    financial['pe'] = stock_data.iloc[0].get('市盈率-动态')
                    financial['pb'] = stock_data.iloc[0].get('市净率')
            except Exception as e:
                logger.error(f"AKShare 获取财务数据失败: {e}")
        
        return financial
    
    def update_all_stock_data(self, stock_list=None, limit=None, list_type='all', adj='qfq', **kwargs):
        """
        批量更新股票数据（优化版，支持复权）
        
        Args:
            stock_list: 股票列表，默认使用指定类型的股票池
            limit: 限制数量，用于测试
            list_type: 股票池类型（当stock_list为None时使用）
            adj: 复权类型，默认前复权
            **kwargs: 传递给 get_stock_list 的额外参数
            
        Returns:
            (成功数量, 失败数量)
        """
        if stock_list is None:
            stock_list = self.get_stock_list(list_type=list_type, **kwargs)
        
        if limit is not None:
            stock_list = stock_list.head(limit)
        
        success_count = 0
        fail_count = 0
        total = len(stock_list)
        
        logger.info(f"开始更新 {total} 只股票数据（复权: {adj}）...")
        
        for idx, row in stock_list.iterrows():
            try:
                stock_code = row['code']
                stock_name = row.get('name', stock_code)
                
                # 使用复权数据获取
                self.get_stock_daily(stock_code, adj=adj, refresh=True)
                
                success_count += 1
                if (idx + 1) % 10 == 0 or idx == 0:
                    logger.info(f"进度: {idx+1}/{total} - {stock_code} {stock_name} 成功")
                
                # 限流控制
                time.sleep(0.2)  # 200ms间隔，避免触发Tushare限流
                
            except Exception as e:
                fail_count += 1
                logger.error(f"{row['code']} 更新失败: {e}")
                # 失败后继续，不中断流程
        
        logger.info(f"更新完成: 成功 {success_count}, 失败 {fail_count}")
        
        return success_count, fail_count
    
    def get_money_flow(self, stock_code, trade_date=None):
        """
        获取资金流向数据（个股）
        
        Args:
            stock_code: 股票代码
            trade_date: 交易日期，None则获取最新
            
        Returns:
            DataFrame: 资金流向数据
        """
        if not self.use_tushare:
            return None
        
        try:
            ts_code = self._get_ts_code(stock_code)
            
            self._rate_limit()
            if trade_date:
                df = self.ts_pro.moneyflow(ts_code=ts_code, trade_date=trade_date)
            else:
                # 获取最近10天
                start_date = (datetime.now() - timedelta(days=30)).strftime('%Y%m%d')
                df = self.ts_pro.moneyflow(ts_code=ts_code, start_date=start_date)
            
            if df is not None and len(df) > 0:
                df['trade_date'] = pd.to_datetime(df['trade_date'])
                df.sort_values('trade_date', inplace=True)
                return df
                
        except Exception as e:
            logger.error(f"获取资金流向失败: {e}")
        
        return None


# 测试代码
if __name__ == "__main__":
    fetcher = DataFetcher()
    
    print("=" * 50)
    print("测试数据采集模块")
    print("=" * 50)
    
    # 测试获取全市场股票列表
    print("\n1. 测试获取全市场股票列表")
    stocks = fetcher.get_stock_list(list_type='all')
    print(f"   全市场股票列表: {len(stocks)} 只")
    print(stocks.head())
    
    # 测试获取沪深300成分股
    print("\n2. 测试获取沪深300成分股")
    hs300 = fetcher.get_stock_list(list_type='hs300')
    print(f"   沪深300成分股: {len(hs300)} 只")
    print(hs300.head())
    
    # 测试获取指数数据
    print("\n3. 测试获取指数数据")
    index_data = fetcher.get_index_data('000300')
    print(f"   沪深300数据: {len(index_data)} 条")
    print(index_data.tail())
    
    # 测试获取股票数据（前复权）
    print("\n4. 测试获取股票数据（前复权）")
    stock_data = fetcher.get_stock_daily('000001', adj='qfq')
    print(f"   平安银行数据: {len(stock_data)} 条")
    print(stock_data.tail())
    
    # 测试获取财务数据
    print("\n5. 测试获取财务数据")
    fin_data = fetcher.get_financial_data('000001')
    print(f"   财务数据: {fin_data}")
    
    # 测试批量获取每日指标
    print("\n6. 测试批量获取每日指标")
    daily_basic = fetcher.get_daily_basic_batch(trade_date='20250403')
    if daily_basic is not None:
        print(f"   每日指标数据: {len(daily_basic)} 条")
        print(daily_basic[['code', 'name', 'pe', 'pb', 'total_mv', 'turnover_rate']].head())
    
    print("\n" + "=" * 50)
    print("测试完成")
    print("=" * 50)