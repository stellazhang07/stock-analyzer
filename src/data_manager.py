"""
数据管理器
负责数据存储、读取和更新管理
支持多种股票池类型的管理
"""
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import logging
from typing import Optional, List, Dict, Any
import json

logger = logging.getLogger(__name__)

# 添加项目根目录到路径
import sys
sys.path.append(str(Path(__file__).parent.parent))

from config import DATA_DIR


class DataManager:
    """数据管理器"""
    
    def __init__(self):
        self.data_dir = Path(DATA_DIR)
        self.data_dir.mkdir(exist_ok=True)
        
        # 子目录
        self.stock_dir = self.data_dir / "stocks"
        self.index_dir = self.data_dir / "indices"
        self.factor_dir = self.data_dir / "factors"
        self.pool_dir = self.data_dir / "stock_pools"  # 股票池存储目录
        
        for d in [self.stock_dir, self.index_dir, self.factor_dir, self.pool_dir]:
            d.mkdir(exist_ok=True)
        
        # 股票池配置文件
        self.pool_config_file = self.pool_dir / "pool_config.json"
        self._init_pool_config()
    
    def _init_pool_config(self):
        """初始化股票池配置文件"""
        if not self.pool_config_file.exists():
            default_config = {
                "current_pool": "all",  # 当前使用的股票池类型
                "pools": {
                    "all": {
                        "name": "全市场A股",
                        "type": "all",
                        "description": "A股全市场股票列表",
                        "last_update": None,
                        "stock_count": 0
                    },
                    "hs300": {
                        "name": "沪深300成分股",
                        "type": "hs300",
                        "description": "沪深300指数成分股",
                        "last_update": None,
                        "stock_count": 0
                    },
                    "zz500": {
                        "name": "中证500成分股",
                        "type": "zz500",
                        "description": "中证500指数成分股",
                        "last_update": None,
                        "stock_count": 0
                    },
                    "cyb": {
                        "name": "创业板指成分股",
                        "type": "cyb",
                        "description": "创业板指数成分股",
                        "last_update": None,
                        "stock_count": 0
                    }
                },
                "custom_pools": {}  # 自定义股票池
            }
            self._save_pool_config(default_config)
    
    def _save_pool_config(self, config: dict):
        """保存股票池配置"""
        with open(self.pool_config_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
    
    def _load_pool_config(self) -> dict:
        """加载股票池配置"""
        if self.pool_config_file.exists():
            with open(self.pool_config_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}
    
    def save_stock_data(self, stock_code: str, df: pd.DataFrame):
        """保存股票数据"""
        file_path = self.stock_dir / f"{stock_code}.parquet"
        df.to_parquet(file_path)
        logger.info(f"保存股票数据: {stock_code}, {len(df)} 条")
    
    def load_stock_data(self, stock_code: str) -> Optional[pd.DataFrame]:
        """加载股票数据"""
        file_path = self.stock_dir / f"{stock_code}.parquet"
        if file_path.exists():
            return pd.read_parquet(file_path)
        return None
    
    def save_index_data(self, index_code: str, df: pd.DataFrame):
        """保存指数数据"""
        file_path = self.index_dir / f"{index_code}.parquet"
        df.to_parquet(file_path)
        logger.info(f"保存指数数据: {index_code}, {len(df)} 条")
    
    def load_index_data(self, index_code: str) -> Optional[pd.DataFrame]:
        """加载指数数据"""
        file_path = self.index_dir / f"{index_code}.parquet"
        if file_path.exists():
            return pd.read_parquet(file_path)
        return None
    
    def save_factors(self, date: str, factors_df: pd.DataFrame):
        """保存因子数据"""
        file_path = self.factor_dir / f"factors_{date}.parquet"
        factors_df.to_parquet(file_path)
        logger.info(f"保存因子数据: {date}, {len(factors_df)} 只股票")
    
    def load_latest_factors(self) -> Optional[pd.DataFrame]:
        """加载最新的因子数据"""
        files = list(self.factor_dir.glob("factors_*.parquet"))
        if not files:
            return None
        
        # 按日期排序，取最新的
        latest_file = sorted(files)[-1]
        return pd.read_parquet(latest_file)
    
    def get_stock_list(self, pool_type: str = None) -> pd.DataFrame:
        """
        获取股票列表（从指定股票池）
        
        Args:
            pool_type: 股票池类型
                - None: 使用当前配置的股票池
                - 'all': 全市场A股
                - 'hs300': 沪深300成分股
                - 'zz500': 中证500成分股
                - 'cyb': 创业板指成分股
                - 'custom_xxx': 自定义股票池
                
        Returns:
            DataFrame: 股票列表
        """
        if pool_type is None:
            config = self._load_pool_config()
            pool_type = config.get('current_pool', 'all')
        
        # 检查是否是自定义股票池
        if pool_type.startswith('custom_'):
            return self.load_custom_pool(pool_type)
        
        # 内置股票池
        file_path = self.data_dir / f"stock_list_{pool_type}.parquet"
        if file_path.exists():
            return pd.read_parquet(file_path)
        
        logger.warning(f"股票池 {pool_type} 不存在，返回空DataFrame")
        return pd.DataFrame()
    
    def save_stock_list(self, pool_type: str, df: pd.DataFrame, update_config: bool = True):
        """
        保存股票列表到指定股票池
        
        Args:
            pool_type: 股票池类型
            df: 股票列表DataFrame
            update_config: 是否更新配置中的股票数量
        """
        file_path = self.data_dir / f"stock_list_{pool_type}.parquet"
        df.to_parquet(file_path)
        
        # 更新配置
        if update_config:
            config = self._load_pool_config()
            if pool_type in config.get('pools', {}):
                config['pools'][pool_type]['last_update'] = datetime.now().isoformat()
                config['pools'][pool_type]['stock_count'] = len(df)
                self._save_pool_config(config)
        
        logger.info(f"保存股票池 {pool_type}: {len(df)} 只")
    
    def save_custom_pool(self, pool_name: str, df: pd.DataFrame, 
                         description: str = "", file_source: str = "") -> str:
        """
        保存自定义股票池
        
        Args:
            pool_name: 股票池名称（用于显示）
            df: 股票列表DataFrame
            description: 描述信息
            file_source: 源文件路径
            
        Returns:
            pool_id: 股票池ID
        """
        # 生成唯一ID
        import hashlib
        import time
        pool_id = f"custom_{hashlib.md5(f"{pool_name}_{time.time()}".encode()).hexdigest()[:8]}"
        
        # 保存股票列表
        file_path = self.data_dir / f"stock_list_{pool_id}.parquet"
        df.to_parquet(file_path)
        
        # 更新配置
        config = self._load_pool_config()
        
        if 'custom_pools' not in config:
            config['custom_pools'] = {}
        
        config['custom_pools'][pool_id] = {
            'name': pool_name,
            'type': 'custom',
            'description': description,
            'file_source': file_source,
            'created_at': datetime.now().isoformat(),
            'last_update': datetime.now().isoformat(),
            'stock_count': len(df)
        }
        
        self._save_pool_config(config)
        logger.info(f"保存自定义股票池 {pool_name} (ID: {pool_id}): {len(df)} 只")
        
        return pool_id
    
    def load_custom_pool(self, pool_id: str) -> pd.DataFrame:
        """
        加载自定义股票池
        
        Args:
            pool_id: 股票池ID
            
        Returns:
            DataFrame: 股票列表
        """
        file_path = self.data_dir / f"stock_list_{pool_id}.parquet"
        if file_path.exists():
            return pd.read_parquet(file_path)
        return pd.DataFrame()
    
    def delete_custom_pool(self, pool_id: str) -> bool:
        """
        删除自定义股票池
        
        Args:
            pool_id: 股票池ID
            
        Returns:
            bool: 是否删除成功
        """
        # 删除数据文件
        file_path = self.data_dir / f"stock_list_{pool_id}.parquet"
        if file_path.exists():
            file_path.unlink()
        
        # 更新配置
        config = self._load_pool_config()
        if pool_id in config.get('custom_pools', {}):
            del config['custom_pools'][pool_id]
            self._save_pool_config(config)
            logger.info(f"删除自定义股票池: {pool_id}")
            return True
        
        return False
    
    def get_all_pools(self) -> Dict[str, Any]:
        """
        获取所有可用的股票池
        
        Returns:
            dict: 股票池信息
        """
        config = self._load_pool_config()
        
        pools = {}
        
        # 内置股票池
        for pool_id, pool_info in config.get('pools', {}).items():
            pools[pool_id] = pool_info.copy()
            pools[pool_id]['id'] = pool_id
        
        # 自定义股票池
        for pool_id, pool_info in config.get('custom_pools', {}).items():
            pools[pool_id] = pool_info.copy()
            pools[pool_id]['id'] = pool_id
        
        return pools
    
    def set_current_pool(self, pool_type: str) -> bool:
        """
        设置当前使用的股票池
        
        Args:
            pool_type: 股票池类型
            
        Returns:
            bool: 是否设置成功
        """
        config = self._load_pool_config()
        
        # 检查股票池是否存在
        all_pools = {**config.get('pools', {}), **config.get('custom_pools', {})}
        if pool_type not in all_pools and pool_type != 'all':
            logger.warning(f"股票池 {pool_type} 不存在")
            return False
        
        config['current_pool'] = pool_type
        self._save_pool_config(config)
        logger.info(f"设置当前股票池: {pool_type}")
        
        return True
    
    def get_current_pool_info(self) -> Dict[str, Any]:
        """
        获取当前股票池信息
        
        Returns:
            dict: 当前股票池信息
        """
        config = self._load_pool_config()
        current_pool = config.get('current_pool', 'all')
        
        all_pools = {**config.get('pools', {}), **config.get('custom_pools', {})}
        pool_info = all_pools.get(current_pool, {})
        pool_info['id'] = current_pool
        
        # 获取实际的股票列表数量
        df = self.get_stock_list(current_pool)
        pool_info['actual_count'] = len(df)
        
        return pool_info
    
    def get_stock_data_status(self, stock_code: str) -> Dict[str, Any]:
        """
        获取单个股票的数据状态
        
        Args:
            stock_code: 股票代码
            
        Returns:
            dict: 数据状态
        """
        file_path = self.stock_dir / f"{stock_code}.parquet"
        
        if not file_path.exists():
            return {
                'exists': False,
                'has_data': False
            }
        
        df = pd.read_parquet(file_path)
        if len(df) == 0:
            return {
                'exists': True,
                'has_data': False
            }
        
        return {
            'exists': True,
            'has_data': True,
            'rows': len(df),
            'start_date': df['date'].min(),
            'end_date': df['date'].max(),
            'last_update': datetime.fromtimestamp(file_path.stat().st_mtime)
        }
    
    def get_data_status(self, pool_type: str = None) -> dict:
        """
        获取数据状态
        
        Args:
            pool_type: 指定股票池类型，None表示使用当前配置
            
        Returns:
            dict: 数据状态
        """
        if pool_type is None:
            pool_info = self.get_current_pool_info()
            pool_type = pool_info.get('id', 'all')
        
        stock_list = self.get_stock_list(pool_type)
        stock_codes = stock_list['code'].tolist() if not stock_list.empty else []
        
        # 统计已缓存的股票
        cached_stocks = []
        for code in stock_codes:
            file_path = self.stock_dir / f"{code}.parquet"
            if file_path.exists():
                cached_stocks.append(code)
        
        status = {
            'stock_pool': pool_type,
            'pool_total': len(stock_codes),
            'cached_stocks': len(cached_stocks),
            'cache_rate': len(cached_stocks) / len(stock_codes) if stock_codes else 0,
            'indices': len(list(self.index_dir.glob("*.parquet"))),
            'last_update': None
        }
        
        # 获取最新更新时间
        all_files = list(self.stock_dir.glob("*.parquet")) + list(self.index_dir.glob("*.parquet"))
        if all_files:
            latest = max([f.stat().st_mtime for f in all_files])
            status['last_update'] = datetime.fromtimestamp(latest)
        
        return status
    
    def get_data_update_suggestions(self, pool_type: str = None) -> List[str]:
        """
        获取数据更新建议
        
        Args:
            pool_type: 股票池类型
            
        Returns:
            list: 更新建议列表
        """
        suggestions = []
        
        if pool_type is None:
            pool_info = self.get_current_pool_info()
            pool_type = pool_info.get('id', 'all')
        
        stock_list = self.get_stock_list(pool_type)
        
        if stock_list.empty:
            suggestions.append(f"股票池 {pool_type} 为空，请先获取股票列表")
            return suggestions
        
        # 检查数据新鲜度
        outdated_count = 0
        missing_count = 0
        
        for _, row in stock_list.iterrows():
            code = row['code']
            file_path = self.stock_dir / f"{code}.parquet"
            
            if not file_path.exists():
                missing_count += 1
                continue
            
            df = pd.read_parquet(file_path)
            if not df.empty:
                last_date = df['date'].max()
                if (datetime.now() - last_date).days > 5:
                    outdated_count += 1
        
        if missing_count > 0:
            suggestions.append(f"缺少 {missing_count} 只股票的数据，建议更新")
        
        if outdated_count > 0:
            suggestions.append(f"有 {outdated_count} 只股票数据超过5天未更新，建议更新")
        
        if missing_count == 0 and outdated_count == 0:
            suggestions.append("数据状态良好，无需更新")
        
        return suggestions
    
    def get_stock_list_summary(self) -> pd.DataFrame:
        """
        获取股票列表摘要信息
        
        Returns:
            DataFrame: 包含所有股票的基本信息和数据状态
        """
        current_pool = self.get_current_pool_info()
        stock_list = self.get_stock_list()
        
        if stock_list.empty:
            return pd.DataFrame()
        
        summaries = []
        for _, row in stock_list.iterrows():
            code = row['code']
            name = row.get('name', code)
            status = self.get_stock_data_status(code)
            
            summaries.append({
                'code': code,
                'name': name,
                'has_data': status.get('has_data', False),
                'rows': status.get('rows', 0),
                'start_date': status.get('start_date'),
                'end_date': status.get('end_date'),
                'last_update': status.get('last_update')
            })
        
        return pd.DataFrame(summaries)


if __name__ == "__main__":
    manager = DataManager()
    
    # 获取当前股票池信息
    current_pool = manager.get_current_pool_info()
    print(f"当前股票池: {current_pool}")
    
    # 获取数据状态
    status = manager.get_data_status()
    print(f"数据状态: {status}")
    
    # 获取更新建议
    suggestions = manager.get_data_update_suggestions()
    print(f"更新建议: {suggestions}")
    
    # 获取所有可用股票池
    all_pools = manager.get_all_pools()
    print(f"可用股票池: {list(all_pools.keys())}")