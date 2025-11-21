"""
工具函数模块
包含格式化、显示等辅助函数
"""

import pandas as pd
import numpy as np
from config import MARKET


def setup_pandas_display():
    """设置 pandas 显示选项，禁用科学计数法"""
    pd.set_option('display.float_format', lambda x: f'{x:,.2f}' if abs(x) >= 1 else f'{x:.6f}')
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', 50)
    pd.set_option('display.precision', 2)
    np.set_printoptions(suppress=True, precision=2)


def format_stock_code(code):
    """格式化股票代码显示（添加空格便于阅读）"""
    if isinstance(code, str) and len(code) >= 6:
        # 例如：SH600000 -> SH 600000
        if code.startswith('SH') or code.startswith('SZ'):
            return f"{code[:2]} {code[2:]}"
    return code


def get_stock_name_map(market=None):
    """
    获取股票名称映射
    
    Args:
        market: 市场代码，默认使用配置文件中的市场
    
    Returns:
        stock_name_map: 股票代码到名称的映射字典
    """
    if market is None:
        market = MARKET
    
    stock_name_map = {}
    try:
        from qlib.data import D
        # 尝试从 qlib 获取股票信息
        # 注意：qlib 默认不提供股票名称，但可以尝试从其他字段获取
        instruments = D.instruments(market)
        # 如果 qlib 支持股票名称字段，可以在这里获取
    except Exception as e:
        pass
    
    return stock_name_map

