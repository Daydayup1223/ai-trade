"""
数据加载模块
负责初始化 Qlib、下载数据、准备数据集
"""

import qlib
from qlib.constant import REG_CN
from qlib.utils import init_instance_by_config
from qlib.tests.data import GetData
import warnings
warnings.filterwarnings('ignore')

from config import (
    QLIB_PROVIDER_URI,
    QLIB_REGION,
    DATA_CONFIG,
    DATASET_CONFIG,
)


def init_qlib(provider_uri=None, region=None):
    """
    初始化 Qlib
    
    Args:
        provider_uri: 数据提供者路径，默认使用配置文件中的路径
        region: 区域设置，默认使用配置文件中的区域
    
    Returns:
        None
    """
    if provider_uri is None:
        provider_uri = QLIB_PROVIDER_URI
    if region is None:
        region = REG_CN if QLIB_REGION == "cn" else None
    
    print(f"初始化 Qlib: provider_uri={provider_uri}, region={region}")
    qlib.init(provider_uri=provider_uri, region=region)
    print("✅ Qlib 初始化完成！")


def download_data(provider_uri=None, region=None, exists_skip=True):
    """
    下载 Qlib 数据
    
    Args:
        provider_uri: 数据保存路径
        region: 区域设置
        exists_skip: 如果数据已存在是否跳过
    
    Returns:
        None
    """
    if provider_uri is None:
        provider_uri = QLIB_PROVIDER_URI
    if region is None:
        region = REG_CN if QLIB_REGION == "cn" else None
    
    print(f"正在检查并下载数据到: {provider_uri}")
    GetData().qlib_data(target_dir=provider_uri, region=region, exists_skip=exists_skip)
    print("✅ 数据准备完成！")


def prepare_dataset(dataset_config=None):
    """
    准备数据集
    
    Args:
        dataset_config: 数据集配置，默认使用配置文件中的配置
    
    Returns:
        dataset: 数据集对象
    """
    if dataset_config is None:
        dataset_config = DATASET_CONFIG
    
    print("正在准备数据集...")
    dataset = init_instance_by_config(dataset_config)
    print("✅ 数据集准备完成！")
    
    return dataset


def init_and_prepare_data(provider_uri=None, region=None, download=True):
    """
    初始化 Qlib 并准备数据（一站式函数）
    
    Args:
        provider_uri: 数据提供者路径
        region: 区域设置
        download: 是否下载数据
    
    Returns:
        dataset: 数据集对象
    """
    # 初始化 Qlib
    init_qlib(provider_uri, region)
    
    # 下载数据
    if download:
        download_data(provider_uri, region)
    
    # 准备数据集
    dataset = prepare_dataset()
    
    return dataset

