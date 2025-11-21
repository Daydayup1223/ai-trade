"""
模型保存模块
负责将训练好的模型保存到磁盘
"""

import os
import pickle
import joblib
from pathlib import Path
from config import MODEL_SAVE_DIR, MODEL_SAVE_NAME


def ensure_dir(directory):
    """确保目录存在"""
    Path(directory).mkdir(parents=True, exist_ok=True)


def save_model(model, save_dir=None, model_name=None, method='pickle'):
    """
    保存模型到磁盘
    
    Args:
        model: 要保存的模型对象
        save_dir: 保存目录，默认使用配置文件中的路径
        model_name: 模型名称，默认使用配置文件中的名称
        method: 保存方法，'pickle' 或 'joblib'
    
    Returns:
        save_path: 保存的文件路径
    """
    if save_dir is None:
        save_dir = MODEL_SAVE_DIR
    if model_name is None:
        model_name = MODEL_SAVE_NAME
    
    # 确保目录存在
    ensure_dir(save_dir)
    
    # 构建保存路径
    if method == 'joblib':
        save_path = os.path.join(save_dir, f"{model_name}.joblib")
        print(f"正在使用 joblib 保存模型到: {save_path}")
        joblib.dump(model, save_path)
    else:  # 默认使用 pickle
        save_path = os.path.join(save_dir, f"{model_name}.pkl")
        print(f"正在使用 pickle 保存模型到: {save_path}")
        with open(save_path, 'wb') as f:
            pickle.dump(model, f)
    
    print(f"✅ 模型已保存到: {save_path}")
    return save_path


def save_model_with_metadata(model, dataset_config=None, model_config=None, 
                             save_dir=None, model_name=None, method='pickle'):
    """
    保存模型及其元数据
    
    Args:
        model: 要保存的模型对象
        dataset_config: 数据集配置（用于记录训练参数）
        model_config: 模型配置（用于记录模型参数）
        save_dir: 保存目录
        model_name: 模型名称
        method: 保存方法
    
    Returns:
        save_path: 保存的文件路径
        metadata_path: 元数据文件路径
    """
    if save_dir is None:
        save_dir = MODEL_SAVE_DIR
    if model_name is None:
        model_name = MODEL_SAVE_NAME
    
    # 确保目录存在
    ensure_dir(save_dir)
    
    # 保存模型
    model_path = save_model(model, save_dir, model_name, method)
    
    # 保存元数据
    import json
    metadata = {
        "model_config": model_config,
        "dataset_config": dataset_config,
        "model_path": model_path,
    }
    
    metadata_path = os.path.join(save_dir, f"{model_name}_metadata.json")
    print(f"正在保存元数据到: {metadata_path}")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"✅ 元数据已保存到: {metadata_path}")
    return model_path, metadata_path

