"""
模型加载模块
负责从磁盘加载已保存的模型
"""

import os
import pickle
import joblib
import json
from pathlib import Path
from config import MODEL_SAVE_DIR, MODEL_SAVE_NAME


def load_model(save_path=None, save_dir=None, model_name=None, method='pickle'):
    """
    从磁盘加载模型
    
    Args:
        save_path: 模型文件完整路径（如果提供则优先使用）
        save_dir: 保存目录，默认使用配置文件中的路径
        model_name: 模型名称，默认使用配置文件中的名称
        method: 加载方法，'pickle' 或 'joblib'，如果为 None 则自动检测
    
    Returns:
        model: 加载的模型对象
    """
    # 确定文件路径
    if save_path is None:
        if save_dir is None:
            save_dir = MODEL_SAVE_DIR
        if model_name is None:
            model_name = MODEL_SAVE_NAME
        
        # 尝试不同的文件扩展名
        possible_paths = [
            os.path.join(save_dir, f"{model_name}.pkl"),
            os.path.join(save_dir, f"{model_name}.joblib"),
        ]
        
        save_path = None
        for path in possible_paths:
            if os.path.exists(path):
                save_path = path
                # 根据扩展名确定方法
                if path.endswith('.joblib'):
                    method = 'joblib'
                else:
                    method = 'pickle'
                break
        
        if save_path is None:
            raise FileNotFoundError(f"未找到模型文件，尝试过的路径: {possible_paths}")
    
    # 自动检测方法（如果未指定）
    if method is None:
        if save_path.endswith('.joblib'):
            method = 'joblib'
        else:
            method = 'pickle'
    
    # 加载模型
    print(f"正在从 {save_path} 加载模型（方法: {method}）...")
    if method == 'joblib':
        model = joblib.load(save_path)
    else:  # pickle
        with open(save_path, 'rb') as f:
            model = pickle.load(f)
    
    print(f"✅ 模型加载完成！")
    return model


def load_model_with_metadata(save_path=None, save_dir=None, model_name=None):
    """
    加载模型及其元数据
    
    Args:
        save_path: 模型文件完整路径（如果提供则优先使用）
        save_dir: 保存目录
        model_name: 模型名称
    
    Returns:
        model: 模型对象
        metadata: 元数据字典
    """
    # 加载模型
    if save_path:
        model = load_model(save_path=save_path)
        # 从路径推断目录和名称
        save_dir = os.path.dirname(save_path)
        model_name = os.path.basename(save_path).replace('.pkl', '').replace('.joblib', '')
    else:
        if save_dir is None:
            save_dir = MODEL_SAVE_DIR
        if model_name is None:
            model_name = MODEL_SAVE_NAME
        model = load_model(save_dir=save_dir, model_name=model_name)
    
    # 加载元数据
    metadata_path = os.path.join(save_dir, f"{model_name}_metadata.json")
    metadata = None
    if os.path.exists(metadata_path):
        print(f"正在加载元数据从: {metadata_path}")
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        print("✅ 元数据加载完成！")
    else:
        print(f"⚠️ 未找到元数据文件: {metadata_path}")
    
    return model, metadata

