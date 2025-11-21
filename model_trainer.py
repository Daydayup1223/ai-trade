"""
模型训练模块
负责模型的训练和评估
"""

from qlib.utils import init_instance_by_config
from config import MODEL_CONFIG, DATASET_CONFIG


def create_model(model_config=None):
    """
    创建模型实例
    
    Args:
        model_config: 模型配置，默认使用配置文件中的配置
    
    Returns:
        model: 模型对象
    """
    if model_config is None:
        model_config = MODEL_CONFIG
    
    print("正在创建模型...")
    model = init_instance_by_config(model_config)
    print(f"✅ 模型创建完成！模型类型: {model_config.get('class', 'Unknown')}")
    
    return model


def train_model(model=None, dataset=None, model_config=None, dataset_config=None):
    """
    训练模型
    
    Args:
        model: 模型对象，如果为 None 则创建新模型
        dataset: 数据集对象，如果为 None 则创建新数据集
        model_config: 模型配置
        dataset_config: 数据集配置
    
    Returns:
        model: 训练好的模型对象
        dataset: 数据集对象
    """
    # 创建模型（如果未提供）
    if model is None:
        model = create_model(model_config)
    
    # 准备数据集（如果未提供）
    if dataset is None:
        from data_loader import prepare_dataset
        dataset = prepare_dataset(dataset_config)
    
    # 训练模型
    print("\n开始训练模型（这可能需要几分钟）...")
    if dataset_config:
        segments = dataset_config.get('kwargs', {}).get('segments', {})
        print(f"训练集: {segments.get('train', 'N/A')}")
        print(f"验证集: {segments.get('valid', 'N/A')}")
    
    model.fit(dataset)
    print("✅ 模型训练完成！")
    
    return model, dataset


def train_model_from_config():
    """
    从配置文件训练模型（便捷函数）
    
    Returns:
        model: 训练好的模型对象
        dataset: 数据集对象
    """
    return train_model()

