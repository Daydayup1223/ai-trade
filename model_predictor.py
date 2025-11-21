"""
模型预测模块
负责使用训练好的模型进行预测
"""

from qlib.utils import init_instance_by_config
from config import DATASET_CONFIG


def predict(model, dataset=None, dataset_config=None, segment='test'):
    """
    使用模型进行预测
    
    Args:
        model: 训练好的模型对象
        dataset: 数据集对象，如果为 None 则创建新数据集
        dataset_config: 数据集配置
        segment: 要预测的数据段，'train', 'valid', 'test' 或 'all'
    
    Returns:
        predictions: 预测结果 DataFrame
    """
    # 准备数据集（如果未提供）
    if dataset is None:
        from data_loader import prepare_dataset
        if dataset_config is None:
            dataset_config = DATASET_CONFIG
        dataset = prepare_dataset(dataset_config)
    
    print(f"正在生成预测结果（数据段: {segment}）...")
    
    # 进行预测
    if segment == 'all':
        predictions = model.predict(dataset)
    else:
        # 只预测指定段
        predictions = model.predict(dataset.get_segment(segment))
    
    print(f"✅ 预测完成！共生成 {len(predictions)} 条预测")
    
    return predictions


def predict_with_model_path(model_path, dataset_config=None, segment='test'):
    """
    从模型路径加载模型并进行预测（便捷函数）
    
    Args:
        model_path: 模型文件路径
        dataset_config: 数据集配置
        segment: 要预测的数据段
    
    Returns:
        predictions: 预测结果 DataFrame
    """
    from model_loader import load_model
    
    # 加载模型
    model = load_model(save_path=model_path)
    
    # 进行预测
    predictions = predict(model, dataset_config=dataset_config, segment=segment)
    
    return predictions

