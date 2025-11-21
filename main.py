"""
主入口文件
提供完整的训练、预测、回测流程
"""

import argparse
from data_loader import init_and_prepare_data
from model_trainer import train_model
from model_saver import save_model_with_metadata
from model_loader import load_model_with_metadata
from model_predictor import predict
from backtester import run_backtest, analyze_backtest_results
from config import MODEL_CONFIG, DATASET_CONFIG


def train_and_save():
    """训练模型并保存"""
    print("="*60)
    print("🚀 开始训练模型")
    print("="*60)
    
    # 初始化数据
    dataset = init_and_prepare_data()
    
    # 训练模型
    model, dataset = train_model()
    
    # 保存模型
    save_model_with_metadata(
        model,
        dataset_config=DATASET_CONFIG,
        model_config=MODEL_CONFIG
    )
    
    print("\n✅ 模型训练和保存完成！")
    return model, dataset


def load_and_predict(model_path=None):
    """加载模型并进行预测"""
    print("="*60)
    print("🔮 开始预测")
    print("="*60)
    
    # 初始化数据（预测需要数据集）
    from data_loader import init_and_prepare_data
    dataset = init_and_prepare_data(download=False)
    
    # 加载模型
    model, metadata = load_model_with_metadata(save_path=model_path)
    
    # 进行预测
    predictions = predict(model, dataset=dataset)
    
    print("\n预测结果样例（显示前10条）：")
    print(predictions.head(10))
    print(f"\n总共生成 {len(predictions)} 条预测")
    
    return predictions


def full_pipeline():
    """完整流程：训练 -> 预测 -> 回测"""
    print("="*60)
    print("🎯 完整量化投资流程")
    print("="*60)
    
    # 1. 初始化数据
    print("\n[1/5] 初始化数据...")
    dataset = init_and_prepare_data()
    
    # 2. 训练模型
    print("\n[2/5] 训练模型...")
    model, dataset = train_model()
    
    # 3. 保存模型
    print("\n[3/5] 保存模型...")
    save_model_with_metadata(
        model,
        dataset_config=DATASET_CONFIG,
        model_config=MODEL_CONFIG
    )
    
    # 4. 预测
    print("\n[4/5] 生成预测...")
    predictions = predict(model, dataset)
    
    # 5. 回测
    print("\n[5/5] 执行回测...")
    portfolio_metric, indicator = run_backtest(predictions)
    
    # 分析结果
    analyze_backtest_results(portfolio_metric, indicator)
    
    print("\n🎉 完整流程执行完成！")
    
    return model, predictions, portfolio_metric, indicator


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='量化投资系统')
    parser.add_argument(
        '--mode',
        type=str,
        default='full',
        choices=['train', 'predict', 'backtest', 'full'],
        help='运行模式: train(训练), predict(预测), backtest(回测), full(完整流程)'
    )
    parser.add_argument(
        '--model-path',
        type=str,
        default=None,
        help='模型文件路径（用于 predict 和 backtest 模式）'
    )
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        train_and_save()
    elif args.mode == 'predict':
        load_and_predict(args.model_path)
    elif args.mode == 'backtest':
        print("回测模式需要预测结果，请先运行 predict 模式")
        predictions = load_and_predict(args.model_path)
        portfolio_metric, indicator = run_backtest(predictions)
        analyze_backtest_results(portfolio_metric, indicator)
    elif args.mode == 'full':
        full_pipeline()


if __name__ == '__main__':
    main()

