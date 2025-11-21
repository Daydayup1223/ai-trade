
"""
实盘预测模块
负责使用训练好的模型预测明天的股票表现
"""

from qlib.utils import init_instance_by_config
from qlib.data import D
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def predict_tomorrow(model, stock_list=None, base_date=None):
    """
    预测明天的股票表现（实盘使用）
    
    Args:
        model: 训练好的模型对象
        stock_list: 股票列表，如果为 None 则使用 CSI300
        base_date: 基准日期（默认为今天）
    
    Returns:
        predictions: 预测结果 DataFrame
    """
    from qlib.contrib.data.handler import Alpha158
    from qlib.data.dataset import DatasetH
    
    # 确定日期
    if base_date is None:
        base_date = datetime.now().strftime('%Y-%m-%d')
    
    print(f"\n{'='*60}")
    print(f"🔮 实盘预测系统")
    print(f"{'='*60}")
    print(f"\n基准日期: {base_date}")
    print(f"预测目标: 下一个交易日的股票表现")
    
    # 确定股票池
    if stock_list is None:
        stock_list = "csi300"
        print(f"股票池: 沪深300成分股")
    else:
        print(f"股票池: 自定义 {len(stock_list)} 只股票")
    
    # 计算需要的历史数据范围
    # Alpha158 需要约 60 个交易日的历史数据
    start_date = (pd.Timestamp(base_date) - pd.Timedelta(days=100)).strftime('%Y-%m-%d')
    
    print(f"\n准备特征数据...")
    print(f"  历史数据范围: {start_date} 至 {base_date}")
    
    try:
        # 创建数据处理器
        handler_config = {
            "start_time": start_date,
            "end_time": base_date,
            "fit_start_time": start_date,
            "fit_end_time": base_date,
            "instruments": stock_list,
        }
        
        handler = Alpha158(**handler_config)
        
        # 创建预测数据集
        predict_dataset = DatasetH(
            handler=handler,
            segments={
                "predict": (base_date, base_date)  # 只预测这一天
            }
        )
        
        # 生成预测
        print(f"\n正在生成预测...")
        predictions = model.predict(predict_dataset)
        
        if predictions is None or predictions.empty:
            print("⚠️ 预测结果为空")
            return None
        
        print(f"✅ 成功生成 {len(predictions)} 只股票的预测")
        
        # 处理预测结果
        pred_df = predictions.reset_index()
        
        # 检查列名并重命名
        if len(pred_df.columns) == 3:
            # 通常是 (datetime, instrument, score)
            pred_df.columns = ['datetime', 'instrument', 'score']
        elif 'score' not in pred_df.columns:
            # 如果没有 score 列，使用最后一列作为预测得分
            score_col = pred_df.columns[-1]
            pred_df = pred_df.rename(columns={score_col: 'score'})
        
        # 按得分排序
        pred_df = pred_df.sort_values('score', ascending=False).reset_index(drop=True)
        pred_df['rank'] = range(1, len(pred_df) + 1)
        
        # 添加信号标签
        pred_df['signal'] = pred_df['score'].apply(lambda x: 
            '🔥 强烈看涨' if x > 0.03 else 
            '📈 看涨' if x > 0.01 else 
            '➡️ 中性' if x > -0.01 else 
            '📉 看跌' if x > -0.03 else 
            '❄️ 强烈看跌'
        )
        
        return pred_df
        
    except Exception as e:
        print(f"\n❌ 预测失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def predict_with_latest_data(model, stock_list=None):
    """
    使用最新可用数据进行预测
    
    Args:
        model: 训练好的模型
        stock_list: 股票列表
    
    Returns:
        predictions: 预测结果
    """
    # 自动检测最新可用日期
    try:
        # 获取数据集中的最新日期
        from qlib.data import D
        
        if stock_list is None:
            instruments = D.instruments("csi300")
        else:
            instruments = stock_list
        
        # 获取一只股票的最新数据来确定日期
        sample_stock = instruments[0] if isinstance(instruments, list) else None
        
        if sample_stock:
            # 获取最近的数据
            df = D.features(
                [sample_stock], 
                ['$close'], 
                start_time="2020-01-01",
                end_time=datetime.now().strftime('%Y-%m-%d'),
                freq='day'
            )
            
            if not df.empty:
                # 获取最新的交易日
                latest_date = df.index.get_level_values('datetime').max()
                base_date = latest_date.strftime('%Y-%m-%d')
                
                print(f"✅ 检测到最新数据日期: {base_date}")
                
                return predict_tomorrow(model, stock_list, base_date)
        
        # 如果无法检测，使用默认日期
        print("⚠️ 无法自动检测最新日期，使用默认配置")
        return predict_tomorrow(model, stock_list)
        
    except Exception as e:
        print(f"⚠️ 自动检测失败: {e}")
        return predict_tomorrow(model, stock_list)


def display_top_predictions(pred_df, top_k=20):
    """
    显示预测结果
    
    Args:
        pred_df: 预测结果 DataFrame
        top_k: 显示前 K 只
    """
    if pred_df is None or pred_df.empty:
        print("❌ 没有预测结果")
        return
    
    print(f"\n{'='*80}")
    print(f"🏆 预测排名 TOP {top_k}")
    print(f"{'='*80}")
    
    # 尝试获取最新价格
    try:
        from qlib.data import D
        
        stocks = pred_df.head(top_k)['instrument'].tolist()
        base_date = pred_df['datetime'].iloc[0] if 'datetime' in pred_df.columns else None
        
        if base_date:
            date_str = pd.Timestamp(base_date).strftime('%Y-%m-%d')
            
            # 获取价格数据
            price_df = D.features(
                stocks, 
                ['$close', '$change'], 
                start_time=date_str, 
                end_time=date_str,
                freq='day'
            )
            
            # 显示结果（带价格）
            print(f"\n{'排名':<6} {'股票代码':<12} {'预测得分':<12} {'信号':<15} "
                  f"{'最新价':<10} {'涨跌幅':<10}")
            print("-" * 80)
            
            for idx, row in pred_df.head(top_k).iterrows():
                stock = row['instrument']
                rank = row['rank']
                score = row['score']
                signal = row['signal']
                
                # 获取价格信息
                price = "N/A"
                change = "N/A"
                
                try:
                    if stock in price_df.index.get_level_values('instrument'):
                        stock_data = price_df.loc[(slice(None), stock), :]
                        if not stock_data.empty:
                            price = f"¥{float(stock_data['$close'].iloc[0]):,.2f}"
                            change = f"{float(stock_data['$change'].iloc[0]):,.2%}"
                except:
                    pass
                
                print(f"{rank:<6} {stock:<12} {score:>12.6f} {signal:<15} "
                      f"{price:<10} {change:<10}")
                      
    except Exception as e:
        # 如果获取价格失败，只显示基本信息
        print(f"\n{'排名':<6} {'股票代码':<12} {'预测得分':<12} {'信号':<15}")
        print("-" * 60)
        
        for idx, row in pred_df.head(top_k).iterrows():
            print(f"{row['rank']:<6} {row['instrument']:<12} "
                  f"{row['score']:>12.6f} {row['signal']:<15}")


def generate_trading_advice(pred_df, top_k=10):
    """
    生成交易建议
    
    Args:
        pred_df: 预测结果
        top_k: 推荐股票数量
    """
    if pred_df is None or pred_df.empty:
        return
    
    print(f"\n{'='*80}")
    print(f"💡 交易建议")
    print(f"{'='*80}")
    
    # 建议买入
    buy_list = pred_df[pred_df['score'] > 0.01].head(top_k)
    
    if not buy_list.empty:
        print(f"\n✅ 建议买入（预测上涨，Top {min(top_k, len(buy_list))}）:")
        for idx, row in buy_list.iterrows():
            print(f"  {row['rank']:2d}. {row['instrument']:<12} "
                  f"(得分: {row['score']:>8.6f}, {row['signal']})")
    else:
        print(f"\n⚠️ 当前无明确看涨的股票")
    
    # 建议规避
    avoid_list = pred_df[pred_df['score'] < -0.02].head(10)
    
    if not avoid_list.empty:
        print(f"\n⚠️ 建议规避（预测下跌）:")
        for idx, row in avoid_list.iterrows():
            print(f"  {row['rank']:3d}. {row['instrument']:<12} "
                  f"(得分: {row['score']:>8.6f}, {row['signal']})")
    
    print(f"\n{'='*80}")


# ===== 便捷函数 =====

def predict_with_model_path(model_path, stock_list=None, base_date=None):
    """
    从模型路径加载模型并预测明天
    
    Args:
        model_path: 模型文件路径
        stock_list: 股票列表
        base_date: 基准日期
    
    Returns:
        predictions: 预测结果
    """
    import pickle
    
    # 加载模型
    print(f"📂 加载模型: {model_path}")
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    print("✅ 模型加载成功")
    
    # 预测
    predictions = predict_tomorrow(model, stock_list, base_date)
    
    # 显示结果
    if predictions is not None:
        display_top_predictions(predictions, top_k=20)
        generate_trading_advice(predictions, top_k=10)
    
    return predictions


# ===== 使用示例 =====

if __name__ == '__main__':
    """
    使用示例
    """
    import qlib
    from qlib.constant import REG_CN
    
    # 初始化 Qlib
    provider_uri = "~/.qlib/qlib_data/cn_data"
    qlib.init(provider_uri=provider_uri, region=REG_CN)
    
    # 方法1: 使用模型路径直接预测
    predictions = predict_with_model_path(
        model_path='./models/lgb_model.pkl',
        base_date='2020-07-31'  # 使用数据集中的最后一天
    )
    
    # 方法2: 先加载模型再预测
    """
    import pickle
    with open('./models/qlib_lgb_model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    predictions = predict_tomorrow(
        model=model,
        base_date='2020-07-31'
    )
    
    display_top_predictions(predictions)
    generate_trading_advice(predictions)
    """
