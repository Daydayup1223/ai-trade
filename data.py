
"""
Qlib 快速入门示例（修复版）
功能：使用 LightGBM 模型预测股票收益并进行回测
"""

import qlib
from qlib.constant import REG_CN
from qlib.utils import init_instance_by_config
from qlib.tests.data import GetData
import warnings
warnings.filterwarnings('ignore')

if __name__ == '__main__':

    print("="*60)
    print("Qlib 量化投资快速入门示例")
    print("="*60)

    # 1. 初始化 Qlib
    provider_uri = "~/.qlib/qlib_data/cn_data"
    qlib.init(provider_uri=provider_uri, region=REG_CN)

    # 2. 下载示例数据
    print("\n[1/5] 正在检查并下载数据...")
    GetData().qlib_data(target_dir=provider_uri, region=REG_CN, exists_skip=True)
    print("✅ 数据准备完成！")

    # 3. 定义数据集配置
    print("\n[2/5] 配置数据集...")
    market = "csi300"
    benchmark = "SH000300"

    data_handler_config = {
        "start_time": "2008-01-01",
        "end_time": "2020-08-01",
        "fit_start_time": "2008-01-01",
        "fit_end_time": "2014-12-31",
        "instruments": market,
    }

    task = {
        "model": {
            "class": "LGBModel",
            "module_path": "qlib.contrib.model.gbdt",
            "kwargs": {
                "loss": "mse",
                "colsample_bytree": 0.8879,
                "learning_rate": 0.0421,
                "subsample": 0.8789,
                "lambda_l1": 205.6999,
                "lambda_l2": 580.9768,
                "max_depth": 8,
                "num_leaves": 210,
                "num_threads": 20,
            },
        },
        "dataset": {
            "class": "DatasetH",
            "module_path": "qlib.data.dataset",
            "kwargs": {
                "handler": {
                    "class": "Alpha158",
                    "module_path": "qlib.contrib.data.handler",
                    "kwargs": data_handler_config,
                },
                "segments": {
                    "train": ("2008-01-01", "2014-12-31"),
                    "valid": ("2015-01-01", "2016-12-31"),
                    "test": ("2017-01-01", "2020-08-01"),
                },
            },
        },
    }

    # 4. 训练模型
    print("\n[3/5] 开始训练模型（这可能需要几分钟）...")
    model = init_instance_by_config(task["model"])
    dataset = init_instance_by_config(task["dataset"])

    model.fit(dataset)
    print("✅ 模型训练完成！")

    # 5. 预测
    print("\n[4/5] 生成预测结果...")
    predictions = model.predict(dataset)
    print("\n预测结果样例（显示前10条）：")
    print(predictions.head(10))
    print(f"\n总共生成 {len(predictions)} 条预测")

    # 6. 回测
    print("\n[5/5] 执行回测策略...")
    
    port_analysis_config = {
        "strategy": {
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy",
            "kwargs": {
                "signal": predictions,
                "topk": 50,
                "n_drop": 5,
            },
        },
        "backtest": {
            "start_time": "2017-01-01",
            "end_time": "2020-08-01",
            "account": 100000000,
            "benchmark": benchmark,
            "exchange_kwargs": {
                "freq": "day",
                "limit_threshold": 0.095,
                "deal_price": "close",
                "open_cost": 0.0005,
                "close_cost": 0.0015,
                "min_cost": 5,
            },
        },
    }

    strategy_config = port_analysis_config["strategy"]
    backtest_config = port_analysis_config["backtest"]

    strategy = init_instance_by_config(strategy_config)
    from qlib.backtest import backtest
    
    # 配置 executor
    executor_config = {
        "class": "SimulatorExecutor",
        "module_path": "qlib.backtest.executor",
        "kwargs": {
            "time_per_step": "day",
            "generate_portfolio_metrics": True,
        },
    }

    portfolio_metric, indicator = backtest(
        start_time=backtest_config["start_time"],
        end_time=backtest_config["end_time"],
        strategy=strategy,
        executor=executor_config,
        benchmark=backtest_config["benchmark"],
        account=backtest_config["account"],
        exchange_kwargs=backtest_config["exchange_kwargs"]
    )

    # 7. 输出结果
    print("\n" + "="*60)
    print("📊 回测结果汇总")
    print("="*60)
    
    import pandas as pd
    
    # indicator['1day'] 是一个 tuple: (交易记录DataFrame, Indicator对象)
    if '1day' in indicator:
        day_data = indicator['1day']
        
        if isinstance(day_data, tuple) and len(day_data) == 2:
            trade_df, indicator_obj = day_data
            
            # 显示汇总指标
            print("\n📈 策略表现指标:")
            
            # qlib 的 Indicator 对象有 analysis 方法返回指标字典
            try:
                if hasattr(indicator_obj, 'analysis'):
                    metrics = indicator_obj.analysis()
                    for key, value in metrics.items():
                        if isinstance(value, (int, float)) and not pd.isna(value):
                            if 'return' in str(key).lower() or 'drawdown' in str(key).lower():
                                print(f"  {key}: {value:.2%}")
                            else:
                                print(f"  {key}: {value:.4f}")
                elif isinstance(indicator_obj, pd.DataFrame):
                    print(indicator_obj.to_string())
                elif isinstance(indicator_obj, dict):
                    for key, value in indicator_obj.items():
                        if isinstance(value, (int, float)) and not pd.isna(value):
                            if 'return' in str(key).lower() or 'drawdown' in str(key).lower():
                                print(f"  {key}: {value:.2%}")
                            else:
                                print(f"  {key}: {value:.4f}")
                else:
                    print(f"  暂时无法解析指标（类型: {type(indicator_obj).__name__}）")
                    print(f"  可以从交易记录中计算基本指标")
            except Exception as e:
                print(f"  解析指标时出错: {e}")
            
            # 显示交易统计
            print(f"\n📊 交易统计:")
            print(f"  交易天数: {len(trade_df)}")
            if not trade_df.empty:
                print(f"  交易开始: {trade_df.index[0]}")
                print(f"  交易结束: {trade_df.index[-1]}")
                
                # 显示最近交易记录
                print(f"\n最近5天交易记录:")
                print(trade_df.tail(5).to_string())
    
    print("\n" + "="*60)

    # portfolio_metric['1day'] 也是一个 tuple: (回报DataFrame, 持仓详情dict)  
    print(f"\n💼 持仓信息:")
    if isinstance(portfolio_metric, dict) and '1day' in portfolio_metric:
        day_portfolio_data = portfolio_metric['1day']
        
        # 如果是 tuple，解包
        if isinstance(day_portfolio_data, tuple) and len(day_portfolio_data) == 2:
            portfolio_df, positions_dict = day_portfolio_data
            
            # portfolio_df 包含每日账户价值等信息
            if isinstance(portfolio_df, pd.DataFrame) and not portfolio_df.empty:
                print(f"  回测期间: {portfolio_df.index[0]} 至 {portfolio_df.index[-1]}")
                print(f"  总交易日: {len(portfolio_df)} 天")
                
                # 从 portfolio_df 中提取信息
                first_row = portfolio_df.iloc[0]
                last_row = portfolio_df.iloc[-1]
                
                # 计算总收益率
                init_account = first_row['account']
                final_account = last_row['account']
                total_return = (final_account / init_account - 1)
                
                # 计算累积收益率（基于 return 列）
                cumulative_return = (portfolio_df['return'] + 1).prod() - 1
                
                # 计算最大回撤
                cumulative_returns = (portfolio_df['return'] + 1).cumprod()
                running_max = cumulative_returns.cummax()
                drawdown = (cumulative_returns - running_max) / running_max
                max_drawdown = drawdown.min()
                
                # 计算年化收益率
                trading_days = len(portfolio_df)
                years = trading_days / 242  # 中国市场一年约242个交易日
                annualized_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0
                
                # 计算夏普比率
                daily_returns = portfolio_df['return']
                mean_return = daily_returns.mean()
                std_return = daily_returns.std()
                sharpe_ratio = (mean_return / std_return * (242 ** 0.5)) if std_return > 0 else 0
                
                print(f"\n账户表现:")
                print(f"  初始资金: ¥{init_account:,.2f}")
                print(f"  最终资产: ¥{final_account:,.2f}")
                print(f"  总收益率: {total_return:.2%}")
                print(f"  年化收益率: {annualized_return:.2%}")
                print(f"  最大回撤: {max_drawdown:.2%}")
                print(f"  夏普比率: {sharpe_ratio:.4f}")
                
                # 交易成本统计
                total_cost = last_row['total_cost']
                print(f"\n交易成本统计:")
                print(f"  累计交易额: ¥{last_row['total_turnover']:,.2f}")
                print(f"  累计交易成本: ¥{total_cost:,.2f}")
                print(f"  成本占比: {total_cost / init_account:.2%}")
                
                # 最终持仓情况
                final_cash = last_row['cash']
                final_value = last_row['value']
                print(f"\n最终持仓:")
                print(f"  股票市值: ¥{final_value:,.2f} ({final_value / final_account:.2%})")
                print(f"  现金余额: ¥{final_cash:,.2f} ({final_cash / final_account:.2%})")
            
            # 基准对比
            if 'bench' in portfolio_df.columns:
                bench_total_return = (portfolio_df['bench'] + 1).prod() - 1
                print(f"\n基准对比:")
                print(f"  基准总收益率: {bench_total_return:.2%}")
                print(f"  超额收益: {total_return - bench_total_return:.2%}")
                
                # 计算信息比率 (IR)
                excess_returns = portfolio_df['return'] - portfolio_df['bench']
                tracking_error = excess_returns.std()
                information_ratio = (excess_returns.mean() / tracking_error * (242 ** 0.5)) if tracking_error > 0 else 0
                print(f"  信息比率 (IR): {information_ratio:.4f}")
    
    print("\n" + "="*60)

    print("\n🎉 示例运行完成！")
    print("\n💡 提示：")
    print("   - 可以修改 topk 参数调整持仓股票数量")
    print("   - 可以修改时间范围进行不同时期的回测")
    print("   - 数据已缓存，下次运行会更快")
