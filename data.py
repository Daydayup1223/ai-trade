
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
            "start_time": "2020-01-01",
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
    import numpy as np
    
    # 设置 pandas 显示选项，禁用科学计数法
    pd.set_option('display.float_format', lambda x: f'{x:,.2f}' if abs(x) >= 1 else f'{x:.6f}')
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', 50)
    pd.set_option('display.precision', 2)
    np.set_printoptions(suppress=True, precision=2)
    
    # 尝试获取股票名称映射
    stock_name_map = {}
    try:
        from qlib.data import D
        # 尝试从 qlib 获取股票信息
        # 注意：qlib 默认不提供股票名称，但可以尝试从其他字段获取
        # 这里先创建一个空的映射，后续可以通过其他数据源补充
        instruments = D.instruments(market)
        # 如果 qlib 支持股票名称字段，可以这样获取：
        # stock_info_df = D.features(instruments, ['$name'], start_time='2020-01-01', end_time='2020-01-01')
        # for code in instruments:
        #     if code in stock_info_df.index:
        #         stock_name_map[code] = stock_info_df.loc[code, '$name']
    except Exception as e:
        # 如果获取失败，使用代码作为名称
        pass
    
    # 辅助函数：格式化股票代码显示（添加空格便于阅读）
    def format_stock_code(code):
        """格式化股票代码显示"""
        if isinstance(code, str) and len(code) >= 6:
            # 例如：SH600000 -> SH 600000
            if code.startswith('SH') or code.startswith('SZ'):
                return f"{code[:2]} {code[2:]}"
        return code
    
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
                                print(f"  {key}: {value:,.4f}")
                elif isinstance(indicator_obj, pd.DataFrame):
                    print(indicator_obj.to_string())
                elif isinstance(indicator_obj, dict):
                    for key, value in indicator_obj.items():
                        if isinstance(value, (int, float)) and not pd.isna(value):
                            if 'return' in str(key).lower() or 'drawdown' in str(key).lower():
                                print(f"  {key}: {value:.2%}")
                            else:
                                print(f"  {key}: {value:,.4f}")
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
                
                # 从 positions_dict 提取最近5天的持仓明细
                print(f"\n🔍 调试信息 - portfolio_metric 类型: {type(portfolio_metric)}")
                if isinstance(portfolio_metric, dict):
                    print(f"  portfolio_metric keys: {list(portfolio_metric.keys())}")
                
                if isinstance(portfolio_metric, dict) and '1day' in portfolio_metric:
                    day_portfolio_data = portfolio_metric['1day']
                    print(f"  day_portfolio_data 类型: {type(day_portfolio_data)}")
                    
                    if isinstance(day_portfolio_data, tuple):
                        print(f"  day_portfolio_data 长度: {len(day_portfolio_data)}")
                        if len(day_portfolio_data) >= 1:
                            print(f"  第一个元素类型: {type(day_portfolio_data[0])}")
                        if len(day_portfolio_data) >= 2:
                            print(f"  第二个元素类型: {type(day_portfolio_data[1])}")
                            positions_dict = day_portfolio_data[1]
                            print(f"  positions_dict 类型: {type(positions_dict)}")
                            if isinstance(positions_dict, dict):
                                print(f"  positions_dict keys 数量: {len(positions_dict)}")
                                if len(positions_dict) > 0:
                                    sample_key = list(positions_dict.keys())[0]
                                    print(f"  示例 key: {sample_key}, 类型: {type(sample_key)}")
                                    sample_value = positions_dict[sample_key]
                                    print(f"  示例 value 类型: {type(sample_value)}")
                                    if isinstance(sample_value, dict):
                                        print(f"  示例 value keys: {list(sample_value.keys())}")
                                        if 'position' in sample_value:
                                            pos = sample_value['position']
                                            print(f"  position 类型: {type(pos)}")
                                            if isinstance(pos, dict):
                                                print(f"  position keys 数量: {len(pos)}")
                                                print(f"  position keys 示例: {list(pos.keys())[:10]}")
                    
                    if isinstance(day_portfolio_data, tuple) and len(day_portfolio_data) == 2:
                        _, positions_dict = day_portfolio_data
                        
                        if isinstance(positions_dict, dict):
                            # 提取所有日期并排序
                            dates = []
                            for key in positions_dict.keys():
                                if isinstance(key, pd.Timestamp):
                                    dates.append(key)
                                elif isinstance(key, str):
                                    try:
                                        dates.append(pd.Timestamp(key))
                                    except:
                                        pass
                            
                            dates = sorted(dates)
                            print(f"  提取到的日期数量: {len(dates)}")
                            if len(dates) > 0:
                                print(f"  最早日期: {dates[0]}, 最晚日期: {dates[-1]}")
                            
                            if len(dates) >= 1:
                                # 获取最近5天的日期
                                recent_dates = dates[-5:] if len(dates) >= 5 else dates
                                
                                print(f"\n📋 最近5天持仓信息:")
                                print("=" * 120)
                                
                                # 处理最近5天
                                for date in recent_dates:
                                    date_data = positions_dict.get(date)
                                    
                                    # date_data 是 Position 对象，不是字典
                                    if date_data is None:
                                        continue
                                    
                                    # 从交易记录中获取当日交易信息
                                    date_str = date.strftime('%Y-%m-%d') if isinstance(date, pd.Timestamp) else str(date)
                                    trade_info = None
                                    if date in trade_df.index:
                                        trade_info = trade_df.loc[date]
                                    elif pd.Timestamp(date_str) in trade_df.index:
                                        trade_info = trade_df.loc[pd.Timestamp(date_str)]
                                    
                                    # 提取当前持仓
                                    stock_holdings = []
                                    cash = 0
                                    account_value = 0
                                    
                                    # 获取 Position 对象的属性
                                    try:
                                        # 获取现金
                                        if hasattr(date_data, 'get_cash'):
                                            cash = float(date_data.get_cash())
                                        elif hasattr(date_data, 'cash'):
                                            cash = float(date_data.cash)
                                        else:
                                            cash = 0
                                        
                                        # 获取持仓股票列表
                                        stock_list = []
                                        if hasattr(date_data, 'get_stock_list'):
                                            stock_list = date_data.get_stock_list()
                                        elif hasattr(date_data, 'get_stock_amount_dict'):
                                            stock_dict = date_data.get_stock_amount_dict()
                                            if isinstance(stock_dict, dict):
                                                stock_list = [code for code, amount in stock_dict.items() if amount > 0]
                                        elif hasattr(date_data, 'position'):
                                            pos = date_data.position
                                            if isinstance(pos, dict):
                                                stock_list = [code for code, info in pos.items() if code not in ['cash', 'now_account_value', 'init_cash', '_settle_type']]
                                        
                                        # 获取每只股票的持仓信息
                                        for stock_code in stock_list:
                                            # 获取持仓数量
                                            amount = 0
                                            if hasattr(date_data, 'get_stock_amount'):
                                                try:
                                                    amount = float(date_data.get_stock_amount(stock_code))
                                                except:
                                                    pass
                                            
                                            if amount > 0:
                                                # 获取股票价格
                                                price = 0
                                                if hasattr(date_data, 'get_stock_price'):
                                                    try:
                                                        price = float(date_data.get_stock_price(stock_code))
                                                    except:
                                                        pass
                                                
                                                # 如果还是没有价格，从 qlib 数据获取
                                                if price == 0:
                                                    try:
                                                        from qlib.data import D
                                                        price_df = D.features([stock_code], ['$close'], start_time=date_str, end_time=date_str, freq='day')
                                                        if not price_df.empty:
                                                            # 尝试不同的索引方式
                                                            if stock_code in price_df.index:
                                                                price = float(price_df.loc[stock_code, '$close'])
                                                            elif len(price_df) > 0:
                                                                price = float(price_df.iloc[0, 0])
                                                    except:
                                                        pass
                                                
                                                # 获取权重
                                                weight = 0
                                                if hasattr(date_data, 'get_stock_weight'):
                                                    try:
                                                        weight = float(date_data.get_stock_weight(stock_code))
                                                    except:
                                                        pass
                                                
                                                # 计算市值
                                                market_value = amount * price if price > 0 else 0
                                                
                                                stock_holdings.append({
                                                    'code': stock_code,
                                                    'amount': amount,
                                                    'price': price,
                                                    'weight': weight,
                                                    'market_value': market_value
                                                })
                                        
                                        # 计算账户总值
                                        # 方法1: 使用 calculate_value 方法
                                        if hasattr(date_data, 'calculate_value'):
                                            try:
                                                account_value = float(date_data.calculate_value())
                                            except:
                                                account_value = 0
                                        else:
                                            account_value = 0
                                        
                                        # 方法2: 如果还是0，用现金+股票总市值计算
                                        if account_value == 0:
                                            total_stock_value = sum(s['market_value'] for s in stock_holdings)
                                            account_value = cash + total_stock_value
                                        
                                        # 如果权重为0，重新计算权重
                                        if account_value > 0:
                                            for stock in stock_holdings:
                                                if stock['weight'] == 0:
                                                    stock['weight'] = (stock['market_value'] / account_value)
                                        
                                    except Exception as e:
                                        print(f"  ⚠️ 提取持仓信息时出错: {e}")
                                        import traceback
                                        if date == recent_dates[0]:  # 仅第一次打印详细错误
                                            traceback.print_exc()
                                        continue
                                    
                                    # 按市值排序
                                    stock_holdings.sort(key=lambda x: x['market_value'], reverse=True)
                                    
                                    # 显示日期和账户信息
                                    print(f"\n📅 {date_str}")
                                    print(f"  账户总值: ¥{account_value:,.2f} | 现金余额: ¥{cash:,.2f} | 持仓股票: {len(stock_holdings)} 只")
                                    
                                    # 显示交易信息（如果有）
                                    if trade_info is not None:
                                        deal_amount = float(trade_info.get('deal_amount', 0)) if 'deal_amount' in trade_info else 0
                                        trade_value = float(trade_info.get('value', 0)) if 'value' in trade_info else 0
                                        trade_count = float(trade_info.get('count', 0)) if 'count' in trade_info else 0
                                        if deal_amount > 0 or trade_value > 0:
                                            print(f"  当日交易: 成交金额 ¥{deal_amount:,.2f} | 交易市值 ¥{trade_value:,.2f} | 交易股票数 {trade_count:.0f} 只")
                                    
                                    if stock_holdings:
                                        # 计算总市值
                                        total_stock_value = sum(s['market_value'] for s in stock_holdings)
                                        
                                        print(f"\n  {'序号':<6} {'股票代码':<12} {'股票名称':<20} {'持仓数量(股)':<18} {'当前价格(元)':<14} {'市值(元)':<20} {'权重':<10}")
                                        print("  " + "-" * 110)
                                        
                                        for i, stock in enumerate(stock_holdings, 1):  # 显示所有持仓
                                            stock_name = stock_name_map.get(stock['code'], format_stock_code(stock['code']))
                                            print(f"  {i:<6} {format_stock_code(stock['code']):<12} {stock_name:<20} "
                                                  f"{stock['amount']:>18,.0f} {stock['price']:>14,.2f} "
                                                  f"¥{stock['market_value']:>18,.2f} {stock['weight']:>9.2%}")
                                        
                                        # 显示汇总信息
                                        print(f"\n  📊 持仓汇总:")
                                        print(f"    股票总市值: ¥{total_stock_value:,.2f}")
                                        print(f"    现金余额: ¥{cash:,.2f}")
                                        print(f"    账户总值: ¥{account_value:,.2f}")
                                        if account_value > 0:
                                            print(f"    股票占比: {(total_stock_value/account_value*100):.2f}%")
                                            print(f"    现金占比: {(cash/account_value*100):.2f}%")
                                    else:
                                        print("  ⚠️ 当日无持仓")
                                    
                                    print("-" * 120)
    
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
                init_account = float(first_row['account'])
                final_account = float(last_row['account'])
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
                total_cost = float(last_row['total_cost'])
                total_turnover = float(last_row['total_turnover'])
                print(f"\n交易成本统计:")
                print(f"  累计交易额: ¥{total_turnover:,.2f}")
                print(f"  累计交易成本: ¥{total_cost:,.2f}")
                print(f"  成本占比: {total_cost / init_account:.2%}")
                
                # 最终持仓情况
                final_cash = float(last_row['cash'])
                final_value = float(last_row['value'])
                print(f"\n最终持仓:")
                print(f"  股票市值: ¥{final_value:,.2f} ({final_value / final_account:.2%})")
                print(f"  现金余额: ¥{final_cash:,.2f} ({final_cash / final_account:.2%})")
                
                # 显示详细持仓股票列表（从 positions_dict 中提取）
                if isinstance(positions_dict, dict):
                    # 获取最后一天的持仓
                    dates = sorted([d for d in positions_dict.keys() if isinstance(d, pd.Timestamp)])
                    if dates:
                        last_date = dates[-1]
                        last_pos_data = positions_dict[last_date]
                        
                        if isinstance(last_pos_data, dict) and 'position' in last_pos_data:
                            last_pos = last_pos_data['position']
                            
                            # 提取股票持仓
                            stock_holdings = []
                            for key, value in last_pos.items():
                                if key in ['cash', 'now_account_value', 'init_cash', '_settle_type']:
                                    continue
                                if isinstance(value, dict) and 'amount' in value:
                                    stock_code = key
                                    amount = float(value.get('amount', 0))
                                    price = float(value.get('price', 0))
                                    weight = float(value.get('weight', 0))
                                    count_day = int(value.get('count_day', 0))
                                    market_value = amount * price
                                    
                                    stock_holdings.append({
                                        'code': stock_code,
                                        'amount': amount,
                                        'price': price,
                                        'weight': weight,
                                        'market_value': market_value,
                                        'hold_days': count_day
                                    })
                            
                            if stock_holdings:
                                # 按市值排序
                                stock_holdings.sort(key=lambda x: x['market_value'], reverse=True)
                                
                                print(f"\n📋 持仓股票明细（共 {len(stock_holdings)} 只）:")
                                print(f"{'序号':<6} {'股票代码':<12} {'股票名称':<20} {'持仓数量':<18} {'当前价格':<12} {'市值':<20} {'权重':<10} {'持有天数':<10}")
                                print("-" * 110)
                                for i, stock in enumerate(stock_holdings[:20], 1):  # 显示前20只
                                    stock_name = stock_name_map.get(stock['code'], format_stock_code(stock['code']))
                                    print(f"{i:<6} {format_stock_code(stock['code']):<12} {stock_name:<20} {stock['amount']:>18,.0f} "
                                          f"{stock['price']:>12,.2f} ¥{stock['market_value']:>18,.2f} "
                                          f"{stock['weight']:>9.2%} {stock['hold_days']:>10}")
                                
                                if len(stock_holdings) > 20:
                                    print(f"\n  ... 还有 {len(stock_holdings) - 20} 只股票未显示")
            
            # 基准对比
            if isinstance(portfolio_df, pd.DataFrame) and 'bench' in portfolio_df.columns:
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
