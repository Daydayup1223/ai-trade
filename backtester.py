"""
回测模块
负责策略回测和结果分析
"""

from qlib.utils import init_instance_by_config
from qlib.backtest import backtest
from config import (
    STRATEGY_CONFIG,
    BACKTEST_CONFIG,
    EXECUTOR_CONFIG,
)
from utils import setup_pandas_display, format_stock_code, get_stock_name_map
import pandas as pd


def run_backtest(predictions, strategy_config=None, backtest_config=None, executor_config=None):
    """
    运行回测
    
    Args:
        predictions: 预测结果 DataFrame
        strategy_config: 策略配置，默认使用配置文件中的配置
        backtest_config: 回测配置，默认使用配置文件中的配置
        executor_config: Executor 配置，默认使用配置文件中的配置
    
    Returns:
        portfolio_metric: 组合指标
        indicator: 回测指标
    """
    if strategy_config is None:
        strategy_config = STRATEGY_CONFIG.copy()
        strategy_config['kwargs']['signal'] = predictions
    
    if backtest_config is None:
        backtest_config = BACKTEST_CONFIG
    
    if executor_config is None:
        executor_config = EXECUTOR_CONFIG
    
    print("\n执行回测策略...")
    
    # 创建策略
    strategy = init_instance_by_config(strategy_config)
    
    # 运行回测
    portfolio_metric, indicator = backtest(
        start_time=backtest_config["start_time"],
        end_time=backtest_config["end_time"],
        strategy=strategy,
        executor=executor_config,
        benchmark=backtest_config["benchmark"],
        account=backtest_config["account"],
        exchange_kwargs=backtest_config["exchange_kwargs"]
    )
    
    print("✅ 回测完成！")
    
    return portfolio_metric, indicator


def analyze_backtest_results(portfolio_metric, indicator):
    """
    分析回测结果并输出报告
    
    Args:
        portfolio_metric: 组合指标
        indicator: 回测指标
    
    Returns:
        analysis_results: 分析结果字典
    """
    setup_pandas_display()
    stock_name_map = get_stock_name_map()
    
    print("\n" + "="*60)
    print("📊 回测结果汇总")
    print("="*60)
    
    analysis_results = {}
    
    # 分析指标
    if '1day' in indicator:
        day_data = indicator['1day']
        
        if isinstance(day_data, tuple) and len(day_data) == 2:
            trade_df, indicator_obj = day_data
            
            # 显示汇总指标
            print("\n📈 策略表现指标:")
            try:
                if hasattr(indicator_obj, 'analysis'):
                    metrics = indicator_obj.analysis()
                    analysis_results['metrics'] = metrics
                    for key, value in metrics.items():
                        if isinstance(value, (int, float)) and not pd.isna(value):
                            if 'return' in str(key).lower() or 'drawdown' in str(key).lower():
                                print(f"  {key}: {value:.2%}")
                            else:
                                print(f"  {key}: {value:,.4f}")
            except Exception as e:
                print(f"  解析指标时出错: {e}")
            
            # 显示交易统计
            print(f"\n📊 交易统计:")
            print(f"  交易天数: {len(trade_df)}")
            if not trade_df.empty:
                print(f"  交易开始: {trade_df.index[0]}")
                print(f"  交易结束: {trade_df.index[-1]}")
    
    # 分析持仓信息
    if isinstance(portfolio_metric, dict) and '1day' in portfolio_metric:
        day_portfolio_data = portfolio_metric['1day']
        
        if isinstance(day_portfolio_data, tuple) and len(day_portfolio_data) == 2:
            portfolio_df, positions_dict = day_portfolio_data
            
            if isinstance(portfolio_df, pd.DataFrame) and not portfolio_df.empty:
                # 计算性能指标
                first_row = portfolio_df.iloc[0]
                last_row = portfolio_df.iloc[-1]
                
                init_account = float(first_row['account'])
                final_account = float(last_row['account'])
                total_return = (final_account / init_account - 1)
                
                cumulative_return = (portfolio_df['return'] + 1).prod() - 1
                cumulative_returns = (portfolio_df['return'] + 1).cumprod()
                running_max = cumulative_returns.cummax()
                drawdown = (cumulative_returns - running_max) / running_max
                max_drawdown = drawdown.min()
                
                trading_days = len(portfolio_df)
                years = trading_days / 242
                annualized_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0
                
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
                
                analysis_results['performance'] = {
                    'init_account': init_account,
                    'final_account': final_account,
                    'total_return': total_return,
                    'annualized_return': annualized_return,
                    'max_drawdown': max_drawdown,
                    'sharpe_ratio': sharpe_ratio,
                }
                
                # 显示最近5天持仓信息
                _display_recent_positions(positions_dict, trade_df, stock_name_map)
    
    return analysis_results


def _display_recent_positions(positions_dict, trade_df, stock_name_map, days=5):
    """显示最近几天的持仓信息（内部函数）"""
    if not isinstance(positions_dict, dict):
        return
    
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
    
    if len(dates) < 1:
        return
    
    recent_dates = dates[-days:] if len(dates) >= days else dates
    
    print(f"\n📋 最近{days}天持仓信息:")
    print("=" * 120)
    
    for date in recent_dates:
        date_data = positions_dict.get(date)
        if date_data is None:
            continue
        
        date_str = date.strftime('%Y-%m-%d') if isinstance(date, pd.Timestamp) else str(date)
        trade_info = None
        if date in trade_df.index:
            trade_info = trade_df.loc[date]
        elif pd.Timestamp(date_str) in trade_df.index:
            trade_info = trade_df.loc[pd.Timestamp(date_str)]
        
        stock_holdings = []
        cash = 0
        account_value = 0
        
        try:
            # 获取现金
            if hasattr(date_data, 'get_cash'):
                cash = float(date_data.get_cash())
            elif hasattr(date_data, 'cash'):
                cash = float(date_data.cash)
            
            # 获取持仓股票列表
            stock_list = []
            if hasattr(date_data, 'get_stock_list'):
                stock_list = date_data.get_stock_list()
            elif hasattr(date_data, 'get_stock_amount_dict'):
                stock_dict = date_data.get_stock_amount_dict()
                if isinstance(stock_dict, dict):
                    stock_list = [code for code, amount in stock_dict.items() if amount > 0]
            
            # 获取每只股票的持仓信息
            for stock_code in stock_list:
                amount = 0
                if hasattr(date_data, 'get_stock_amount'):
                    try:
                        amount = float(date_data.get_stock_amount(stock_code))
                    except:
                        pass
                
                if amount > 0:
                    price = 0
                    if hasattr(date_data, 'get_stock_price'):
                        try:
                            price = float(date_data.get_stock_price(stock_code))
                        except:
                            pass
                    
                    if price == 0:
                        try:
                            from qlib.data import D
                            price_df = D.features([stock_code], ['$close'], start_time=date_str, end_time=date_str, freq='day')
                            if not price_df.empty:
                                if stock_code in price_df.index:
                                    price = float(price_df.loc[stock_code, '$close'])
                                elif len(price_df) > 0:
                                    price = float(price_df.iloc[0, 0])
                        except:
                            pass
                    
                    weight = 0
                    if hasattr(date_data, 'get_stock_weight'):
                        try:
                            weight = float(date_data.get_stock_weight(stock_code))
                        except:
                            pass
                    
                    market_value = amount * price if price > 0 else 0
                    
                    stock_holdings.append({
                        'code': stock_code,
                        'amount': amount,
                        'price': price,
                        'weight': weight,
                        'market_value': market_value
                    })
            
            # 计算账户总值
            if hasattr(date_data, 'calculate_value'):
                try:
                    account_value = float(date_data.calculate_value())
                except:
                    account_value = 0
            
            if account_value == 0:
                total_stock_value = sum(s['market_value'] for s in stock_holdings)
                account_value = cash + total_stock_value
            
            if account_value > 0:
                for stock in stock_holdings:
                    if stock['weight'] == 0:
                        stock['weight'] = (stock['market_value'] / account_value)
        
        except Exception as e:
            continue
        
        # 按市值排序
        stock_holdings.sort(key=lambda x: x['market_value'], reverse=True)
        
        # 显示信息
        print(f"\n📅 {date_str}")
        print(f"  账户总值: ¥{account_value:,.2f} | 现金余额: ¥{cash:,.2f} | 持仓股票: {len(stock_holdings)} 只")
        
        if trade_info is not None:
            deal_amount = float(trade_info.get('deal_amount', 0)) if 'deal_amount' in trade_info else 0
            trade_value = float(trade_info.get('value', 0)) if 'value' in trade_info else 0
            trade_count = float(trade_info.get('count', 0)) if 'count' in trade_info else 0
            if deal_amount > 0 or trade_value > 0:
                print(f"  当日交易: 成交金额 ¥{deal_amount:,.2f} | 交易市值 ¥{trade_value:,.2f} | 交易股票数 {trade_count:.0f} 只")
        
        if stock_holdings:
            total_stock_value = sum(s['market_value'] for s in stock_holdings)
            
            print(f"\n  {'序号':<6} {'股票代码':<12} {'股票名称':<20} {'持仓数量(股)':<18} {'当前价格(元)':<14} {'市值(元)':<20} {'权重':<10}")
            print("  " + "-" * 110)
            
            for i, stock in enumerate(stock_holdings, 1):
                stock_name = stock_name_map.get(stock['code'], format_stock_code(stock['code']))
                print(f"  {i:<6} {format_stock_code(stock['code']):<12} {stock_name:<20} "
                      f"{stock['amount']:>18,.0f} {stock['price']:>14,.2f} "
                      f"¥{stock['market_value']:>18,.2f} {stock['weight']:>9.2%}")
            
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

