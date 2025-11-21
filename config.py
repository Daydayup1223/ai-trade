"""
配置文件
定义模型训练、预测、回测等相关的配置参数
"""

# Qlib 配置
QLIB_PROVIDER_URI = "~/.qlib/qlib_data/cn_data"
QLIB_REGION = "cn"  # 使用 REG_CN

# 市场配置
MARKET = "csi300"
BENCHMARK = "SH000300"

# 数据配置
DATA_CONFIG = {
    "start_time": "2008-01-01",
    "end_time": "2020-08-01",
    "fit_start_time": "2008-01-01",
    "fit_end_time": "2014-12-31",
    "instruments": MARKET,
}

# 数据集分段配置
DATASET_SEGMENTS = {
    "train": ("2008-01-01", "2014-12-31"),
    "valid": ("2015-01-01", "2016-12-31"),
    "test": ("2017-01-01", "2020-08-01"),
}

# 模型配置
MODEL_CONFIG = {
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
}

# 数据集配置
DATASET_CONFIG = {
    "class": "DatasetH",
    "module_path": "qlib.data.dataset",
    "kwargs": {
        "handler": {
            "class": "Alpha158",
            "module_path": "qlib.contrib.data.handler",
            "kwargs": DATA_CONFIG,
        },
        "segments": DATASET_SEGMENTS,
    },
}

# 回测配置
BACKTEST_CONFIG = {
    "start_time": "2020-01-01",
    "end_time": "2020-08-01",
    "account": 100000000,  # 1亿初始资金
    "benchmark": BENCHMARK,
    "exchange_kwargs": {
        "freq": "day",
        "limit_threshold": 0.095,
        "deal_price": "close",
        "open_cost": 0.0005,
        "close_cost": 0.0015,
        "min_cost": 5,
    },
}

# 策略配置
STRATEGY_CONFIG = {
    "class": "TopkDropoutStrategy",
    "module_path": "qlib.contrib.strategy",
    "kwargs": {
        "topk": 50,
        "n_drop": 5,
    },
}

# Executor 配置
EXECUTOR_CONFIG = {
    "class": "SimulatorExecutor",
    "module_path": "qlib.backtest.executor",
    "kwargs": {
        "time_per_step": "day",
        "generate_portfolio_metrics": True,
    },
}

# 模型保存路径
MODEL_SAVE_DIR = "./models"
MODEL_SAVE_NAME = "lgb_model"

