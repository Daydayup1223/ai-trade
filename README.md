# AI Trade - 量化投资系统

基于 Qlib 的模块化量化投资系统，支持模型训练、保存、加载、预测和回测。

## 项目结构

```
ai-trade/
├── config.py              # 配置文件（模型、数据、回测参数）
├── data_loader.py         # 数据加载模块
├── model_trainer.py       # 模型训练模块
├── model_saver.py         # 模型保存模块
├── model_loader.py        # 模型加载模块
├── model_predictor.py     # 模型预测模块
├── backtester.py          # 回测模块
├── utils.py               # 工具函数模块
├── main.py                # 主入口文件
├── data.py                # 原始脚本（保留作为参考）
└── README.md              # 本文件
```

## 功能模块

### 1. 数据加载 (`data_loader.py`)
- `init_qlib()`: 初始化 Qlib
- `download_data()`: 下载数据
- `prepare_dataset()`: 准备数据集
- `init_and_prepare_data()`: 一站式初始化

### 2. 模型训练 (`model_trainer.py`)
- `create_model()`: 创建模型实例
- `train_model()`: 训练模型
- `train_model_from_config()`: 从配置训练模型

### 3. 模型保存 (`model_saver.py`)
- `save_model()`: 保存模型
- `save_model_with_metadata()`: 保存模型和元数据

### 4. 模型加载 (`model_loader.py`)
- `load_model()`: 加载模型
- `load_model_with_metadata()`: 加载模型和元数据

### 5. 模型预测 (`model_predictor.py`)
- `predict()`: 使用模型进行预测
- `predict_with_model_path()`: 从路径加载并预测

### 6. 回测 (`backtester.py`)
- `run_backtest()`: 运行回测
- `analyze_backtest_results()`: 分析回测结果

### 7. 工具函数 (`utils.py`)
- `setup_pandas_display()`: 设置 pandas 显示选项
- `format_stock_code()`: 格式化股票代码
- `get_stock_name_map()`: 获取股票名称映射

## 使用方法

### 1. 完整流程（训练 + 预测 + 回测）

```bash
python main.py --mode full
```

### 2. 仅训练模型

```bash
python main.py --mode train
```

### 3. 加载模型并预测

```bash
python main.py --mode predict --model-path ./models/lgb_model.pkl
```

### 4. 回测（需要先有预测结果）

```bash
python main.py --mode backtest --model-path ./models/lgb_model.pkl
```

## 编程式使用

### 训练模型

```python
from data_loader import init_and_prepare_data
from model_trainer import train_model
from model_saver import save_model_with_metadata

# 初始化数据
dataset = init_and_prepare_data()

# 训练模型
model, dataset = train_model()

# 保存模型
save_model_with_metadata(model)
```

### 加载模型并预测

```python
from model_loader import load_model
from model_predictor import predict

# 加载模型
model = load_model()

# 进行预测
predictions = predict(model)
```

### 回测

```python
from backtester import run_backtest, analyze_backtest_results

# 运行回测
portfolio_metric, indicator = run_backtest(predictions)

# 分析结果
results = analyze_backtest_results(portfolio_metric, indicator)
```

## 配置说明

所有配置都在 `config.py` 文件中，包括：

- **数据配置**: 数据时间范围、市场等
- **模型配置**: LightGBM 模型参数
- **回测配置**: 回测时间、初始资金、交易成本等
- **策略配置**: TopkDropoutStrategy 参数

## 模型保存位置

默认保存在 `./models/` 目录下：
- `lgb_model.pkl`: 模型文件
- `lgb_model_metadata.json`: 元数据文件

## 注意事项

1. 首次运行需要下载数据，可能需要一些时间
2. 模型训练可能需要几分钟到几十分钟，取决于数据量
3. 确保有足够的磁盘空间存储数据和模型
4. 建议在训练前检查 `config.py` 中的配置参数

## 依赖

- qlib
- pandas
- numpy
- lightgbm
- joblib

## 许可证

MIT License

