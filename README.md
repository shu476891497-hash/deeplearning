# 🏆 TimesNet × MT5 — 现货黄金三日价格预测系统

> **笔试作品** | 均线量化 · 量化交易研究员  
> 深度时间序列模型：清华大学龙明盛课题组 [THUML/Time-Series-Library](https://github.com/thuml/Time-Series-Library)  
> 交易终端：MetaTrader 5（MT5）

---

## 整体架构

```
Python (main.py)
  ├─ data_fetcher.py  ←── MT5 Python API 获取 XAUUSD 历史日线数据
  ├─ predictor.py     ←── TimesNet 在线训练 + 预测未来3天收盘价
  ├─ visualizer.py    ←── Matplotlib 暗色主题可视化（K线+预测线）
  └─ prediction.csv   ──► MT5 Files 目录
                              │
                        mql5/PredictionIndicator.mq5
                        读取 CSV，在 MT5 图表上绘制预测趋势
```

---

## 快速开始

### 1. 安装 Python 依赖

```bash
pip install -r requirements.txt
```

### 2. 克隆 THUML 工具箱（已包含在项目内）

如果 `Time-Series-Library/` 文件夹已存在则跳过：

```bash
git clone https://github.com/thuml/Time-Series-Library.git
```

### 3. 运行预测（无 MT5，离线模拟模式）

```bash
python main.py --offline
```

### 4. 运行预测（MT5 已开启，实盘/模拟盘数据）

```bash
python main.py                      # 默认 XAUUSD 黄金
python main.py --symbol XAUUSD --bars 500
```

预期输出：
- ✅ 控制台打印三日预测价格表格  
- ✅ 弹出 Matplotlib 暗色主题预测图  
- ✅ 生成 `prediction.csv` 写入 MT5 Files 目录  
- ✅ 生成 `prediction_XAUUSD.png` 预测图快照  

---

## MT5 指标安装（在图表上显示预测线）

1. 打开 MT5 → `工具` → `打开数据文件夹`  
2. 进入 `MQL5/Indicators/`，将 `mql5/PredictionIndicator.mq5` 复制进去  
3. 打开 MetaEditor（F4），双击文件 → 按 **F7 编译**  
4. 回到 MT5，导航器侧栏 → 自定义指标 → 双击 `PredictionIndicator`  
5. 指标自动读取 `prediction.csv`，在图表右侧绘制：
   - 🔵 蓝色虚线趋势线（连接当前价格与三个预测点）
   - 🟡 金色标签（预测价格 + 涨跌幅）
   - 🟢/🔴 上涨/下跌箭头
   - 半透明预测区域框 + "THUML TimesNet 三日预测"字样

> 💡 双击图表可手动刷新；每60秒自动刷新一次（方便Python重跑后同步）

---

## 模型说明

| 项目 | 内容 |
|------|------|
| **模型** | TimesNet（ICLR 2023） |
| **来源** | THUML/Time-Series-Library（清华大学龙明盛课题组） |
| **核心思想** | 将 1D 时序数据通过 FFT 变换为 2D 张量，用 Inception 卷积提取多周期时序特征 |
| **训练方式** | 滚动窗口在线自适应训练（无需预训练权重） |
| **输入** | 最近 96 根日线收盘价 |
| **输出** | 未来 3 天收盘价预测 |
| **数据源** | MetaTrader 5 Python API (`XAUUSD D1`) |

---

## 命令行参数

```
python main.py [--symbol SYMBOL] [--bars N] [--seq-len N]
               [--epochs N] [--offline] [--no-show]

  --symbol    品种名（默认: XAUUSD）
  --bars      历史K线数量（默认: 500）
  --seq-len   TimesNet 输入窗口长度（默认: 96）
  --epochs    快速训练轮数（默认: 30）
  --offline   离线模式（使用模拟数据，不需要 MT5）
  --no-show   不弹出 Matplotlib 窗口（仅保存图片）
```

---

## 项目结构

```
笔试题目/
├── main.py                      # 主程序入口
├── data_fetcher.py              # MT5 数据获取 + 离线Mock
├── predictor.py                 # TimesNet 训练 + 推理
├── visualizer.py                # Matplotlib 暗色主题可视化
├── requirements.txt             # Python 依赖
├── Time-Series-Library/         # THUML 官方工具箱（git clone）
└── mql5/
    └── PredictionIndicator.mq5  # MT5 自定义指标
```
