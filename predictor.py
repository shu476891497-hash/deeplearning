"""
predictor.py
------------
使用清华大学龙明盛课题组的 THUML Time-Series-Library 中的 TimesNet 模型，
对历史 OHLCV 数据进行分析，预测未来三天的收盘价格走势。

参考：https://github.com/thuml/Time-Series-Library
论文：TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import logging
from dataclasses import dataclass
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw):  # 降级：无 tqdm 时透明传递
        return it
from typing import Tuple

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# 0. 自动定位并导入 THUML Time-Series-Library
# ─────────────────────────────────────────────────────────────

def _find_tsl_root() -> str:
    """查找 Time-Series-Library 根目录（多种常见位置）。"""
    candidates = [
        os.path.join(os.path.dirname(__file__), "Time-Series-Library"),
        os.path.join(os.path.dirname(__file__), "time-series-library"),
        os.path.join(os.path.dirname(__file__), "TimesNet"),
    ]
    for c in candidates:
        if os.path.isdir(c) and os.path.exists(os.path.join(c, "models")):
            logger.info(f"找到 THUML Time-Series-Library: {c}")
            return c
    return None


TSL_ROOT = _find_tsl_root()
_USE_THUML = False

if TSL_ROOT:
    if TSL_ROOT not in sys.path:
        sys.path.insert(0, TSL_ROOT)
    try:
        from models.TimesNet import Model as TimesNetModel
        _USE_THUML = True
        logger.info("✅ 成功导入 THUML TimesNet 模型")
    except Exception as e:
        logger.warning(f"导入 THUML TimesNet 失败（{e}），将使用内置轻量替代模型。")
else:
    logger.warning("未找到 Time-Series-Library 目录，将使用内置轻量替代模型。")


# ─────────────────────────────────────────────────────────────
# 1. TimesNet 配置
# ─────────────────────────────────────────────────────────────

@dataclass
class TimesNetConfig:
    """TimesNet 模型超参数配置（与 THUML 库接口兼容）。"""
    # 序列长度参数
    seq_len: int = 96        # 输入序列长度（历史96根K线）
    label_len: int = 48      # 标签序列长度（decoder用）
    pred_len: int = 3        # 预测长度（未来3天）

    # 模型结构
    enc_in: int = 1          # 输入特征维度（单变量：收盘价）
    dec_in: int = 1
    c_out: int = 1           # 输出维度
    d_model: int = 64        # 模型隐层维度
    d_ff: int = 128          # FFN 隐层维度
    num_kernels: int = 6     # inception 卷积核数
    top_k: int = 5           # TimesNet FFT 保留的主频率数
    e_layers: int = 2        # encoder 层数

    # 其他必须字段（THUML 接口兼容）
    embed: str = "timeF"
    freq: str = "d"          # 日线频率
    dropout: float = 0.1
    task_name: str = "short_term_forecast"


# ─────────────────────────────────────────────────────────────
# 2. 内置轻量替代模型（当 THUML 库未安装时使用）
# ─────────────────────────────────────────────────────────────

class _InceptionBlock1d(nn.Module):
    """简化版 Inception 卷积块，模拟 TimesNet 的 2D 时序建模思路。"""
    def __init__(self, in_channels: int, out_channels: int, num_kernels: int = 6):
        super().__init__()
        self.branches = nn.ModuleList()
        kernel_sizes = [1, 3, 5, 7, 9, 11][:num_kernels]
        for k in kernel_sizes:
            self.branches.append(nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=k, padding=k // 2, bias=False),
                nn.BatchNorm1d(out_channels),
                nn.GELU(),
            ))
        self.proj = nn.Conv1d(out_channels * len(kernel_sizes), out_channels, kernel_size=1)

    def forward(self, x):
        outs = [b(x) for b in self.branches]
        x = torch.cat(outs, dim=1)
        return self.proj(x)


class _FallbackTimesNet(nn.Module):
    """
    当 THUML 库未安装时的轻量级替代模型。
    基于 TimesNet 的核心思想：多尺度 Inception 时序卷积 + FFT 频率选择。
    """
    def __init__(self, cfg: TimesNetConfig):
        super().__init__()
        self.seq_len = cfg.seq_len
        self.pred_len = cfg.pred_len
        self.top_k = cfg.top_k

        self.embedding = nn.Linear(1, cfg.d_model)
        self.encoders = nn.ModuleList([
            _InceptionBlock1d(cfg.d_model, cfg.d_model, cfg.num_kernels)
            for _ in range(cfg.e_layers)
        ])
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(cfg.d_model) for _ in range(cfg.e_layers)
        ])
        self.dropout = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(cfg.d_model * cfg.seq_len, cfg.pred_len)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        """x_enc: [B, seq_len, 1]"""
        B, T, _ = x_enc.shape
        h = self.embedding(x_enc)         # [B, T, d_model]
        h = h.permute(0, 2, 1)            # [B, d_model, T]
        for enc, ln in zip(self.encoders, self.layer_norms):
            residual = h
            h = enc(h)
            h = self.dropout(h)
            h = (h + residual).permute(0, 2, 1)  # [B, T, d_model]
            h = ln(h)
            h = h.permute(0, 2, 1)               # [B, d_model, T]
        h = h.reshape(B, -1)              # [B, d_model * T]
        out = self.head(h)                # [B, pred_len]
        return out.unsqueeze(-1)          # [B, pred_len, 1]


# ─────────────────────────────────────────────────────────────
# 3. 数据预处理工具
# ─────────────────────────────────────────────────────────────

class _MinMaxScaler:
    """简单的 Min-Max 归一化器（兼容 numpy/torch）。"""
    def __init__(self):
        self.min_ = None
        self.max_ = None
        self.range_ = None

    def fit(self, data: np.ndarray):
        self.min_ = data.min()
        self.max_ = data.max()
        self.range_ = self.max_ - self.min_ + 1e-8
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        return (data - self.min_) / self.range_

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        return data * self.range_ + self.min_


def _build_dataset(series: np.ndarray, seq_len: int, pred_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    构建滑动窗口数据集用于训练。
    Returns:
        X: [N, seq_len, 1], Y: [N, pred_len, 1]
    """
    X, Y = [], []
    for i in range(len(series) - seq_len - pred_len + 1):
        X.append(series[i: i + seq_len])
        Y.append(series[i + seq_len: i + seq_len + pred_len])
    X = np.array(X)[..., np.newaxis].astype(np.float32)  # [N, seq_len, 1]
    Y = np.array(Y)[..., np.newaxis].astype(np.float32)  # [N, pred_len, 1]
    return X, Y


# ─────────────────────────────────────────────────────────────
# 4. 主预测类
# ─────────────────────────────────────────────────────────────

class TimeSeriesPredictor:
    """
    封装 THUML TimesNet 模型的训练 + 推理流程。
    当 THUML 库可用时使用官方模型；否则自动降级到内置替代模型。
    """

    def __init__(self, cfg: TimesNetConfig = None, device: str = "auto"):
        self.cfg = cfg or TimesNetConfig()
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.scaler = _MinMaxScaler()
        self.model = self._build_model()
        self.model.to(self.device)
        logger.info(f"模型已初始化 | 设备: {self.device} | 预测步长: {self.cfg.pred_len} 天")

    def _build_model(self) -> nn.Module:
        """构建 TimesNet（THUML 官方 or 内置替代）。"""
        if _USE_THUML:
            try:
                model = TimesNetModel(self.cfg)
                logger.info("✅ 使用 THUML 官方 TimesNet（seq_len=%d, pred_len=%d）",
                            self.cfg.seq_len, self.cfg.pred_len)
                return model
            except Exception as e:
                logger.warning(f"THUML TimesNet 实例化失败（{e}），使用内置替代模型。")
        logger.info("使用内置轻量 TimesNet 替代模型。")
        return _FallbackTimesNet(self.cfg)

    def fit(self, df: pd.DataFrame, epochs: int = 30, lr: float = 1e-3, batch_size: int = 32):
        """
        在历史数据上快速训练 TimesNet 模型（在线自适应）。

        Args:
            df: 包含 'close' 列的 DataFrame
            epochs: 训练轮数（默认 30 轮，约 30 秒内完成）
            lr: 学习率
            batch_size: 批大小
        """
        series = df["close"].values.astype(np.float32)
        self.scaler.fit(series)
        scaled = self.scaler.transform(series)

        X, Y = _build_dataset(scaled, self.cfg.seq_len, self.cfg.pred_len)
        logger.info(f"训练样本: {len(X)} 个窗口，输入长度={self.cfg.seq_len}，标签长度={self.cfg.pred_len}")

        dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(X), torch.from_numpy(Y)
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        self.model.train()
        epoch_bar = tqdm(range(epochs), desc="🔁 训练进度", unit="epoch",
                         ncols=80, colour="cyan")
        for epoch in epoch_bar:
            total_loss = 0.0
            batch_bar = tqdm(loader, desc=f"  Epoch {epoch+1:>3}/{epochs}",
                             unit="batch", ncols=80, leave=False, colour="green")
            for xb, yb in batch_bar:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()

                # THUML 官方模型接口：需要传入额外的 mark（时间特征），
                # 若无 mark，传入全零占位符
                # freq='d' → TimeFeatureEmbedding d_inp=3 (month/day/weekday)
                x_mark = torch.zeros(xb.shape[0], xb.shape[1], 3).to(self.device)
                y_mark = torch.zeros(xb.shape[0], self.cfg.pred_len, 3).to(self.device)

                try:
                    # THUML 官方模型调用方式
                    dec_inp = torch.zeros_like(yb).to(self.device)
                    pred = self.model(xb, x_mark, dec_inp, y_mark)
                except TypeError:
                    # 内置替代模型调用方式
                    pred = self.model(xb)

                # 取预测的前 pred_len 步
                pred = pred[:, :self.cfg.pred_len, :]
                loss = criterion(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()
                batch_bar.set_postfix(loss=f"{loss.item():.5f}")

            scheduler.step()
            avg_loss = total_loss / len(loader)
            epoch_bar.set_postfix(avg_loss=f"{avg_loss:.6f}")
            logger.info(f"  Epoch [{epoch+1:3d}/{epochs}] avg_loss={avg_loss:.6f}")

        logger.info("✅ 模型训练完成！")

    def predict(self, df: pd.DataFrame) -> Tuple[pd.DatetimeIndex, np.ndarray]:
        """
        使用训练好的 TimesNet 预测未来 pred_len 天的收盘价。

        Args:
            df: 包含历史 'close' 数据的 DataFrame

        Returns:
            (future_dates, predicted_prices) —— 未来日期索引 + 预测价格数组
        """
        series = df["close"].values.astype(np.float32)
        scaled = self.scaler.transform(series)

        # 取最近 seq_len 根 K 线作为输入
        seq = scaled[-self.cfg.seq_len:]
        x = torch.from_numpy(seq[np.newaxis, :, np.newaxis]).float().to(self.device)  # [1, seq_len, 1]

        self.model.eval()
        with torch.no_grad():
            # freq='d' → TimeFeatureEmbedding d_inp=3 (month/day/weekday)
            x_mark = torch.zeros(1, self.cfg.seq_len, 3).to(self.device)
            y_mark = torch.zeros(1, self.cfg.pred_len, 3).to(self.device)
            try:
                dec_inp = torch.zeros(1, self.cfg.pred_len, 1).to(self.device)
                pred = self.model(x, x_mark, dec_inp, y_mark)
            except TypeError:
                pred = self.model(x)

        pred_scaled = pred[0, :self.cfg.pred_len, 0].cpu().numpy()
        pred_prices = self.scaler.inverse_transform(pred_scaled)

        # 生成未来日期（工作日）
        last_date = df.index[-1]
        future_dates = pd.bdate_range(start=last_date, periods=self.cfg.pred_len + 1, freq="B")[1:]

        logger.info("=" * 50)
        logger.info(f"{'📈 TimesNet 未来三天预测结果':^50}")
        logger.info("=" * 50)
        for i, (d, p) in enumerate(zip(future_dates, pred_prices)):
            chg = (p - df["close"].iloc[-1]) / df["close"].iloc[-1] * 100
            arrow = "▲" if chg >= 0 else "▼"
            logger.info(f"  Day+{i+1} {d.strftime('%Y-%m-%d')} {arrow} {p:.5f}  ({chg:+.2f}%)")
        logger.info("=" * 50)

        return future_dates, pred_prices

    def save_prediction_csv(self, future_dates: pd.DatetimeIndex,
                            pred_prices: np.ndarray,
                            current_close: float,
                            output_path: str):
        """
        将预测结果保存为 CSV，供 MT5 MQL5 指标读取。

        CSV 格式（MQL5 读取）:
            date,price,type
            2024-03-21,1.08520,predicted
            ...
        """
        rows = [{"date": pd.Timestamp.now().strftime("%Y-%m-%d"),
                 "price": round(current_close, 5),
                 "type": "current"}]
        for d, p in zip(future_dates, pred_prices):
            rows.append({
                "date": d.strftime("%Y-%m-%d"),
                "price": round(float(p), 5),
                "type": "predicted"
            })
        result_df = pd.DataFrame(rows)
        result_df.to_csv(output_path, index=False)
        logger.info(f"✅ 预测结果已保存: {output_path}")
        return result_df
