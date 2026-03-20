"""
data_fetcher.py
---------------
通过 MetaTrader5 Python API 获取历史 OHLCV 数据。
支持离线模式（使用模拟数据），方便在没有 MT5 环境时测试。
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


def get_mt5_data(symbol: str = "EURUSD", n_bars: int = 500, timeframe_str: str = "D1") -> pd.DataFrame:
    """
    连接 MT5，获取历史日线 OHLCV 数据。

    Args:
        symbol: 交易品种，例如 "EURUSD", "XAUUSD"
        n_bars: 获取的历史 K 线数量
        timeframe_str: 时间周期，目前支持 "D1"（日线）

    Returns:
        包含 open/high/low/close/volume 列的 DataFrame，索引为时间
    """
    try:
        import MetaTrader5 as mt5

        # 初始化 MT5
        if not mt5.initialize():
            logger.error(f"MT5 初始化失败: {mt5.last_error()}")
            raise ConnectionError(f"MT5 初始化失败: {mt5.last_error()}")

        logger.info(f"MT5 已连接：{mt5.terminal_info().name}")

        # 时间周期映射
        tf_map = {
            "M1":  mt5.TIMEFRAME_M1,
            "M5":  mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "H1":  mt5.TIMEFRAME_H1,
            "H4":  mt5.TIMEFRAME_H4,
            "D1":  mt5.TIMEFRAME_D1,
        }
        timeframe = tf_map.get(timeframe_str, mt5.TIMEFRAME_D1)

        # 获取 K 线数据
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, n_bars)
        if rates is None or len(rates) == 0:
            mt5.shutdown()
            raise ValueError(f"无法获取 {symbol} 的数据，请检查品种名称和 MT5 连接状态。")

        # 转换为 DataFrame
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        df = df.set_index("time")
        df = df.rename(columns={
            "open":  "open",
            "high":  "high",
            "low":   "low",
            "close": "close",
            "tick_volume": "volume",
        })
        df = df[["open", "high", "low", "close", "volume"]].copy()
        df = df.sort_index()

        logger.info(f"成功获取 {symbol} {len(df)} 条 {timeframe_str} 数据，最新时间: {df.index[-1]}")

        mt5.shutdown()
        return df

    except ImportError:
        logger.warning("MetaTrader5 包未安装，切换到离线模拟模式。")
        return _generate_mock_data(symbol, n_bars)
    except (ConnectionError, ValueError) as e:
        logger.warning(f"{e}\n切换到离线模拟模式。")
        return _generate_mock_data(symbol, n_bars)


def get_mt5_files_path() -> str:
    """
    获取 MT5 的 Files 目录路径（用于 Python 写入 CSV，MQL5 读取）。
    Returns:
        MT5 Files 目录的绝对路径字符串，找不到时返回当前目录
    """
    try:
        import MetaTrader5 as mt5
        if not mt5.initialize():
            return "."
        info = mt5.terminal_info()
        mt5.shutdown()
        if info:
            import os
            path = os.path.join(info.data_path, "MQL5", "Files")
            return path
    except Exception:
        pass
    return "."


def _generate_mock_data(symbol: str, n_bars: int) -> pd.DataFrame:
    """
    生成模拟 OHLCV 数据，用于离线测试。
    使用带随机游走的 GBM（几何布朗运动）模拟价格。
    """
    logger.info(f"生成 {symbol} 的模拟数据（{n_bars} 根 K 线）...")
    np.random.seed(42)

    # 根据品种设置初始价格
    price_init = {
        "EURUSD": 1.0850, "GBPUSD": 1.2650, "USDJPY": 150.00,
        "XAUUSD": 2300.0, "default": 1.0
    }
    init_price = price_init.get(symbol, price_init["default"])

    mu = 0.0001     # 日均收益率
    sigma = 0.008   # 日波动率（约 0.8%）

    dates = pd.bdate_range(end=datetime.now(), periods=n_bars, freq="B")
    closes = [init_price]
    for _ in range(n_bars - 1):
        ret = np.random.normal(mu, sigma)
        closes.append(closes[-1] * (1 + ret))
    closes = np.array(closes)

    # 生成 OHLC
    noise = np.abs(np.random.normal(0, sigma * 0.5, n_bars))
    highs  = closes * (1 + noise)
    lows   = closes * (1 - noise)
    opens  = np.roll(closes, 1)
    opens[0] = closes[0]
    volumes = np.random.randint(10000, 100000, n_bars).astype(float)

    df = pd.DataFrame({
        "open":   opens,
        "high":   highs,
        "low":    lows,
        "close":  closes,
        "volume": volumes,
    }, index=dates)
    df.index.name = "time"
    return df
