"""
main.py
-------
主程序入口：串联 MT5 数据获取 → TimesNet 预测 → MT5 文件写入 → Python 可视化。

用法:
    python main.py                     # 使用默认参数（EURUSD, 500根K线）
    python main.py --symbol XAUUSD     # 指定品种
    python main.py --offline           # 离线模式（不需要 MT5）
"""

import os
import sys
import argparse
import logging
import pandas as pd

# ── 日志配置 ────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


def parse_args():
    parser = argparse.ArgumentParser(
        description="THUML TimesNet + MT5 三日价格预测系统"
    )
    parser.add_argument("--symbol",   type=str, default="XAUUSD",
                        help="MT5 交易品种，例如 EURUSD, XAUUSD（默认: EURUSD）")
    parser.add_argument("--bars",     type=int, default=500,
                        help="拉取的历史 K 线数量（默认: 500）")
    parser.add_argument("--seq-len",  type=int, default=96,
                        help="TimesNet 输入序列长度（默认: 96）")
    parser.add_argument("--pred-len", type=int, default=3,
                        help="预测步数，固定为3天（默认: 3）")
    parser.add_argument("--epochs",   type=int, default=30,
                        help="模型快速训练轮数（默认: 30）")
    parser.add_argument("--offline",  action="store_true",
                        help="离线模式：使用模拟数据，无需MT5")
    parser.add_argument("--no-show",  action="store_true",
                        help="不弹出 Matplotlib 窗口（仅保存图片）")
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "=" * 58)
    print("   🚀  THUML TimesNet × MT5  未来三日价格预测系统")
    print("   清华大学龙明盛课题组深度时间序列工具箱")
    print("=" * 58)
    print(f"   品种   : {args.symbol}")
    print(f"   K线数量: {args.bars}")
    print(f"   输入长度: {args.seq_len}")
    print(f"   预测天数: {args.pred_len}")
    print(f"   离线模式: {'是' if args.offline else '否'}")
    print("=" * 58 + "\n")

    # ── 步骤 1：获取数据 ─────────────────────────────────────
    from data_fetcher import get_mt5_data, get_mt5_files_path, _generate_mock_data
    logger.info("步骤 1/4  —  获取历史 OHLCV 数据...")

    if args.offline:
        df = _generate_mock_data(args.symbol, args.bars)
    else:
        df = get_mt5_data(symbol=args.symbol, n_bars=args.bars)

    logger.info(f"数据区间: {df.index[0].strftime('%Y-%m-%d')} → {df.index[-1].strftime('%Y-%m-%d')}，共 {len(df)} 根")

    # ── 步骤 2：TimesNet 训练 + 预测 ─────────────────────────
    from predictor import TimeSeriesPredictor, TimesNetConfig
    logger.info("步骤 2/4  —  TimesNet 快速适应训练 + 推理...")

    cfg = TimesNetConfig(
        seq_len  = min(args.seq_len, len(df) - args.pred_len - 10),
        pred_len = args.pred_len,
    )
    predictor = TimeSeriesPredictor(cfg)
    predictor.fit(df, epochs=args.epochs)
    future_dates, pred_prices = predictor.predict(df)

    # ── 步骤 3：写入 CSV 供 MQL5 读取 ───────────────────────
    logger.info("步骤 3/4  —  写入预测 CSV 到 MT5 Files 目录...")
    if args.offline:
        mt5_files_dir = os.path.dirname(__file__)
    else:
        mt5_files_dir = get_mt5_files_path()

    csv_path = os.path.join(mt5_files_dir, "prediction.csv")
    result_df = predictor.save_prediction_csv(
        future_dates, pred_prices,
        current_close=df["close"].iloc[-1],
        output_path=csv_path
    )

    # ── 步骤 4：Python 可视化 ────────────────────────────────
    logger.info("步骤 4/4  —  生成预测图表...")
    from visualizer import plot_prediction, print_prediction_table

    print_prediction_table(df, future_dates, pred_prices, symbol=args.symbol)

    img_path = os.path.join(os.path.dirname(__file__), f"prediction_{args.symbol}.png")
    plot_prediction(
        df=df,
        future_dates=future_dates,
        pred_prices=pred_prices,
        symbol=args.symbol,
        save_path=img_path,
        show=not args.no_show,
    )

    # ── 完成摘要 ─────────────────────────────────────────────
    print("\n" + "=" * 58)
    print("   ✅  全流程执行完毕！")
    print(f"   📄  预测 CSV  : {csv_path}")
    print(f"   🖼️  预测图表  : {img_path}")
    print()
    print("   📌  MT5 可视化操作步骤：")
    print("      1. 将 mql5/PredictionIndicator.mq5 复制到")
    print(f"         {mt5_files_dir.replace('MQL5\\Files','MQL5\\Indicators')}")
    print("      2. 在 MetaEditor 中打开并按 F7 编译")
    print("      3. 将指标拖拽到图表，即可看到三日预测线")
    print("=" * 58 + "\n")


if __name__ == "__main__":
    main()
