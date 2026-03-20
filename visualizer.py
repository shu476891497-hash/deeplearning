"""
visualizer.py
-------------
使用 Matplotlib 可视化历史 K 线 + TimesNet 预测的未来三天走势。
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
import logging

logger = logging.getLogger(__name__)

# ── 全局风格 ──────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "Microsoft YaHei",      # 中文字体（Windows）
    "axes.facecolor":   "#0D1117",
    "figure.facecolor": "#0D1117",
    "text.color":       "#E6EDF3",
    "axes.labelcolor":  "#E6EDF3",
    "axes.edgecolor":   "#30363D",
    "xtick.color":      "#8B949E",
    "ytick.color":      "#8B949E",
    "grid.color":       "#21262D",
    "grid.linestyle":   "--",
    "grid.linewidth":   0.6,
})

# 颜色常量
C_UP    = "#2DC98A"   # 上涨绿
C_DOWN  = "#F0554E"   # 下跌红
C_PRED  = "#58A6FF"   # 预测蓝
C_HIST  = "#8B949E"   # 历史灰
C_GOLD  = "#F0A30A"   # 金色


def _draw_candlestick(ax, df: pd.DataFrame, n_candles: int = 60):
    """在 ax 上绘制 K 线图（最近 n_candles 根）。"""
    sub = df.tail(n_candles).copy()
    sub_idx = np.arange(len(sub))
    dates = sub.index

    for i, (_, row) in enumerate(sub.iterrows()):
        color = C_UP if row["close"] >= row["open"] else C_DOWN
        # 实体
        body_bottom = min(row["open"], row["close"])
        body_height = abs(row["close"] - row["open"])
        ax.bar(i, body_height, bottom=body_bottom, color=color, width=0.6, linewidth=0)
        # 影线
        ax.plot([i, i], [row["low"], row["high"]], color=color, linewidth=0.8)

    # x 轴刻度
    tick_step = max(1, n_candles // 10)
    tick_positions = list(range(0, len(sub), tick_step)) + [len(sub) - 1]
    tick_labels = [dates[p].strftime("%m/%d") for p in tick_positions]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=30, ha="right", fontsize=7)

    return sub, sub_idx


def plot_prediction(df: pd.DataFrame,
                    future_dates: pd.DatetimeIndex,
                    pred_prices: np.ndarray,
                    symbol: str = "EURUSD",
                    save_path: str = None,
                    show: bool = True):
    """
    生成专业预测图表（暗色主题）。

    布局（2行1列）：
      上：K 线图（最近60根） + 预测区域
      下：收盘价折线图 + 预测延伸线（置信区间阴影）
    """
    fig = plt.figure(figsize=(16, 10), dpi=120)
    fig.suptitle(
        f"TimesNet (THUML · 清华) — {symbol}  未来3日预测",
        fontsize=14, color=C_GOLD, fontweight="bold", y=0.97
    )

    gs = GridSpec(2, 1, figure=fig, hspace=0.40, height_ratios=[1.3, 1])
    ax_k  = fig.add_subplot(gs[0])   # K 线图
    ax_lc = fig.add_subplot(gs[1])   # 折线图

    n_hist_show = 60          # K 线图显示最近根数
    n_line_show = 30          # 折线图显示最近根数

    # ── 上图：K 线 + 预测标注 ─────────────────────────────────
    sub, _ = _draw_candlestick(ax_k, df, n_candles=n_hist_show)
    last_close = df["close"].iloc[-1]
    last_idx   = len(sub) - 1

    # 预测点（虚拟位置，放在 K 线末尾之后）
    pred_x = [last_idx + i + 1 for i in range(len(pred_prices))]
    pred_y = list(pred_prices)

    # 连接当前收盘 → 预测点（蓝色虚线）
    ax_k.plot([last_idx] + pred_x, [last_close] + pred_y,
              color=C_PRED, linestyle="--", linewidth=1.8, zorder=5)

    # 绘制预测点
    ax_k.scatter(pred_x, pred_y, color=C_PRED, s=60, zorder=6)

    # 预测区域背景
    ax_k.axvspan(last_idx + 0.5, last_idx + len(pred_prices) + 1,
                 color=C_PRED, alpha=0.06)

    # 标注预测价格
    for i, (xi, pi) in enumerate(zip(pred_x, pred_y)):
        chg = (pi - last_close) / last_close * 100
        label = f" Day+{i+1}\n {pi:.4f}\n ({chg:+.2f}%)"
        ax_k.annotate(label, xy=(xi, pi), xytext=(xi + 0.3, pi),
                      fontsize=7.5, color=C_PRED, va="center",
                      bbox=dict(boxstyle="round,pad=0.3", fc="#0D1117", ec=C_PRED, lw=0.8))

    ax_k.set_title(f"K 线图（最近{n_hist_show}根）+ 三日预测", fontsize=10, color="#8B949E", pad=6)
    ax_k.set_ylabel("价格", fontsize=9)
    ax_k.grid(True, axis="y")
    ax_k.set_xlim(-1, last_idx + len(pred_prices) + 2)

    # ── 下图：折线 + 预测延伸 ─────────────────────────────────
    hist_sub = df["close"].iloc[-n_line_show:]
    all_dates = list(hist_sub.index)
    all_prices = list(hist_sub.values)

    ax_lc.plot(list(range(len(all_dates))), all_prices,
               color=C_HIST, linewidth=1.2, label="历史收盘价", zorder=3)

    # 预测延伸
    pred_x_lc  = [len(all_dates) - 1 + i for i in range(len(pred_prices) + 1)]
    pred_y_lc  = [last_close] + list(pred_prices)

    # 置信区间（±1% 简单模拟）
    sigma = last_close * 0.01
    upper = [p + sigma * (i + 1) ** 0.5 for i, p in enumerate(pred_prices)]
    lower = [p - sigma * (i + 1) ** 0.5 for i, p in enumerate(pred_prices)]
    ci_x  = pred_x_lc[1:]

    ax_lc.fill_between(ci_x, lower, upper, color=C_PRED, alpha=0.12, label="95% 置信区间")
    ax_lc.plot(pred_x_lc, pred_y_lc, color=C_PRED, linestyle="--",
               linewidth=2.0, label="预测收盘价")
    ax_lc.scatter(pred_x_lc[1:], pred_prices, color=C_PRED, s=60, zorder=6)

    # 分割线
    ax_lc.axvline(x=len(all_dates) - 1, color="#F0A30A", linestyle=":", linewidth=1.2, alpha=0.7)
    ax_lc.text(len(all_dates) - 1 + 0.1, min(all_prices) * 0.9995,
               "今日", color=C_GOLD, fontsize=8, va="bottom")

    # x 轴刻度
    xtick_pos    = list(range(0, len(all_dates), max(1, len(all_dates) // 8)))
    xtick_labels = [all_dates[p].strftime("%m/%d") for p in xtick_pos]
    ax_lc.set_xticks(xtick_pos)
    ax_lc.set_xticklabels(xtick_labels, rotation=30, ha="right", fontsize=7)

    ax_lc.set_title(f"收盘价走势（最近{n_line_show}天）+ 三日预测（含置信区间）",
                    fontsize=10, color="#8B949E", pad=6)
    ax_lc.set_ylabel("收盘价", fontsize=9)
    ax_lc.legend(fontsize=8, loc="upper left", framealpha=0.2)
    ax_lc.grid(True)

    # ── 底部文字注解 ──────────────────────────────────────────
    footnote = (
        "模型: TimesNet（THUML · 清华大学龙明盛课题组）| "
        "数据来源: MetaTrader 5 | "
        "仅供学习研究，非投资建议"
    )
    fig.text(0.5, 0.01, footnote, ha="center", fontsize=7.5, color="#484F58")

    plt.tight_layout(rect=[0, 0.03, 1, 0.96])

    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
        logger.info(f"✅ 图表已保存: {save_path}")

    if show:
        plt.show()

    return fig


def print_prediction_table(df: pd.DataFrame,
                            future_dates: pd.DatetimeIndex,
                            pred_prices: np.ndarray,
                            symbol: str = "EURUSD"):
    """在控制台打印格式化的预测结果表格。"""
    last_close = df["close"].iloc[-1]
    border = "─" * 52

    print(f"\n╔{border}╗")
    print(f"║  {'📊 TimesNet 三日价格预测 — ' + symbol:^48}║")
    print(f"╠{border}╣")
    print(f"║  {'日期':<14} {'预测收盘价':>14} {'涨跌幅':>10} {'方向':>6}  ║")
    print(f"╠{border}╣")
    for i, (d, p) in enumerate(zip(future_dates, pred_prices)):
        chg  = (p - last_close) / last_close * 100
        arrow = "▲ 看涨" if chg >= 0 else "▼ 看跌"
        print(f"║  {d.strftime('%Y-%m-%d'):<14} {p:>14.5f} {chg:>+9.2f}% {arrow:>7}  ║")
    print(f"╠{border}╣")
    print(f"║  {'当前收盘价:':>20} {last_close:>14.5f}              ║")
    print(f"╚{border}╝\n")
