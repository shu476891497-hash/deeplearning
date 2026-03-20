//+------------------------------------------------------------------+
//|  PredictionIndicator.mq5                                         |
//|  功能：读取 Python TimesNet 预测结果（prediction.csv），          |
//|        在 MT5 K 线图最右侧绘制未来三日价格走势。                  |
//|  模型：清华大学龙明盛课题组 THUML Time-Series-Library / TimesNet  |
//|  使用：MetaEditor 编译后拖到 XAUUSD D1 图表                      |
//+------------------------------------------------------------------+
#property copyright "THUML TimesNet × MT5 三日预测"
#property version   "2.00"
#property indicator_chart_window
#property indicator_plots 0

//── 用户可调参数 ────────────────────────────────────────────────────
input string  InpFileName   = "prediction.csv";  // CSV 文件名（在 MT5 Files 目录）
input color   InpLineColor  = clrDodgerBlue;     // 预测趋势线颜色
input color   InpLabelColor = clrCyan;           // 价格标签颜色
input color   InpCurColor   = clrGold;           // 当前价格线颜色
input int     InpLineWidth  = 2;                 // 趋势线宽度
input bool    InpShowLabel  = true;              // 是否显示价格标签
input bool    InpShowRect   = false;             // 是否显示预测区域矩形

//── 对象名前缀 ──────────────────────────────────────────────────────
#define PREFIX "TSNet2_"

//+------------------------------------------------------------------+
//| 初始化                                                            |
//+------------------------------------------------------------------+
int OnInit()
{
   // 开启「图表向右平移」模式，让最新K线不贴着右边框
   // 这样未来的预测线才能显示在屏幕上
   ChartSetInteger(0, CHART_SHIFT, true);       // 开启右侧空白
   ChartSetDouble (0, CHART_SHIFT_SIZE, 25.0);  // 右侧空白占 25%
   ChartSetInteger(0, CHART_SCALE, 6);          // 放大缩放级别，确保三天分离显示
   ChartRedraw(0);

   DrawPrediction();
   EventSetTimer(30);   // 每 30 秒自动刷新
   return(INIT_SUCCEEDED);
}

//+------------------------------------------------------------------+
//| OnCalculate —— 每根新 K 线触发一次重绘                           |
//+------------------------------------------------------------------+
int OnCalculate(const int rates_total,
                const int prev_calculated,
                const datetime &time[],
                const double   &open[],
                const double   &high[],
                const double   &low[],
                const double   &close[],
                const long     &tick_volume[],
                const long     &volume[],
                const int      &spread[])
{
   // 只在新 K 线出现时重绘，避免 tick 级刷新
   if(prev_calculated != rates_total)
      DrawPrediction();
   return(rates_total);
}

//+------------------------------------------------------------------+
//| 定时器：定期刷新（Python 重跑后同步）                            |
//+------------------------------------------------------------------+
void OnTimer()   { DrawPrediction(); }

//+------------------------------------------------------------------+
//| 图表单击：手动强制刷新                                            |
//+------------------------------------------------------------------+
void OnChartEvent(const int id, const long &lparam,
                  const double &dparam, const string &sparam)
{
   if(id == CHARTEVENT_CLICK) DrawPrediction();
}

//+------------------------------------------------------------------+
//| 退出：清除所有对象                                               |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   EventKillTimer();
   ClearObjects();
   Comment("");
}

//+------------------------------------------------------------------+
//| 核心绘图函数                                                      |
//+------------------------------------------------------------------+
void DrawPrediction()
{
   ClearObjects();

   //── 1. 读取 prediction.csv ────────────────────────────────────
   int fh = FileOpen(InpFileName, FILE_READ|FILE_CSV|FILE_ANSI, ',');
   if(fh == INVALID_HANDLE)
   {
      Comment("❌ 找不到 " + InpFileName + " | 请先运行 python main.py");
      return;
   }

   // 跳过表头
   if(!FileIsEnding(fh)) { FileReadString(fh); FileReadString(fh); FileReadString(fh); }

   string  dates[];
   double  prices[];
   int     rowCnt = 0;

   while(!FileIsEnding(fh))
   {
      string d = FileReadString(fh);
      if(StringLen(d) < 3) break;
      string ps = FileReadString(fh);
      FileReadString(fh); // type 列丢弃
      ArrayResize(dates,  rowCnt+1);
      ArrayResize(prices, rowCnt+1);
      dates [rowCnt] = d;
      prices[rowCnt] = StringToDouble(ps);
      rowCnt++;
   }
   FileClose(fh);

   if(rowCnt < 2) { Comment("⚠️ CSV 数据不足"); return; }

   double   curPrice   = prices[0];

   //── 2. 直接从 CSV 日期字符串解析时间戳（最可靠，不依赖计算）──
   // CSV 日期格式 "2026-03-23" → 替换为 "2026.03.23 00:00" → StringToTime
   datetime predTimes[];
   ArrayResize(predTimes, rowCnt);
   for(int i = 0; i < rowCnt; i++)
   {
      string ds = dates[i];                       // e.g. "2026-03-23"
      StringReplace(ds, "-", ".");                // → "2026.03.23"
      predTimes[i] = StringToTime(ds + " 00:00");// → datetime
   }
   // 如果 CSV 第0行解析失败，用当前K线时间兜底
   if(predTimes[0] <= 0) predTimes[0] = iTime(NULL, PERIOD_D1, 0);

   datetime anchorTime = predTimes[0];
   datetime lastTime   = predTimes[rowCnt-1];


   //── 3. 当前价水平虚线 ────────────────────────────────────────
   string hname = PREFIX + "curHLine";
   ObjectCreate(0, hname, OBJ_HLINE, 0, 0, curPrice);
   ObjectSetInteger(0, hname, OBJPROP_COLOR,   InpCurColor);
   ObjectSetInteger(0, hname, OBJPROP_STYLE,   STYLE_DOT);
   ObjectSetInteger(0, hname, OBJPROP_WIDTH,   1);
   ObjectSetString (0, hname, OBJPROP_TOOLTIP, "当前收盘价: " + DoubleToString(curPrice, _Digits));

   //── 4. 折线：逐段连接（当前→D1→D2→D3），确保线穿过每个圆圈 ─────
   // prevTime/prevPrice 追踪折线上一节点
   datetime segPrevTime  = anchorTime;
   double   segPrevPrice = curPrice;

   for(int i = 1; i < rowCnt; i++)
   {
      datetime segNextTime  = predTimes[i];
      double   segNextPrice = prices[i];
      bool     segUp = (segNextPrice >= segPrevPrice);

      string sl = PREFIX + "seg_" + IntegerToString(i);
      ObjectCreate(0, sl, OBJ_TREND, 0, segPrevTime, segPrevPrice, segNextTime, segNextPrice);
      ObjectSetInteger(0, sl, OBJPROP_COLOR,     InpLineColor);
      ObjectSetInteger(0, sl, OBJPROP_WIDTH,     2);
      ObjectSetInteger(0, sl, OBJPROP_STYLE,     STYLE_DASH);
      ObjectSetInteger(0, sl, OBJPROP_RAY_RIGHT, false);
      ObjectSetInteger(0, sl, OBJPROP_RAY_LEFT,  false);
      ObjectSetString (0, sl, OBJPROP_TOOLTIP,
         StringFormat("Day%d→Day%d  %+.2f", i-1, i, segNextPrice - segPrevPrice));

      segPrevTime  = segNextTime;
      segPrevPrice = segNextPrice;
   }

   //── 5. 各预测点：圆形标记 + 价格标签（屏幕固定位置） ────────
   for(int i = 1; i < rowCnt; i++)
   {
      double   px   = prices[i];
      datetime pt   = predTimes[i];
      bool     up   = (px >= curPrice);
      color    col  = up ? clrLimeGreen : clrOrangeRed;
      double   pct  = (px - curPrice) / curPrice * 100.0;

      // 圆形标记（明显、不重叠数值的最佳选择）
      string aname = PREFIX + "mark_" + IntegerToString(i);
      ObjectCreate(0, aname, OBJ_ARROW, 0, pt, px);
      ObjectSetInteger(0, aname, OBJPROP_ARROWCODE, 159);   // ● 实心圆
      ObjectSetInteger(0, aname, OBJPROP_COLOR,     col);
      ObjectSetInteger(0, aname, OBJPROP_WIDTH,     4);
      ObjectSetString (0, aname, OBJPROP_TOOLTIP,
         StringFormat("Day+%d | 预测价: %.2f | %+.2f%%", i, px, pct));

      // 屏幕右上角固定标签（不受价格坐标影响）
      if(InpShowLabel)
      {
         string sign = pct >= 0 ? "+" : "";
         string txt  = StringFormat("Day+%d: %.2f (%s%.2f%%)", i, px, sign, pct);
         string lname = PREFIX + "lbl_" + IntegerToString(i);
         ObjectCreate(0, lname, OBJ_LABEL, 0, 0, 0);
         ObjectSetString (0, lname, OBJPROP_TEXT,      txt);
         ObjectSetInteger(0, lname, OBJPROP_COLOR,     col);
         ObjectSetInteger(0, lname, OBJPROP_FONTSIZE,  10);
         ObjectSetString (0, lname, OBJPROP_FONT,      "Arial Bold");
         ObjectSetInteger(0, lname, OBJPROP_CORNER,    CORNER_RIGHT_UPPER);
         ObjectSetInteger(0, lname, OBJPROP_XDISTANCE, 10);
         ObjectSetInteger(0, lname, OBJPROP_YDISTANCE, 60 + (i-1)*22);
         ObjectSetInteger(0, lname, OBJPROP_ANCHOR,    ANCHOR_RIGHT_UPPER);
      }
   }

   //── 6. 预测区域矩形 ──────────────────────────────────────────
   if(InpShowRect)
   {
      double pMin = curPrice, pMax = curPrice;
      for(int i = 1; i < rowCnt; i++) {
         if(prices[i] < pMin) pMin = prices[i];
         if(prices[i] > pMax) pMax = prices[i];
      }
      double margin  = MathMax((pMax - pMin) * 0.12, curPrice * 0.002);
      datetime rStart = predTimes[1]; // 从 Day+1 开始

      string rname = PREFIX + "rect";
      ObjectCreate(0, rname, OBJ_RECTANGLE, 0,
                   rStart, pMax + margin,
                   lastTime + 86400, pMin - margin);
      ObjectSetInteger(0, rname, OBJPROP_COLOR,  clrDodgerBlue);
      ObjectSetInteger(0, rname, OBJPROP_STYLE,  STYLE_DOT);
      ObjectSetInteger(0, rname, OBJPROP_WIDTH,  1);
      ObjectSetInteger(0, rname, OBJPROP_BACK,   true);
      ObjectSetInteger(0, rname, OBJPROP_FILL,   true);

      string mname = PREFIX + "modelTag";
      ObjectCreate(0, mname, OBJ_TEXT, 0, rStart, pMax + margin);
      ObjectSetString (0, mname, OBJPROP_TEXT,     " THUML TimesNet  3-Day Forecast");
      ObjectSetInteger(0, mname, OBJPROP_COLOR,    clrGold);
      ObjectSetInteger(0, mname, OBJPROP_FONTSIZE, 9);
      ObjectSetString (0, mname, OBJPROP_FONT,     "Arial Bold");
      ObjectSetInteger(0, mname, OBJPROP_ANCHOR,   ANCHOR_LEFT_LOWER);
   }

   ChartRedraw(0);

   Comment(StringFormat("✅ THUML TimesNet 三日预测 | 当前: %.2f | Day+1: %.2f | Day+2: %.2f | Day+3: %.2f",
      curPrice,
      rowCnt > 1 ? prices[1] : 0,
      rowCnt > 2 ? prices[2] : 0,
      rowCnt > 3 ? prices[3] : 0));
   Print("✅ TimesNet 预测绘制完毕，预测点: ", rowCnt-1);
}

//+------------------------------------------------------------------+
//| 跳过周末（循环检测，修复原版单次检测的 bug）                      |
//+------------------------------------------------------------------+
datetime NextBizDay(datetime t)
{
   datetime next = t + 86400;
   MqlDateTime dt;
   while(true) {
      TimeToStruct(next, dt);
      if(dt.day_of_week != 0 && dt.day_of_week != 6) break; // 非周末
      next += 86400;
   }
   return(next);

}

//+------------------------------------------------------------------+
//| 清除所有 PREFIX 对象                                              |
//+------------------------------------------------------------------+
void ClearObjects()
{
   int total = ObjectsTotal(0);
   for(int i = total - 1; i >= 0; i--)
   {
      if(StringFind(ObjectName(0, i), PREFIX) == 0)
         ObjectDelete(0, ObjectName(0, i));
   }
}
//+------------------------------------------------------------------+
