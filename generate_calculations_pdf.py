"""One-off generator for the full calculations/design reference PDF, built
directly from the actual source in signals/chart_indicators.py,
signals/technical.py, signals/scoring.py, signals/opening_range.py, and
signals/portfolio_builder.py -- every formula below is copied from the real
code, not reconstructed from memory. Run: python generate_calculations_pdf.py
"""
from fpdf import FPDF

ACCENT = (25, 80, 140)
MUTED = (100, 100, 100)
DARK = (20, 20, 20)
GOOD = (20, 120, 60)
BAD = (170, 40, 40)
LINE = (210, 210, 210)


class PDF(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(*MUTED)
        self.cell(140, 8, "Trade Market -- Calculations & System Design Reference", align="L")
        self.cell(40, 8, f"Page {self.page_no()}", align="R", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*LINE)
        self.line(15, 16, 195, 16)
        self.ln(4)

    def footer(self):
        pass


pdf = PDF()
pdf.set_auto_page_break(auto=True, margin=18)
pdf.set_margins(15, 15, 15)


def h1(text, num=None):
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(*ACCENT)
    label = f"{num}. {text}" if num else text
    pdf.multi_cell(0, 10, label, new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(*ACCENT)
    pdf.set_line_width(0.8)
    pdf.line(15, pdf.get_y() + 1, 195, pdf.get_y() + 1)
    pdf.ln(6)
    pdf.set_text_color(*DARK)


def h2(text):
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(*ACCENT)
    pdf.multi_cell(0, 7, text, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)
    pdf.set_text_color(*DARK)


def body(text):
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*DARK)
    pdf.multi_cell(0, 5.3, text, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)


def note(text, color=MUTED):
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(*color)
    pdf.multi_cell(0, 5, text, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)
    pdf.set_text_color(*DARK)


def code(text):
    pdf.set_font("Courier", "", 9)
    pdf.set_fill_color(244, 245, 247)
    pdf.set_text_color(30, 30, 30)
    pdf.multi_cell(0, 5, text, fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    pdf.set_text_color(*DARK)


def table(headers, rows, widths=None):
    pdf.set_font("Helvetica", "B", 9)
    widths = widths or [190 / len(headers)] * len(headers)
    pdf.set_fill_color(*ACCENT)
    pdf.set_text_color(255, 255, 255)
    for w, htext in zip(widths, headers):
        pdf.cell(w, 7, htext, border=1, fill=True, align="C")
    pdf.ln()
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*DARK)
    fill = False
    for row in rows:
        pdf.set_fill_color(248, 249, 250) if fill else pdf.set_fill_color(255, 255, 255)
        for w, cell_text in zip(widths, row):
            pdf.cell(w, 6.5, str(cell_text), border=1, fill=True, align="C")
        pdf.ln()
        fill = not fill


def bullets(items):
    pdf.set_font("Helvetica", "", 10)
    for item in items:
        pdf.set_x(18)
        pdf.multi_cell(0, 5.3, f"-  {item}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)


# ============================================================ COVER PAGE ===
pdf.add_page()
pdf.set_y(90)
pdf.set_font("Helvetica", "B", 28)
pdf.set_text_color(*ACCENT)
pdf.cell(0, 14, "Trade Market", align="C", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Helvetica", "", 16)
pdf.set_text_color(*DARK)
pdf.cell(0, 10, "Calculations & System Design Reference", align="C", new_x="LMARGIN", new_y="NEXT")
pdf.ln(6)
pdf.set_font("Helvetica", "I", 11)
pdf.set_text_color(*MUTED)
pdf.cell(0, 8, "Every formula, score, and verdict rule used across the dashboard,", align="C", new_x="LMARGIN", new_y="NEXT")
pdf.cell(0, 8, "copied directly from source -- plus real backtested results where they exist.", align="C", new_x="LMARGIN", new_y="NEXT")
pdf.ln(20)
pdf.set_font("Helvetica", "", 10)
pdf.set_text_color(*DARK)
pdf.cell(0, 6, "Generated 2026-08-16", align="C", new_x="LMARGIN", new_y="NEXT")

# ================================================================ TOC =======
pdf.add_page()
pdf.set_font("Helvetica", "B", 16)
pdf.set_text_color(*ACCENT)
pdf.cell(0, 10, "Contents", new_x="LMARGIN", new_y="NEXT")
pdf.ln(4)
toc = [
    "1.  Core technical indicators (SMA, EMA, MACD, RSI, Bollinger, ATR, Stochastic, ADX/DI, OBV, VWAP)",
    "2.  Time-of-day relative volume (RVOL)",
    "3.  Swing technical score (signals/technical.py)",
    "4.  Swing composite score -- Today's Picks (signals/scoring.py)",
    "5.  Intraday composite score + Opening Range score",
    "6.  Swing Indicator Score, Swing Trade Verdict, Sell Triggers",
    "7.  Intraday Indicator Score, Intraday Trade Verdict",
    "8.  Market Pressure Score -- formula and REAL backtest result",
    "9.  Daily trend veto",
    "10. Breakout Confirmation System -- formula and REAL backtest result",
    "11. Portfolio position sizing",
    "12. Backtest methodology and honest findings",
]
pdf.set_font("Helvetica", "", 11)
pdf.set_text_color(*DARK)
for line in toc:
    pdf.multi_cell(0, 8, line, new_x="LMARGIN", new_y="NEXT")

# ====================================================== 1. INDICATORS ======
h1("Core technical indicators", 1)
note("From signals/chart_indicators.py -- the full series computed for the chart page. Wilder-smoothed where that's the standard convention (RSI, ATR, ADX).")

h2("Simple / Exponential Moving Average")
code("SMA(n) = rolling_mean(close, window=n)\nEMA(n) = ewm(close, span=n, adjust=False)")

h2("MACD (12, 26, 9)")
code("MACD line   = EMA(12) - EMA(26)\nSignal line = EMA(MACD line, 9)\nHistogram   = MACD line - Signal line")

h2("RSI (Wilder, 14)")
code(
    "delta = close.diff()\n"
    "avg_gain = wilder_smooth(max(delta, 0), 14)   # EMA, alpha = 1/14\n"
    "avg_loss = wilder_smooth(max(-delta, 0), 14)\n"
    "RS  = avg_gain / avg_loss\n"
    "RSI = 100 - 100 / (1 + RS)          # 100 if avg_loss == 0"
)

h2("Bollinger Bands (20, 2)")
code(
    "mid   = SMA(close, 20)\n"
    "std   = rolling_std(close, 20)\n"
    "upper = mid + 2*std\n"
    "lower = mid - 2*std"
)

h2("Average True Range (Wilder, 14)")
code(
    "TR = max(high-low, |high-prev_close|, |low-prev_close|)\n"
    "ATR(14) = wilder_smooth(TR, 14)"
)

h2("Stochastic Oscillator (14, 3)")
code(
    "%K = 100 * (close - lowest_low_14) / (highest_high_14 - lowest_low_14)\n"
    "%D = SMA(%K, 3)"
)

h2("ADX / +DI / -DI (Wilder, 14)")
code(
    "+DM = high.diff() if (high.diff() > -low.diff()) and (high.diff() > 0) else 0\n"
    "-DM = -low.diff() if (-low.diff() > high.diff()) and (-low.diff() > 0) else 0\n"
    "+DI = 100 * wilder_smooth(+DM, 14) / wilder_smooth(TR, 14)\n"
    "-DI = 100 * wilder_smooth(-DM, 14) / wilder_smooth(TR, 14)\n"
    "DX  = 100 * |+DI - -DI| / (+DI + -DI)\n"
    "ADX = wilder_smooth(DX, 14)"
)

h2("On-Balance Volume (OBV)")
code("OBV = cumsum( sign(close.diff()) * volume )")

h2("VWAP (cumulative approximation on daily bars)")
code(
    "typical = (high + low + close) / 3\n"
    "VWAP = cumsum(typical * volume) / cumsum(volume)"
)
note("This is a cumulative approximation over the fetched window, not true tick-level intraday VWAP -- noted directly in the source.")

# ====================================================== 2. RVOL ============
h1("Time-of-day relative volume (RVOL)", 2)
body(
    "Compares a bar's volume to the historical average volume for the SAME 5-minute clock-time slot over the "
    "preceding 20 sessions -- not a blanket rolling average. NSE has strong intraday volume seasonality "
    "(9:15-9:20 always trades heavier than 11:00-11:05), so a naive N-bar moving average conflates \"this slot "
    "is always busy\" with \"something unusual is happening right now\"."
)
code(
    "slot            = bar.time.strftime('%H:%M')\n"
    "baseline        = mean(volume of that slot, over the last 20 sessions strictly before today)\n"
    "RVOL            = this_bar_volume / baseline"
)
h2("RVOL bands (illustrative, used for labeling only)")
table(["RVOL", "Label"], [["< 1.2", "Weak"], ["1.2 - 1.5", "Normal / elevated"], ["1.5 - 2.0", "Strong"], ["> 2.0", "Very strong"]], widths=[60, 130])

# ====================================================== 3. SWING TECH ======
h1("Swing technical score", 3)
note("signals/technical.py -- feeds the swing composite (section 4). Present for every ticker regardless of news coverage.")
code(
    "mom_1/5/10/20  = close[-1]/close[-k] - 1              (k trading days back)\n"
    "rsi_component  = clip((RSI-50)/50, -1, 1); if RSI>75: rsi_component *= 0.3\n"
    "vol_spike      = clip((volume_ratio - 1) / 3, -0.5, 1.0)\n"
    "ar_component   = tanh(ar_forecast_return * 10)          # AR time-series fit, signals/timeseries.py\n\n"
    "technical_score = clip(\n"
    "    0.40*tanh(mom_20*4) + 0.20*tanh(mom_5*6) + 0.20*rsi_component\n"
    "    + 0.10*vol_spike + 0.10*ar_component,\n"
    "  -1, 1)"
)

# ====================================================== 4. SWING COMPOSITE =
h1("Swing composite score -- Today's Picks", 4)
note("signals/scoring.py build_rankings() -- the home page's main ranking. Weights come from config.yaml scoring.weights.")
code(
    "rule_composite = w_technical   * technical_score\n"
    "               + w_sentiment   * sentiment_score\n"
    "               + w_sent_trend  * sentiment_trend\n"
    "               + w_bulk_block  * bulk_block_deal_score\n"
    "               + w_fii_dii     * fii_dii_tilt\n"
    "               + w_opening_rng * opening_range_score\n\n"
    "composite = (1-ml_w)*rule_composite + ml_w*ml_score      # only if ML enabled (currently OFF)"
)
table(
    ["Component", "Weight"],
    [["Technical", "0.22"], ["Sentiment", "0.18"], ["Sentiment trend", "0.08"], ["Bulk/block deals", "0.15"], ["FII/DII tilt", "0.07"], ["Opening range", "0.30"]],
    widths=[110, 80],
)
h2("Target / stop (BUY/SELL only)")
code(
    "vol_5d = volatility_20d * sqrt(5)\n"
    "BUY:  target = price*(1 + 1.5*vol_5d)   stop = price*(1 - 1.0*vol_5d)\n"
    "SELL: target = price*(1 - 1.5*vol_5d)   stop = price*(1 + 1.0*vol_5d)"
)
h2("Signal classification")
code("BUY if composite > buy_threshold (0.15)\nSELL if composite < sell_threshold (-0.15)\nelse HOLD")

# ====================================================== 5. INTRADAY COMPOSITE
h1("Intraday composite score + Opening Range score", 5)
note("signals/opening_range.py -- scores the first hour of trading (09:15-10:15 IST) instead of relying on yesterday's close.")
code(
    "intrahour_return = close/open - 1\n"
    "range_pct        = (high-low)/open\n"
    "close_position   = (close-low)/(high-low)           # 1 = closed at the hour's high\n"
    "gap_return       = open/prev_close - 1\n\n"
    "opening_range_score = clip(\n"
    "    0.5*tanh(intrahour_return*10) + 0.3*(close_position-0.5)*2 + 0.2*tanh(gap_return*8),\n"
    "  -1, 1)"
)
note("signals/scoring.py build_intraday_rankings() -- separate ranking for same-day trading, weights from config.yaml scoring.intraday_weights.")
code(
    "mom_1d_component     = tanh(mom_1d * 8)\n"
    "volume_confirmation  = clip((volume_ratio-1)/2, 0, 1)\n\n"
    "intraday_score = w_opening_rng * opening_range_score\n"
    "               + w_mom1d       * mom_1d_component\n"
    "               + w_volconf     * volume_confirmation\n"
    "               + w_sentiment   * sentiment_score\n"
    "               + w_sent_trend  * sentiment_trend"
)
table(
    ["Component", "Weight"],
    [["Opening range", "0.50"], ["Mom 1d", "0.20"], ["Volume confirmation", "0.15"], ["Sentiment", "0.07"], ["Sentiment trend", "0.08"]],
    widths=[110, 80],
)

# ====================================================== 6. SWING VERDICT ===
h1("Swing Indicator Score, Swing Trade Verdict, Sell Triggers", 6)
note("signals/chart_indicators.py -- pure price/volume/trend read (-1..1), no sentiment/news/ML, deliberately separate from the composite in section 4.")
code(
    "trend =  1.0  if close>SMA20>SMA50>SMA200\n"
    "       0.6  if close>SMA50>SMA200\n"
    "       0.3  if close>SMA200\n"
    "      -0.3/-0.6/-1.0 mirrored on the downside, else 0.0\n\n"
    "momentum       = clip((RSI-50)/30, -1, 1)\n"
    "macd_component = tanh(macd_hist / max(|close|*0.005, 0.01))\n"
    "strength       = tanh((ADX-20)/20) * sign(+DI - -DI)\n"
    "volume_comp    = clip(volume/volume_sma20 - 1, -1, 1)\n"
    "obv_component  = tanh(obv_slope_10 / max(volume_sma20*5, 1))\n\n"
    "score = 0.30*trend + 0.15*momentum + 0.15*macd_component\n"
    "      + 0.15*strength + 0.15*obv_component + 0.10*volume_comp"
)
h2("Swing Trade Verdict checklist (independent of the score above)")
bullets([
    "Price > SMA200 and SMA50 > SMA200 (bullish long-term structure) -- required for anything but AVOID",
    "RSI between 45-70 (healthy momentum, not overbought)",
    "Volume >= its 20-day average (real participation)",
    "OBV rising over the last 10 sessions (accumulation)",
    "ADX >= 25 with +DI > -DI (real directional strength)",
])
code("BUY if trend_up and passed>=4/5\nWATCH if trend_up and passed>=2/5\nAVOID otherwise")
h2("Sell triggers (any ONE firing is treated as a real exit signal)")
bullets([
    "Close < SMA50 (trend break)",
    "RSI < 45 AND ADX < 20 (momentum and strength both faded)",
    "Bearish OBV divergence: price flat/up over 10 sessions while OBV falls",
    "Price >= target_price",
    "Price <= stop_loss_price",
])

# ====================================================== 7. INTRADAY VERDICT
h1("Intraday Indicator Score, Intraday Trade Verdict", 7)
note("Requires real same-day 5-min bars, not daily bars mislabeled as intraday -- the root cause of a past false-bullish bug this framework specifically guards against.")
code(
    "mom_15m   = slope of close over the last 3 bars (15 min)\n"
    "mom_comp  = tanh(mom_15m_pct * 150)\n"
    "vwap_comp = +1 if close>VWAP else -1\n"
    "ema_comp  = +1 if EMA12>EMA26 else -1\n"
    "momentum  = clip((RSI-50)/30, -1, 1)\n"
    "strength  = tanh((ADX-20)/20) * sign(+DI - -DI)\n"
    "rvol      = rvol_tod if available else volume/volume_sma20\n"
    "vol_comp  = clip(rvol - 1, -1, 1)\n"
    "stoch_comp= clip((%K-50)/40, -1, 1)\n\n"
    "score = 0.20*vwap_comp + 0.15*ema_comp + 0.15*momentum + 0.15*strength\n"
    "      + 0.10*vol_comp + 0.10*stoch_comp + 0.15*mom_comp\n\n"
    "VETO: if score>0 but mom_15m_pct<-0.001 (or the mirror case) -> clamp score to 0\n"
    "       (a stale/lagging read that disagrees with the live 15 minutes gets zeroed out)"
)
h2("Intraday Trade Verdict (separate plain-language BUY/SELL/AVOID report)")
body(
    "Tallies bullish vs bearish votes across: price vs VWAP, 15-min momentum, EMA12/26, RSI, ADX+DI, "
    "Stochastic, relative volume. BUY/SELL needs 4+ votes with a clear majority; otherwise WATCH (leaning) "
    "or AVOID. Entry/target/stop only for BUY/SELL, sized off the stock's own ATR (target = 1.5x ATR, "
    "stop = 1.0x ATR). Every verdict carries: \"Square off by 3:30 PM IST -- don't carry an intraday "
    "position overnight.\""
)

# ====================================================== 8. MARKET PRESSURE =
h1("Market Pressure Score -- formula and real backtest result", 8)
note("signals/chart_indicators.py market_pressure_score() -- 0-100 composite. NOT a trade trigger; see backtested result below.")
table(
    ["Component", "Range", "Basis"],
    [
        ["Momentum", "0-25", "3-bar slope blended with RSI position"],
        ["Relative volume (RVOL)", "0-20", "clip(rvol/3*20, 0, 20)"],
        ["Breakout strength", "0-20", "position inside Bollinger Bands"],
        ["Order-flow pressure", "0-15", "real buy/sell %% (Kite) else ADX+DI proxy"],
        ["News sentiment", "0-15", "today's matched coverage; neutral (7.5) if none"],
        ["VWAP bias", "0-5", "above/below VWAP"],
    ],
    widths=[70, 25, 95],
)
h2("Verdict bands")
table(["Score", "Label"], [["80+", "Strong bullish pressure"], ["65-80", "Bullish"], ["45-65", "Neutral"], ["30-45", "Bearish"], ["<30", "Strong bearish pressure"]], widths=[60, 130])

h2("REAL BACKTESTED RESULT (2026-08-16, backtest/pressure_backtest.py)")
pdf.set_font("Helvetica", "B", 10)
pdf.set_text_color(*BAD)
pdf.multi_cell(0, 5.5, "13,033 samples, 40 liquid NSE stocks, 60 days of 5-min bars. Correlation between "
                       "score and 60-min forward return: 0.012 -- essentially zero. Bucket ordering was not "
                       "even monotonic. Conclusion: this score currently shows NO measurable predictive "
                       "power over the next 30-60 minutes. It is a descriptive snapshot of current "
                       "conditions, not a forecasting signal.",
               new_x="LMARGIN", new_y="NEXT")
pdf.set_text_color(*DARK)
note("Order-flow and sentiment ran in fallback/neutral mode during this backtest (no historical order-book or news data available for a walk-forward test) -- this validates the momentum/RVOL/breakout/VWAP core (75 of 100 points), not necessarily the full live blend.")
note("Despite this result, Market Pressure Score IS used in Portfolio Builder -- as an explicit fallback tier only, filling positions when Confirmed Breakouts (the tier with a measured edge) don't cover the full allocation. This is a deliberate product decision made with the null backtest result in view, not an oversight; it is never the primary source and the UI labels it accordingly.", color=BAD)

# ====================================================== 9. DAILY TREND VETO
h1("Daily trend veto", 9)
note("signals/chart_indicators.py _daily_trend_bullish() -- gates whether an intraday breakout can be called genuine vs a counter-trend bounce. Deliberately NOT the classic 200-day SMA (too slow to catch a sharp 1-week decline).")
code(
    "below_sma50           = close < SMA50\n"
    "sharp_recent_decline   = (close[-1] - close[-11]) / close[-11] < -0.05    # last 10 sessions\n\n"
    "daily_trend_bullish = NOT (below_sma50 OR sharp_recent_decline)"
)

# ====================================================== 10. BREAKOUT =======
h1("Breakout Confirmation System -- formula and real backtest result", 10)
note("signals/chart_indicators.py breakout_confirmation_signal() -- the one component of this app with a demonstrated (if small) backtested edge. Only ever evaluated on a CLOSED 5-min candle. Current signal_version: v2-min-rr.")
h2("The 8 checks (each one vote)")
table(
    ["#", "Check", "Timeframe", "Rule"],
    [
        ["1", "Short-term trend", "5-min", "close>VWAP AND EMA12>EMA26 (merged, correlated evidence)"],
        ["2", "Immediate momentum", "~20 min", "higher-high & higher-low over last 4 bars"],
        ["3", "15-min structure", "15-min", "same HH/HL check on bars bucketed into 3s"],
        ["4", "Relative volume", "5-min", "RVOL (time-of-day) >= 1.5"],
        ["5", "Resistance close", "5-min", "close > 20-bar high (excl. current bar) -- real close, not a wick"],
        ["6", "Strong candle body", "5-min", "bullish, body >= 50%% of bar range"],
        ["7", "ADX + DI", "5-min", "ADX >= 20 AND +DI > -DI (strength AND direction together)"],
        ["8", "Min reward:risk", "daily", "room to next daily resistance >= 1.5x the stop distance (NEW)"],
    ],
    widths=[10, 50, 30, 100],
)
note("Check #8 (added this pass, directly from review feedback): finds the nearest daily swing high ABOVE this breakout's own resistance level and requires at least 1.5x the stop distance in room before hitting it. Buying a breakout that sits right under another overhead resistance level is a poor trade even with every other check passing. Skipped (doesn't count toward total) when daily high history isn't supplied, or when nothing is on record overhead.")
h2("Verdict tree")
code(
    "spike_reversal:  prior bar +0.3%%, this bar -0.1%%           -> DON'T CHASE\n"
    "overextended:    (close-VWAP)/ATR > 2.5                     -> TOO EXTENDED\n"
    "counter_trend AND full_pass AND RVOL>=2.0                   -> REVERSAL BUY (high risk)\n"
    "counter_trend AND breakout_ok (partial)                     -> COUNTER-TREND BOUNCE (rejected)\n"
    "full_pass (7/7 or 8/8) AND daily trend intact                -> STRONG BUY\n"
    "breakout+volume ok, no HH/HL yet                            -> CAUTION\n"
    "volume building near resistance, not broken yet             -> WATCHING\n"
    "else                                                        -> NO SETUP"
)
h2("Entry / target / stop (STRONG BUY / REVERSAL BUY only)")
code(
    "entry           = close\n"
    "structural_stop = min(resistance, min(last 4 lows)) * 0.998\n"
    "atr_floor_risk  = 0.75 * ATR14\n"
    "risk            = max(entry - structural_stop, atr_floor_risk)\n"
    "stop            = entry - risk\n"
    "target          = entry + 1.5 * risk"
)

h2("REAL BACKTESTED RESULT (accumulating weekly, as of 2026-08-16, backtest/intraday_backtest.py)")
table(
    ["Metric", "Gross", "Net of ~0.15%% round-trip cost"],
    [
        ["Trades", "70 (67 v1-7check, 3 v2-min-rr)", "--"],
        ["Win rate", "42.9%", "35.7%"],
        ["Profit factor", "1.05", "0.69"],
        ["Expectancy", "+0.017 R/trade", "-0.148 R/trade"],
    ],
    widths=[70, 65, 55],
)
pdf.set_font("Helvetica", "B", 10)
pdf.set_text_color(*BAD)
pdf.multi_cell(0, 5.5, "Net of realistic trading costs, this strategy is currently NET NEGATIVE. The gross "
                       "\"small edge\" does not survive brokerage/STT/slippage in this sample. This is the "
                       "single most important number in this document.", new_x="LMARGIN", new_y="NEXT")
pdf.set_text_color(*DARK)
note("40+ liquid NSE stocks, 60 days of 5-min bars (yfinance's history cap), walk-forward with no lookahead, results now accumulate across weekly cron re-runs (deduped) instead of resetting. Target hit 18.6%%, stop hit 28.6%%, forced EOD close 52.9%% -- the 1.5x-risk target is often too far for a single session. Entries between 13:00-15:00 IST averaged +0.2R vs -0.15R for 11:00-13:00 in this sample -- real but small-sample, not hard-coded into the logic.")

h2("Target-multiplier sensitivity study (backtest/target_sensitivity.py, NEW)")
body("Re-simulated the same real signals with 1.0x, 1.25x, and a partial-exit (50%% at 1R, remainder to breakeven) target instead of the live 1.5x, using the identical entries/stops -- isolates whether the target size itself is the problem.")
table(
    ["Variant", "Gross avg R", "Net avg R (~0.15%% cost)"],
    [["1.0x risk", "+0.029", "-0.136"], ["1.25x risk", "+0.014", "-0.151"], ["1.5x risk (live)", "+0.017", "-0.148"], ["Partial exit (1R + breakeven)", "+0.025", "-0.141"]],
    widths=[80, 55, 65],
)
note("Every variant remains net-negative after costs, all within noise of each other. Conclusion: tightening or loosening the target does NOT fix the underlying problem -- the edge itself isn't big enough yet, not the exit rule. The production target stays at 1.5x on this evidence; changing it would be fitting noise.", color=BAD)

# =================================================== 10b. RETEST SIGNAL ====
h1("Breakout-Retest Signal -- NEW, experimental, NOT backtested", "10b")
note("signals/chart_indicators.py breakout_retest_signal() -- a second, separate entry pattern added directly from review feedback. Shown only on the single-stock chart page, deliberately excluded from Portfolio Builder and Confirmed Breakouts until it has its own measured track record.")
body("Instead of buying the bar that first closes above resistance, this looks for a pullback BACK to that level (now acting as support) that holds, then a bullish reversal candle off it -- in theory a tighter stop and better reward:risk than chasing the initial breakout bar.")
h2("Pattern (most-recent-bar-first)")
bullets([
    "Within the last 10 bars, a bar closed above the resistance level for ITS OWN 20-bar lookback (the original breakout).",
    "After that bar, at least one bar pulled back toward the level (low within 1x ATR of it) without closing back below it by more than 0.5%% (a wick-equivalent tolerance, not a real breakdown).",
    "The CURRENT bar is a bullish reversal off that support: closes higher than it opens, body >=40%% of range, back above the level.",
    "Same supporting checks as the primary signal: VWAP+EMA trend, RVOL >= 1.2 (lower bar than the breakout signal), ADX>=18 with +DI>-DI, daily trend not bearish.",
])
h2("Entry / stop / target")
code(
    "entry  = close\n"
    "stop   = max(retest_low, breakout_level) * 0.998, floored at 0.5x ATR risk\n"
    "target = entry + 1.5 * risk"
)
pdf.set_font("Helvetica", "B", 10)
pdf.set_text_color(*BAD)
pdf.multi_cell(0, 5.5, "NOT YET BACKTESTED. Do not assume this works just because the logic sounds "
                       "reasonable -- that is exactly the mistake this app's whole backtesting effort exists "
                       "to avoid. Treat any RETEST BUY verdict as informational only until it has walk-forward "
                       "results of its own.", new_x="LMARGIN", new_y="NEXT")
pdf.set_text_color(*DARK)

# ====================================================== 11. PORTFOLIO ======
h1("Portfolio position sizing", 11)
note("signals/portfolio_builder.py build_diversified_portfolio() -- risk-based, NOT equal-weighted.")
code(
    "risk_budget   = amount * risk_pct_per_trade        # default 1%%\n"
    "max_per_stock = amount * max_pct_per_stock          # default 25%% hard cap\n\n"
    "risk_per_share = entry - stop\n"
    "shares = min(\n"
    "    floor(risk_budget / risk_per_share),     # sized to the risk budget\n"
    "    floor(max_per_stock / entry),            # capped per-stock\n"
    "    floor(remaining_cash / entry),           # can't exceed remaining cash\n"
    ")"
)
body("Candidates are filled in priority order: Confirmed Breakout (strongest, the only tier with a measured backtested edge) -> Market Pressure (Bullish/Strong-bullish -- fallback ONLY, fills remaining slots when breakouts don't cover them; used despite its null backtest result in section 8, by explicit product decision) -> Composite BUY (broadest, any slots still open). REVERSAL BUY signals and the experimental Breakout-Retest signal (section 10b) are deliberately excluded from this list -- unproven/higher-risk setups, not automated into a portfolio allocation.")

# ====================================================== 12. BACKTEST METHOD
h1("Backtest methodology and honest findings", 12)
h2("Four backtests / validation tools")
bullets([
    "backtest/backtest.py -- daily composite score's forward 1/5-day returns, years of daily history.",
    "backtest/intraday_backtest.py -- Confirmed Breakouts as actual simulated trades (it's a trade trigger). Now accumulates across runs instead of overwriting, tagged by signal_version.",
    "backtest/pressure_backtest.py -- Market Pressure Score's correlation with forward returns (it's a ranking, not a trigger, so win-rate simulation doesn't apply).",
    "backtest/target_sensitivity.py (NEW) -- re-simulates recorded signals with alternate target multipliers/exit rules, isolating whether the exit rule (not the entry signal) is the weak point.",
])
h2("Shared discipline: walk-forward, no lookahead")
body(
    "At simulated bar i of a session, only bars [0..i] of that session and full prior sessions are visible -- "
    "exactly what the live signal sees bar-by-bar during the day. Daily-trend context is sliced to strictly "
    "before the simulated day. yfinance caps 5-min history at ~60 calendar days, so both intraday backtests "
    "run on a real but short window; both re-run automatically every Saturday (cron, markets closed) so the "
    "sample grows over time."
)
h2("What's honestly still unvalidated")
bullets([
    "The core edge is net-negative after realistic costs (section 10) -- not yet a strategy to trade with real size.",
    "REVERSAL BUY verdict -- 0 signals fired in the current sample; its RVOL>=2.0 bar is rare.",
    "Breakout-Retest (section 10b) -- brand new, zero backtest history at all.",
    "Individual thresholds (RVOL bands, ADX>=20, ATR multipliers) have not been hand-tuned against backtest data -- the sample is still too small to optimize multiple parameters without fitting noise.",
    "The 13:00-15:00 entry-window pattern is real but small-sample; not hard-coded into the system yet.",
    "Market Pressure Score's order-flow and sentiment components ran in fallback/neutral mode during backtesting (no historical order-book or news data available).",
    "Target-multiplier sensitivity (section 10) only tested 4 variants on n=70 -- not conclusive, just a first look.",
])
h2("Next goal")
body("Grow the sample toward the hundreds/thousands of trades needed to trust an edge this small -- weekly cron re-runs accumulate it automatically over months. Don't add more indicators or hand-tune thresholds before that; the priority is proving (or disproving) the edge on more data, not adding complexity to a system that hasn't earned it yet.")

import sys
out_name = sys.argv[1] if len(sys.argv) > 1 else "Trade_Market_Calculations_Design.pdf"
pdf.output(out_name)
print("done:", out_name)
