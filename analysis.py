"""
技术指标 & AI 分析模块
提供技术指标计算、DeepSeek AI 分析、机会扫描、资金流向、市场分析、交易行为分析
"""

import json
import logging
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests as http_requests
import yfinance as yf

logger = logging.getLogger(__name__)

# ============================================================
#  1. 历史数据获取
# ============================================================

def _is_ashare(code: str) -> bool:
    return bool(__import__("re").fullmatch(r"\d{6}", code))


def _normalize_ashare_for_yfinance(code: str) -> str:
    if code.startswith(("6", "9")):
        return f"{code}.SS"
    elif code.startswith(("0", "3", "2")):
        return f"{code}.SZ"
    else:
        return f"{code}.BJ"


def _ashare_secid(code: str) -> str:
    if code.startswith(("6", "9")):
        return f"1.{code}"
    else:
        return f"0.{code}"


def _em_session():
    s = http_requests.Session()
    s.trust_env = False
    s.headers.update({"User-Agent": "Mozilla/5.0"})
    return s


def get_historical_data(symbol: str, days: int = 100) -> pd.DataFrame | None:
    if _is_ashare(symbol):
        return _get_ashare_history(symbol, days)
    else:
        return _get_yfinance_history(symbol, days)


def _get_ashare_history(symbol: str, days: int = 100) -> pd.DataFrame | None:
    # 先尝试东方财富（可能被网络环境屏蔽）
    df = _get_ashare_history_em(symbol, days)
    if df is not None:
        return df
    # 备选：新浪财经历史数据
    return _get_ashare_history_sina(symbol, days)


def _get_ashare_history_em(symbol: str, days: int = 100) -> pd.DataFrame | None:
    try:
        sess = _em_session()
        params = {
            "secid": _ashare_secid(symbol),
            "fields1": "f1,f2,f3",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
            "klt": "101", "fqt": "1",
            "end": "20500101", "lmt": str(days),
        }
        resp = sess.get("https://push2his.eastmoney.com/api/qt/stock/kline/get", params=params, timeout=15)
        klines = resp.json().get("data", {}).get("klines", [])
        if not klines:
            return None
        rows = []
        for line in klines:
            p = line.split(",")
            rows.append({"date": p[0], "open": float(p[1]), "close": float(p[2]),
                         "high": float(p[3]), "low": float(p[4]), "volume": float(p[5])})
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        return df
    except Exception as e:
        logger.warning(f"东方财富 {symbol}: {e}")
        return None


def _get_ashare_history_sina(symbol: str, days: int = 100) -> pd.DataFrame | None:
    try:
        if symbol.startswith(("6", "9")):
            sina_symbol = f"sh{symbol}"
        else:
            sina_symbol = f"sz{symbol}"
        url = (
            "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
            f"CN_MarketData.getKLineData?symbol={sina_symbol}&scale=240&ma=no&datalen={days}"
        )
        sess = _em_session()
        sess.headers.update({"Referer": "https://finance.sina.com.cn"})
        resp = sess.get(url, timeout=15)
        data = resp.json()
        if not isinstance(data, list) or len(data) < 30:
            return None
        rows = []
        for item in data:
            rows.append({
                "date": item["day"],
                "open": float(item["open"]),
                "close": float(item["close"]),
                "high": float(item["high"]),
                "low": float(item["low"]),
                "volume": float(item["volume"]),
            })
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        return df
    except Exception as e:
        logger.warning(f"新浪财经 {symbol}: {e}")
        return None


def _get_yfinance_history(symbol: str, days: int = 100) -> pd.DataFrame | None:
    yf_sym = _normalize_ashare_for_yfinance(symbol) if _is_ashare(symbol) else symbol
    max_retries = 2
    for attempt in range(max_retries):
        try:
            df = yf.Ticker(yf_sym).history(period=f"{days}d")
            if df.empty:
                return None
            result = pd.DataFrame()
            result["date"] = df.index
            result["open"] = df["Open"].values
            result["high"] = df["High"].values
            result["low"] = df["Low"].values
            result["close"] = df["Close"].values
            result["volume"] = df["Volume"].values
            return result
        except Exception as e:
            if "Rate limited" in str(e) and attempt < max_retries - 1:
                logger.warning(f"yfinance {symbol} 被限频，{attempt+1}s 后重试...")
                time.sleep(attempt + 1)
                continue
            logger.warning(f"yfinance {symbol}: {e}")
            return None
    return None


# ============================================================
#  2. 技术指标计算
# ============================================================

def calc_sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period).mean()


def calc_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta.where(delta < 0, 0.0))
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calc_macd(series: pd.Series):
    ema12 = series.ewm(span=12, adjust=False).mean()
    ema26 = series.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    return dif, dea, 2 * (dif - dea)


def calc_bollinger(series: pd.Series, period: int = 20, std_dev: int = 2):
    mid = calc_sma(series, period)
    std = series.rolling(window=period).std()
    return mid + std_dev * std, mid, mid - std_dev * std


def calc_volume_ratio(volumes: pd.Series, avg_period: int = 20) -> pd.Series:
    return volumes / volumes.rolling(window=avg_period).mean().replace(0, np.nan)


def get_technical_indicators(symbol: str, days: int = 100) -> dict | None:
    df = get_historical_data(symbol, days=days)
    if df is None or len(df) < 30:
        return None

    close, volume = df["close"], df["volume"]
    latest, prev = df.iloc[-1], df.iloc[-2]
    change = round(float(latest["close"] - prev["close"]), 2)
    change_pct = round((change / prev["close"]) * 100, 2) if prev["close"] else 0
    last_price = round(float(close.iloc[-1]), 2)

    # RSI
    rsi_s = calc_rsi(close, 14)
    rsi_v = round(float(rsi_s.iloc[-1]), 1) if not pd.isna(rsi_s.iloc[-1]) else None

    # MACD
    dif, dea, macd_h = calc_macd(close)

    # MA
    ma5 = round(float(calc_sma(close, 5).iloc[-1]), 2)
    ma10 = round(float(calc_sma(close, 10).iloc[-1]), 2)
    ma20 = round(float(calc_sma(close, 20).iloc[-1]), 2)
    ma60 = round(float(calc_sma(close, 60).iloc[-1]), 2) if len(close) >= 60 else None

    # Bollinger
    bb_u, bb_m, bb_l = calc_bollinger(close)

    # Volume
    vr = calc_volume_ratio(volume, 20)
    vol_r = round(float(vr.iloc[-1]), 2) if not pd.isna(vr.iloc[-1]) else None

    return {
        "symbol": symbol,
        "date": str(latest["date"].date()) if hasattr(latest["date"], "date") else str(latest["date"]),
        "price": last_price, "change": change, "change_pct": change_pct,
        "rsi": {"value": rsi_v, "signal": _rsi_signal(rsi_v)},
        "macd": {"dif": round(float(dif.iloc[-1]), 2), "dea": round(float(dea.iloc[-1]), 2),
                 "histogram": round(float(macd_h.iloc[-1]), 2),
                 "signal": _macd_signal(float(dif.iloc[-1]), float(dea.iloc[-1]), float(macd_h.iloc[-1]))},
        "ma": {"ma5": ma5, "ma10": ma10, "ma20": ma20, "ma60": ma60,
               "signal": _ma_signal(last_price, ma5, ma10, ma20, ma60)},
        "bollinger": {"upper": round(float(bb_u.iloc[-1]), 2), "mid": round(float(bb_m.iloc[-1]), 2),
                      "lower": round(float(bb_l.iloc[-1]), 2),
                      "signal": _bb_signal(last_price, float(bb_u.iloc[-1]), float(bb_l.iloc[-1]))},
        "volume": {"current": int(latest["volume"]), "ratio": vol_r,
                   "signal": _volume_signal(vol_r)},
        "high_20d": round(float(close.tail(20).max()), 2),
        "low_20d": round(float(close.tail(20).min()), 2),
    }


def indicators_to_text(ind: dict, brief: bool = False) -> str:
    lines = []
    sign = "+" if ind["change"] >= 0 else ""
    lines.append(f"**{ind['symbol']}** — {ind['price']} ({sign}{ind['change_pct']}%)")
    lines.append(f"📅 {ind['date']}\n")
    if not brief:
        ma = ind["ma"]
        lines.append(f"📈 MA5={ma['ma5']} | MA10={ma['ma10']} | MA20={ma['ma20']}" + (f" | MA60={ma['ma60']}" if ma.get('ma60') else ""))
        lines.append(f"   ＞ {ma['signal']}")
        m = ind["macd"]
        lines.append(f"📊 MACD: DIF={m['dif']} | DEA={m['dea']} | 柱={m['histogram']}")
        lines.append(f"   ＞ {m['signal']}")
        lines.append(f"📉 RSI(14): {ind['rsi']['value']} — {ind['rsi']['signal']}")
        bb = ind["bollinger"]
        lines.append(f"📦 布林: 上轨={bb['upper']} | 中轨={bb['mid']} | 下轨={bb['lower']}")
        lines.append(f"   ＞ {bb['signal']}")
        v = ind["volume"]
        lines.append(f"📊 成交量: {_fmt_vol(v['current'])} | 量比={v['ratio']}")
        lines.append(f"   ＞ {v['signal']}")
    else:
        lines.append(f"RSI {ind['rsi']['value']} | MACD {ind['macd']['signal']}")
        lines.append(f"MA5={ind['ma']['ma5']} MA20={ind['ma']['ma20']} | 量比={ind['volume']['ratio']}")
    return "\n".join(lines)


# ---- 信号辅助 ----

def _rsi_signal(v):
    if v is None: return "数据不足"
    if v > 70: return "⚠️ 超买"
    if v < 30: return "💡 超卖"
    return "⚖️ 中性" if 40 <= v <= 60 else ("📉 偏弱" if v < 40 else "📈 偏强")

def _macd_signal(d, e, h):
    if h > 0 and d > e: return "🟢 多头，MACD金叉"
    if h < 0 and d < e: return "🔴 空头，MACD死叉"
    if h > 0 and d < e: return "🟡 即将金叉"
    if h < 0 and d > e: return "🟡 即将死叉"
    return "⚖️ 震荡"

def _ma_signal(p, ma5, ma10, ma20, ma60=None):
    if p > ma5 > ma10 > ma20:
        msg = "🟢 多头排列"
    elif p < ma5 < ma10 < ma20:
        msg = "🔴 空头排列"
    elif p > ma20:
        msg = "🟡 在MA20上方"
    else:
        msg = "🟡 在MA20下方"
    if ma60 and p > ma60: msg += "，站上MA60"
    elif ma60 and p < ma60: msg += "，MA60承压"
    return msg

def _bb_signal(p, u, l):
    if p >= u: return "⚠️ 触及上轨"
    if p <= l: return "💡 触及下轨"
    return "📈 偏强" if p > (u+l)/2 else "📉 偏弱"

def _volume_signal(r):
    if r is None: return "数据不足"
    if r > 2.0: return "🔥 显著放量"
    if r > 1.5: return "📊 放量"
    if r < 0.5: return "💤 缩量"
    return "⚖️ 正常"

def _fmt_vol(v):
    if v > 1_0000_0000: return f"{v/1_0000_0000:.2f}亿"
    if v > 1_0000: return f"{v/1_0000:.1f}万"
    return str(int(v))


# ============================================================
#  3. DeepSeek AI 分析
# ============================================================

DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"

def call_deepseek(api_key: str, system_prompt: str, user_prompt: str,
                  model: str = "deepseek-chat", timeout: int = 60) -> str | None:
    if not api_key:
        return None
    try:
        resp = http_requests.post(
            DEEPSEEK_API_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.7, "max_tokens": 2000,
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    except Exception as e:
        logger.error(f"DeepSeek API: {e}")
        return None


SYSTEM_STOCK_ANALYSIS = """你是一位专业的股票交易助理。基于技术指标给出分析：
趋势判断、关键价位、操作建议、风险提示。500字以内。非投资建议。"""

def ai_analyze_stock(api_key: str, symbol: str, ind: dict | None) -> str:
    if not api_key: return "❌ 未配置 DeepSeek API Key。"
    if ind is None: return f"❌ 无法获取 {symbol} 数据。"
    ma, macd, bb, vol = ind["ma"], ind["macd"], ind["bollinger"], ind["volume"]
    prompt = f"""股票{symbol}，日期{ind['date']}，价格{ind['price']}（{ind['change_pct']}%）
20日高{ind['high_20d']} 低{ind['low_20d']}
RSI(14)={ind['rsi']['value']}
MACD DIF={macd['dif']} DEA={macd['dea']} 柱={macd['histogram']}
MA5={ma['ma5']} MA10={ma['ma10']} MA20={ma['ma20']} MA60={ma.get('ma60','N/A')}
布林上{bb['upper']} 中{bb['mid']} 下{bb['lower']}
成交量{vol['current']} 量比{vol['ratio']}
请给出：趋势判断、支撑阻力、操作建议、风险提示"""
    return call_deepseek(api_key, SYSTEM_STOCK_ANALYSIS, prompt) or "❌ AI分析调用失败。"


SYSTEM_MARKET = """你是市场情绪分析师。基于数据判断市场情绪和风格。"""
def ai_analyze_market(api_key: str, indicators_list: list[dict]) -> str:
    if not api_key: return "❌ 未配置 API Key。"
    lines = ["自选股概况："]
    for ind in indicators_list:
        if ind:
            lines.append(f"- {ind['symbol']}: {ind['price']}（{ind['change_pct']}%）RSI={ind['rsi']['value']}")
    prompt = "\n".join(lines) + "\n\n分析市场情绪、风格偏好、板块轮动迹象。"
    return call_deepseek(api_key, SYSTEM_MARKET, prompt) or "❌ 分析失败。"


SYSTEM_SECTOR = """你是行业板块分析师。基于板块名称给出分析：
产业链位置、政策影响、竞争格局、市场表现、关注个股。500字以内。中文。"""

def ai_analyze_sector(api_key: str, sector_name: str) -> str:
    if not api_key: return "❌ 未配置 API Key。"
    prompt = f"请分析板块「{sector_name}」的当前投资价值，包括：产业链位置、政策影响、竞争格局、近期市场表现、龙头个股。"
    return call_deepseek(api_key, SYSTEM_SECTOR, prompt) or "❌ 分析失败。"


# ============================================================
#  4. 机会扫描
# ============================================================

def scan_opportunities(watchlist: list[str]) -> list[dict]:
    results = []
    for symbol in watchlist:
        ind = get_technical_indicators(symbol, days=100)
        if ind is None: continue
        score = 0
        signals = []
        rsi_v = ind["rsi"]["value"]
        if rsi_v is not None and rsi_v < 30: score += 3; signals.append("RSI超卖")
        if ind["macd"]["histogram"] > 0 and ind["macd"]["dif"] > ind["macd"]["dea"]: score += 2; signals.append("MACD金叉")
        ma = ind["ma"]
        if ind["price"] > ma["ma5"] > ma["ma10"] > ma["ma20"]: score += 2; signals.append("多头排列")
        if ind["volume"]["ratio"] and ind["volume"]["ratio"] > 1.5: score += 1; signals.append(f"放量")
        if ind["price"] >= ind["high_20d"] * 0.99: score += 2; signals.append("突破20日高")
        if ind["price"] >= ind["bollinger"]["upper"]: score += 1; signals.append("触布林上轨")
        elif ind["price"] <= ind["bollinger"]["lower"]: score += 2; signals.append("触布林下轨")
        # 资金流向评分（仅A股）
        if _is_ashare(symbol):
            try:
                flow_trend = analyze_capital_flow_trend(symbol, days=5)
                if flow_trend:
                    if "连续流入" in flow_trend["signal"]:
                        score += 2; signals.append("主力持续流入")
                    elif "连续流出" in flow_trend["signal"]:
                        score -= 1; signals.append("主力流出⚠️")
                    elif "整体流入" in flow_trend["signal"]:
                        score += 1; signals.append("主力净流入")
            except Exception:
                pass
        results.append({"symbol": ind["symbol"], "price": ind["price"],
                        "change_pct": ind["change_pct"], "score": score,
                        "signals": signals, "rsi": rsi_v})
    results.sort(key=lambda x: x["score"], reverse=True)
    return results


def format_scan_results(results: list[dict]) -> str:
    if not results: return "📭 自选股为空或数据获取失败。"
    lines = ["🔍 **机会扫描雷达**\n"]
    for r in results:
        prio = "🔥🔥🔥" if r["score"] >= 5 else ("🔥🔥" if r["score"] >= 3 else ("🔥" if r["score"] >= 1 else "⚖️"))
        sign = "+" if r["change_pct"] >= 0 else ""
        signals_str = " | ".join(r["signals"]) if r["signals"] else "暂无特别信号"
        lines.append(f"{prio} **{r['symbol']}** — {r['price']} ({sign}{r['change_pct']}%)\n   {r['score']}分 | RSI {r['rsi']} | {signals_str}\n")
    lines.append("\n💡 /analyze <代码> 查看详细分析")
    return "\n".join(lines)


# ============================================================
#  5. 主力资金流向分析（A 股）
# ============================================================

def get_capital_flow_history(symbol: str, days: int = 10) -> list[dict] | None:
    if not _is_ashare(symbol): return None
    try:
        params = {"secid": _ashare_secid(symbol), "fields1": "f1,f2,f3,f4,f5,f6",
                  "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61,f62,f63,f64,f65",
                  "klt": "101", "lmt": str(days)}
        resp = _em_session().get("https://push2his.eastmoney.com/api/qt/stock/fflow/kline/get", params=params, timeout=10)
        klines = resp.json().get("data", {}).get("klines", [])
        if not klines: return None
        result = []
        for line in klines:
            p = line.split(",")
            result.append({"date": p[0], "main_force": round(float(p[1])),
                           "super_large": round(float(p[4])), "large": round(float(p[5])),
                           "retail": round(float(p[3]))})
        return result
    except Exception as e:
        logger.warning(f"资金流 {symbol}: {e}")
        return None


def get_capital_flow_today(symbol: str) -> dict | None:
    if not _is_ashare(symbol): return None
    try:
        params = {"secid": _ashare_secid(symbol), "fields": "f84,f85,f86"}
        resp = _em_session().get("https://push2.eastmoney.com/api/qt/stock/get", params=params, timeout=10)
        d = resp.json().get("data", {})
        if not d: return None
        return {"main_force": round(float(d.get("f84", 0) or 0)),
                "super_large": round(float(d.get("f85", 0) or 0)),
                "retail": round(float(d.get("f86", 0) or 0))}
    except Exception as e:
        logger.warning(f"实时资金流 {symbol}: {e}")
        return None


def analyze_capital_flow_trend(symbol: str, days: int = 5) -> dict | None:
    history = get_capital_flow_history(symbol, days=days)
    if not history or len(history) < 3: return None
    recent = history[-3:]
    con_out = sum(1 for d in recent if d["main_force"] < 0)
    con_in = sum(1 for d in recent if d["main_force"] > 0)
    total_main = sum(d["main_force"] for d in history)
    avg_main = sum(abs(d["main_force"]) for d in history) / len(history)

    if con_out >= 3: trend, signal = "连续流出", "🔴 连续3天主力净流出，风险较高"
    elif con_in >= 3: trend, signal = "连续流入", "🟢 连续3天主力净流入"
    elif total_main < -avg_main * days * 0.5: trend, signal = "整体流出", "🟡 主力整体流出"
    elif total_main > avg_main * days * 0.5: trend, signal = "整体流入", "🟢 主力整体流入"
    else: trend, signal = "震荡", "⚖️ 资金面中性"
    return {"symbol": symbol, "trend": trend, "signal": signal,
            "total_main_force": round(total_main), "details": history}


def format_capital_flow(symbol: str) -> str:
    today = get_capital_flow_today(symbol)
    trend = analyze_capital_flow_trend(symbol)
    lines = [f"💸 **{symbol} 资金流向**\n"]
    if today:
        lines.append(f"📊 今日主力: {today['main_force']/1_0000_0000:+.2f}亿 | 超大单: {today['super_large']/1_0000_0000:+.2f}亿")
    if trend:
        lines.append(f"\n📈 {trend['trend']}")
        lines.append(trend['signal'])
        for d in (trend['details'] or [])[-5:]:
            m = d['main_force']/1_0000_0000
            lines.append(f"  {d['date']}  {'🟢' if m>0 else '🔴'} {m:+.2f}亿")
    return "\n".join(lines)


# ============================================================
#  6. 市场指数
# ============================================================

MAJOR_INDICES = [("000001", "上证指数"), ("399001", "深证成指"), ("399006", "创业板指")]

def get_market_indices_text() -> str:
    from stock_bot import get_stock_info
    lines = ["📊 **市场指数**\n"]
    for code, name in MAJOR_INDICES:
        info = get_stock_info(code)
        if info:
            emoji = "🟢" if info["change"] >= 0 else "🔴"
            sign = "+" if info["change"] >= 0 else ""
            lines.append(f"{emoji} **{name}**: {info['price']} ({sign}{info['change_percent']}%)")
    return "\n".join(lines)


# ============================================================
#  7. AI 每日市场总结
# ============================================================

SYSTEM_DAILY = """你是市场分析师。基于数据生成每日总结。
结构：市场概况→资金动向→持仓分析→明日关注。200-400字。中文。"""

def generate_daily_summary(api_key: str, watchlist: list[str]) -> str:
    if not api_key: return "❌ 未配置 API Key。"
    from stock_bot import get_stock_info
    lines = ["【今日市场数据】\n=== 指数 ==="]
    for code, name in MAJOR_INDICES:
        info = get_stock_info(code)
        if info:
            sign = "+" if info["change"] >= 0 else ""
            lines.append(f"{name}: {info['price']} ({sign}{info['change_percent']}%)")
    lines.append("\n=== 自选股 ===")
    for sym in watchlist:
        info = get_stock_info(sym)
        if info:
            sign = "+" if info["change"] >= 0 else ""
            lines.append(f"{sym}: {info['price']} ({sign}{info['change_percent']}%)")
        cf = get_capital_flow_today(sym)
        if cf: lines.append(f"  主力净流: {cf['main_force']/1_0000_0000:+.2f}亿")
    lines.append("\n=== 资金趋势 ===")
    for sym in watchlist:
        if _is_ashare(sym):
            t = analyze_capital_flow_trend(sym)
            if t: lines.append(f"{sym}: {t['signal']}")
    result = call_deepseek(api_key, SYSTEM_DAILY, "\n".join(lines))
    return result or "❌ 生成失败。"


# ============================================================
#  8. 交易行为分析
# ============================================================

def analyze_trade_behavior(trades: list[dict]) -> str:
    if not trades:
        return "暂无交易记录。使用 /buy <代码> <价> <股数> 记录买入。"
    total = len(trades)
    buys = [t for t in trades if t["action"] == "buy"]
    sells = [t for t in trades if t["action"] == "sell"]
    closed = [t for t in trades if t.get("pnl") is not None]
    win = [t for t in closed if t["pnl"] > 0]
    loss = [t for t in closed if t["pnl"] < 0]
    win_rate = (len(win)/len(closed)*100) if closed else 0
    avg_win = (sum(t["pnl"] for t in win)/len(win)) if win else 0
    avg_loss = (sum(t["pnl"] for t in loss)/len(loss)) if loss else 0
    profit_ratio = abs(avg_win/avg_loss) if avg_loss else 0
    style = "高频" if total > 20 else ("中频" if total > 10 else "低频")
    win_assess = "优秀" if win_rate >= 60 else ("良好" if win_rate >= 45 else "需改进")
    ratio_assess = "优秀" if profit_ratio > 2 else ("正常" if profit_ratio > 1 else "偏低")

    lines = [
        "👤 **交易画像**\n",
        f"📊 总{total}次 | 买入{len(buys)} | 卖出{len(sells)}",
        f"平仓{len(closed)} | 盈利{len(win)} | 亏损{len(loss)}\n",
        f"🎯 胜率 {win_rate:.1f}% — {win_assess}",
        f"平均盈利 {avg_win:+.1f} | 平均亏损 {avg_loss:+.1f}",
        f"盈亏比 {profit_ratio:.2f} — {ratio_assess}\n",
        f"🏷️ 风格: {style}",
    ]
    if win_rate < 45: lines.append("💡 胜率偏低，建议提高选股标准。")
    if profit_ratio < 1.5: lines.append("💡 盈亏比偏低，建议设止损。")
    sym_counts = {}
    for t in trades:
        s = t.get("symbol", "?")
        sym_counts[s] = sym_counts.get(s, 0) + 1
    top = sorted(sym_counts.items(), key=lambda x: x[1], reverse=True)[:5]
    if top:
        lines.append(f"\n📌 **常交易**")
        for s, c in top: lines.append(f"  {s}: {c}次")
    return "\n".join(lines)
