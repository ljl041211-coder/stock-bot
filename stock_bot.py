"""
Telegram 私人交易助理 Bot
功能：股票监控、技术分析、AI 分析、智能提醒、机会扫描、复盘
"""

import asyncio
import os
import json
import re
import logging
import sys
from datetime import datetime, time

# Windows 终端 UTF-8 兼容
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import requests as http_requests
from dotenv import load_dotenv
import yfinance as yf
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes

from analysis import (
    get_technical_indicators,
    indicators_to_text,
    scan_opportunities,
    format_scan_results,
    ai_analyze_stock,
    ai_analyze_sector,
    ai_analyze_market,
    call_deepseek,
    get_market_indices_text,
    generate_daily_summary,
    analyze_trade_behavior,
    _is_ashare,
    _fmt_vol,
    MAJOR_INDICES,
)

# ==== 配置 ====
load_dotenv()
BOT_TOKEN = os.getenv("BOT_TOKEN")
DEEPSEEK_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DATA_FILE = "data.json"

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ==== 数据存储 ====

def load_data():
    if not os.path.exists(DATA_FILE):
        return {}
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_data(data):
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def get_user_data(user_id: int):
    data = load_data()
    uid = str(user_id)
    if uid not in data:
        data[uid] = {"watchlist": [], "alerts": [], "smart_alerts": [], "trades": []}
        save_data(data)
    return data[uid], data, uid


# ==== 股票实时数据（整合了 analysis 模块的 is_ashare） ====

def get_stock_info(symbol: str):
    """查询股票实时价格（双数据源：yfinance → 新浪财经）"""
    raw = symbol.upper().strip()

    if _is_ashare(raw):
        info = _get_stock_yfinance(_normalize_ashare_for_yf(raw))
        if info:
            info["symbol"] = raw
            return info
        return _get_stock_sina(raw)
    else:
        info = _get_stock_yfinance(raw)
        if info:
            return info
        return _get_stock_sina(raw)


def _normalize_ashare_for_yf(code: str) -> str:
    if code.startswith(("6", "9")):
        return f"{code}.SS"
    elif code.startswith(("0", "3", "2")):
        return f"{code}.SZ"
    return f"{code}.BJ"


def _get_stock_yfinance(symbol: str):
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info
        if not info or "regularMarketPrice" not in info:
            hist = ticker.history(period="1d")
            if hist.empty:
                return None
            price = hist["Close"].iloc[-1]
            name = info.get("shortName", symbol.upper())
            currency = info.get("currency", "USD")
        else:
            price = info.get("regularMarketPrice", info.get("currentPrice", 0))
            name = info.get("shortName", info.get("longName", symbol.upper()))
            currency = info.get("currency", "USD")

        change = info.get("regularMarketChange", 0)
        change_pct = info.get("regularMarketChangePercent", 0)

        return {
            "symbol": symbol.upper(),
            "name": name,
            "price": round(float(price), 2) if price else 0,
            "change": round(float(change), 2),
            "change_percent": round(float(change_pct), 2),
            "currency": currency,
        }
    except Exception as e:
        logger.warning(f"yfinance {symbol}: {e}")
        return None


def _get_stock_sina(symbol: str):
    try:
        sym_upper = symbol.upper()

        if _is_ashare(sym_upper):
            sina_symbol = _ashare_sina_code(sym_upper)
            price_idx, prev_close_idx = 3, 2
        elif sym_upper.endswith(".HK"):
            hk_code = sym_upper.replace(".HK", "").zfill(5)
            sina_symbol = f"hk{hk_code}"
            price_idx, prev_close_idx = 2, 3
        else:
            sina_symbol = f"gb_{sym_upper.lower()}"
            price_idx, prev_close_idx = 1, 5

        url = f"https://hq.sinajs.cn/list={sina_symbol}"
        headers = {
            "Referer": "https://finance.sina.com.cn",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        }
        resp = http_requests.get(url, headers=headers, timeout=10)
        resp.encoding = "gbk"

        match = re.search(r'"(.*?)"', resp.text)
        if not match:
            return None

        fields = match.group(1).split(",")
        if len(fields) <= max(price_idx, prev_close_idx):
            return None

        price = float(fields[price_idx]) if fields[price_idx] else 0
        prev_close = float(fields[prev_close_idx]) if fields[prev_close_idx] else price
        change = price - prev_close
        change_pct = (change / prev_close * 100) if prev_close else 0

        if _is_ashare(sym_upper):
            currency = "CNY"
        elif sym_upper.endswith(".HK"):
            currency = "HKD"
        else:
            currency = "USD"

        return {
            "symbol": sym_upper,
            "name": fields[0],
            "price": round(price, 2),
            "change": round(change, 2),
            "change_percent": round(change_pct, 2),
            "currency": currency,
        }
    except Exception as e:
        logger.warning(f"Sina {symbol}: {e}")
        return None


def _ashare_sina_code(code: str) -> str:
    if code.startswith(("6", "9")):
        return f"sh{code}"
    return f"sz{code}"


def format_price(info: dict) -> str:
    emoji = "🟢" if info["change"] >= 0 else "🔴"
    sign = "+" if info["change"] >= 0 else ""
    return (
        f"{emoji} **{info['name']}** ({info['symbol']})\n"
        f"💰 价格: **{info['price']}** {info['currency']}\n"
        f"📊 涨跌: {sign}{info['change']} ({sign}{info['change_percent']}%)"
    )


# ==== 命令处理 ====

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🤖 **私人交易助理**\n\n"
        "📊 **行情查询**\n"
        "• /price <代码> — 实时价格\n"
        "• /indicator <代码> — 技术指标分析\n\n"
        "🧠 **AI 分析**（需配置 DeepSeek API Key）\n"
        "• /analyze <代码> — AI 分析个股\n"
        "• /market — AI 分析市场情绪\n"
        "• /sector <板块名> — AI 分析板块\n"
        "• /summary — AI 每日市场总结\n\n"
        "📋 **自选股管理**\n"
        "• /add <代码> — 加入自选\n"
        "• /remove <代码> — 移除\n"
        "• /list — 查看自选行情\n\n"
        "📝 **交易记录**\n"
        "• /buy <代码> <价> <股数> — 记录买入\n"
        "• /sell <代码> <价> <股数> — 记录卖出\n"
        "• /profile — 交易画像分析\n\n"
        "🔍 **机会扫描**\n"
        "• /radar — 扫描自选股机会\n"
        "• /review — 复盘自选股表现\n\n"
        "🔔 **提醒设置**\n"
        "• /alert <代码> <价> — 跌破提醒\n"
        "• /alertabove <代码> <价> — 涨破提醒\n"
        "• /alert breakout <代码> — 突破前高提醒\n"
        "• /alert volume <代码> — 放量提醒\n"
        "• /alert rsi <代码> <below|above> — RSI 超卖/超买提醒\n"
        "• /alerts — 查看提醒\n"
        "• /removealert <id> — 删除提醒\n\n"
        "💡 代码示例：600519（茅台）AAPL（苹果）0700.HK（腾讯）"
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await start(update, context)


# ---- 价格查询 ----

async def price(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("❌ 用法：/price <代码>\n例：/price 600519")
        return

    symbol = context.args[0].strip().upper()
    msg = await update.message.reply_text(f"🔍 查询 {symbol} ...")

    info = get_stock_info(symbol)
    if info is None:
        await msg.edit_text(
            f"❌ 没有找到 {symbol}\n"
            f"A股示例：600519（茅台）\n"
            f"美股示例：AAPL（苹果）\n"
            f"港股示例：0700.HK（腾讯）"
        )
        return

    await msg.edit_text(format_price(info), parse_mode="Markdown")


# ---- 技术指标 ----

async def indicator(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("❌ 用法：/indicator <代码>\n例：/indicator 600519")
        return

    symbol = context.args[0].strip().upper()
    msg = await update.message.reply_text(f"📊 计算 {symbol} 技术指标...")

    ind = get_technical_indicators(symbol)
    if ind is None:
        await msg.edit_text(f"❌ 无法获取 {symbol} 的技术指标数据（可能需要更多历史数据）。")
        return

    await msg.edit_text(indicators_to_text(ind), parse_mode="Markdown")


# ---- 自选股管理 ----

async def add_to_watchlist(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("❌ 用法：/add <代码>\n例：/add 600519")
        return

    symbol = context.args[0].strip().upper()
    user_data, all_data, uid = get_user_data(update.effective_user.id)

    if symbol in user_data["watchlist"]:
        await update.message.reply_text(f"📌 {symbol} 已在自选股中。")
        return

    info = get_stock_info(symbol)
    if info is None:
        await update.message.reply_text(f"❌ 没有找到 {symbol}。")
        return

    user_data["watchlist"].append(symbol)
    save_data(all_data)
    await update.message.reply_text(
        f"✅ **{symbol}** ({info['name']}) 已加入自选股！",
        parse_mode="Markdown",
    )


async def remove_from_watchlist(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("❌ 用法：/remove <代码>")
        return

    symbol = context.args[0].strip().upper()
    user_data, all_data, uid = get_user_data(update.effective_user.id)

    if symbol not in user_data["watchlist"]:
        await update.message.reply_text(f"📌 {symbol} 不在自选股中。")
        return

    user_data["watchlist"].remove(symbol)
    save_data(all_data)
    await update.message.reply_text(f"🗑️ {symbol} 已移除。")


async def list_watchlist(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_data, _, _ = get_user_data(update.effective_user.id)

    if not user_data["watchlist"]:
        await update.message.reply_text("📭 自选股列表为空。使用 /add <代码> 添加。")
        return

    msg = await update.message.reply_text("🔄 获取行情...")
    lines = ["📋 **我的自选股**\n"]
    for symbol in user_data["watchlist"]:
        info = get_stock_info(symbol)
        if info:
            emoji = "🟢" if info["change"] >= 0 else "🔴"
            sign = "+" if info["change"] >= 0 else ""
            lines.append(f"{emoji} **{info['symbol']}** — {info['price']} ({sign}{info['change_percent']}%)")
        else:
            lines.append(f"❌ **{symbol}** — 查询失败")

    await msg.edit_text("\n".join(lines), parse_mode="Markdown")


# ---- AI 分析 ----

async def analyze(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("❌ 用法：/analyze <代码>\n例：/analyze 600519")
        return

    symbol = context.args[0].strip().upper()
    await update.message.reply_text(
        f"🧠 **AI 正在分析 {symbol} ...**\n"
        "获取技术指标并调用 DeepSeek API，可能需要十几秒，请稍候。"
    )

    ind = get_technical_indicators(symbol)
    if ind is None:
        await update.message.reply_text(f"❌ 无法获取 {symbol} 的数据。")
        return

    # 先发技术指标概览
    indicator_text = indicators_to_text(ind, brief=True)

    # 再发 AI 分析
    ai_text = ai_analyze_stock(DEEPSEEK_KEY, symbol, ind)

    await update.message.reply_text(
        f"**📊 技术指标概览**\n{indicator_text}\n\n"
        f"**🧠 AI 分析**\n{ai_text}",
        parse_mode="Markdown",
    )


async def analyze_sector(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("❌ 用法：/sector <板块名>\n例：/sector 半导体")
        return

    sector = " ".join(context.args)
    await update.message.reply_text(f"🧠 **AI 分析板块：{sector}** ...")

    ai_text = ai_analyze_sector(DEEPSEEK_KEY, sector)
    await update.message.reply_text(f"**🧠 {sector} 板块分析**\n\n{ai_text}", parse_mode="Markdown")


async def analyze_market(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_data, _, _ = get_user_data(update.effective_user.id)
    if not user_data["watchlist"]:
        await update.message.reply_text("📭 自选股列表为空，无法分析市场。\n先用 /add 添加自选股。")
        return

    await update.message.reply_text("🧠 **AI 分析市场情绪中...** 获取自选股数据...")

    indicators = []
    for symbol in user_data["watchlist"]:
        ind = get_technical_indicators(symbol, days=30)
        if ind:
            indicators.append(ind)

    if not indicators:
        await update.message.reply_text("❌ 无法获取市场数据。")
        return

    ai_text = ai_analyze_market(DEEPSEEK_KEY, indicators)
    await update.message.reply_text(f"**🧠 市场情绪分析**\n\n{ai_text}", parse_mode="Markdown")


# ---- 交易记录 ----

async def buy(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """记录买入：/buy <代码> <价格> <股数>"""
    if len(context.args) < 3:
        await update.message.reply_text("❌ 用法：/buy <代码> <价格> <股数>\n例：/buy 600519 1300 100")
        return
    symbol = context.args[0].strip().upper()
    try:
        price = float(context.args[1])
        shares = int(context.args[2])
    except ValueError:
        await update.message.reply_text("❌ 价格和股数必须是数字。")
        return
    info = get_stock_info(symbol)
    if info is None:
        await update.message.reply_text(f"❌ 没有找到 {symbol}。")
        return
    user_data, all_data, uid = get_user_data(update.effective_user.id)
    trade = {
        "symbol": symbol, "action": "buy", "price": price,
        "shares": shares, "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "pnl": None,
    }
    user_data["trades"].append(trade)
    save_data(all_data)
    await update.message.reply_text(
        f"✅ 已记录买入：**{symbol}** × {shares}股 @ {price}\n"
        f"总成本: {price * shares:.2f}",
        parse_mode="Markdown",
    )


async def sell(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """记录卖出：/sell <代码> <价格> <股数>"""
    if len(context.args) < 3:
        await update.message.reply_text("❌ 用法：/sell <代码> <价格> <股数>\n例：/sell 600519 1350 100")
        return
    symbol = context.args[0].strip().upper()
    try:
        price = float(context.args[1])
        shares = int(context.args[2])
    except ValueError:
        await update.message.reply_text("❌ 价格和股数必须是数字。")
        return
    user_data, all_data, uid = get_user_data(update.effective_user.id)

    # 查找对应的买入记录（先进先出）
    buy_cost = 0
    remaining = shares
    for t in reversed(user_data["trades"]):
        if t["symbol"] == symbol and t["action"] == "buy" and t.get("pnl") is None:
            matched = min(remaining, t["shares"])
            buy_cost += matched * t["price"]
            remaining -= matched
            if remaining <= 0:
                break

    if remaining > 0:
        # 没有找到匹配的买入记录
        buy_cost = price * shares

    pnl = (price - buy_cost / shares) * shares if buy_cost else 0
    pnl_pct = (price / (buy_cost / shares) - 1) * 100 if buy_cost else 0

    trade = {
        "symbol": symbol, "action": "sell", "price": price,
        "shares": shares, "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "pnl": round(pnl, 2),
    }
    user_data["trades"].append(trade)
    save_data(all_data)

    emoji = "🟢" if pnl >= 0 else "🔴"
    await update.message.reply_text(
        f"{emoji} 已记录卖出：**{symbol}** × {shares}股 @ {price}\n"
        f"盈亏: {pnl:+.2f}（{pnl_pct:+.2f}%）",
        parse_mode="Markdown",
    )


async def profile(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """查看交易画像"""
    user_data, _, _ = get_user_data(update.effective_user.id)
    text = analyze_trade_behavior(user_data.get("trades", []))
    await update.message.reply_text(text, parse_mode="Markdown")


async def daily_summary(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """生成每日市场总结"""
    user_data, _, _ = get_user_data(update.effective_user.id)
    await update.message.reply_text("📊 **生成每日市场总结中...** 需要获取指数和自选股数据。")
    text = generate_daily_summary(DEEPSEEK_KEY, user_data.get("watchlist", []))
    # 追加指数行情
    indices_text = get_market_indices_text()
    full = f"{indices_text}\n\n**🧠 AI 市场总结**\n{text}"
    await update.message.reply_text(full, parse_mode="Markdown")


# ---- 每日市场总结推送（定时任务）----

async def daily_summary_push(context: ContextTypes.DEFAULT_TYPE):
    """定时推送每日市场总结给所有用户"""
    data = load_data()
    sent = 0
    for uid_str, ud in data.items():
        wl = ud.get("watchlist", [])
        if not wl:
            continue
        try:
            indices_text = get_market_indices_text()
            ai_text = generate_daily_summary(DEEPSEEK_KEY, wl)
            full = f"{indices_text}\n\n**🧠 AI 市场总结**\n{ai_text}"
            await context.bot.send_message(chat_id=int(uid_str), text=full, parse_mode="Markdown")
            sent += 1
        except Exception as e:
            logger.error(f"推送总结给 {uid_str} 失败: {e}")
    logger.info(f"每日总结已推送 {sent} 人")


# ---- 机会扫描 / 雷达 ----

async def radar(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_data, _, _ = get_user_data(update.effective_user.id)
    if not user_data["watchlist"]:
        await update.message.reply_text("📭 自选股列表为空。\n先用 /add 添加自选股，然后 /radar 扫描。")
        return

    msg = await update.message.reply_text("🔍 **扫描自选股中...** 请稍候（每只股需几秒）。")

    results = scan_opportunities(user_data["watchlist"])
    text = format_scan_results(results)

    await msg.edit_text(text, parse_mode="Markdown")


# ---- 复盘 ----

async def review(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """复盘：自选股今日表现总结 + AI 点评"""
    user_data, _, _ = get_user_data(update.effective_user.id)

    if not user_data["watchlist"]:
        await update.message.reply_text("📭 自选股列表为空。")
        return

    msg = await update.message.reply_text("📋 **生成复盘报告中...**")

    lines = [f"📋 **复盘报告** — {datetime.now().strftime('%Y-%m-%d')}\n"]
    gainers, losers = [], []

    for symbol in user_data["watchlist"]:
        info = get_stock_info(symbol)
        if info:
            emoji = "🟢" if info["change"] >= 0 else "🔴"
            sign = "+" if info["change"] >= 0 else ""
            line = (
                f"{emoji} **{info['symbol']}** ({info['name']}): "
                f"{info['price']} {info['currency']} | {sign}{info['change']} ({sign}{info['change_percent']}%)"
            )
            lines.append(line)
            if info["change"] >= 0:
                gainers.append(info)
            else:
                losers.append(info)

    # 统计摘要
    total = len(user_data["watchlist"])
    up, down = len(gainers), len(losers)
    lines.insert(1, f"📊 总计 {total} 只 | 🟢 {up} 只上涨 | 🔴 {down} 只下跌\n")

    text = "\n".join(lines)
    await msg.edit_text(text, parse_mode="Markdown")

    # 如果有 DeepSeek Key，追加 AI 点评
    if DEEPSEEK_KEY and (gainers or losers):
        summary = []
        for g in gainers[:3]:
            summary.append(f"上涨: {g['symbol']} +{g['change_percent']}%")
        for l in losers[:3]:
            summary.append(f"下跌: {l['symbol']} {l['change_percent']}%")

        prompt = (
            f"今日复盘：\n"
            + "\n".join(summary)
            + "\n\n请给出简短点评（200字以内），包括明日关注要点。"
        )
        from analysis import call_deepseek
        ai_review = call_deepseek(
            DEEPSEEK_KEY,
            "你是一位专业的股票复盘助手。给出简短、实用的复盘点评。",
            prompt,
        )
        if ai_review:
            await update.message.reply_text(
                f"**🧠 AI 复盘点评**\n\n{ai_review}",
                parse_mode="Markdown",
            )


# ---- 价格提醒 ----

async def set_alert_below(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if len(context.args) < 2:
        await update.message.reply_text("❌ 用法：/alert <代码> <价格>\n例：/alert 600519 1200")
        return

    symbol = context.args[0].strip().upper()
    try:
        target_price = float(context.args[1])
    except ValueError:
        await update.message.reply_text("❌ 价格必须是数字。")
        return

    info = get_stock_info(symbol)
    if info is None:
        await update.message.reply_text(f"❌ 没有找到 {symbol}。")
        return

    user_data, all_data, uid = get_user_data(update.effective_user.id)
    alert_id = len(user_data["alerts"]) + len(user_data.get("smart_alerts", [])) + 1

    user_data["alerts"].append({
        "id": alert_id,
        "symbol": symbol.upper(),
        "direction": "below",
        "target": target_price,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    })
    save_data(all_data)

    await update.message.reply_text(
        f"✅ 已设置提醒：当 **{symbol}** 跌到 **{target_price}** 以下时通知你。",
        parse_mode="Markdown",
    )


async def set_alert_above(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if len(context.args) < 2:
        await update.message.reply_text("❌ 用法：/alertabove <代码> <价格>\n例：/alertabove 600519 1500")
        return

    symbol = context.args[0].strip().upper()
    try:
        target_price = float(context.args[1])
    except ValueError:
        await update.message.reply_text("❌ 价格必须是数字。")
        return

    info = get_stock_info(symbol)
    if info is None:
        await update.message.reply_text(f"❌ 没有找到 {symbol}。")
        return

    user_data, all_data, uid = get_user_data(update.effective_user.id)
    alert_id = len(user_data["alerts"]) + len(user_data.get("smart_alerts", [])) + 1

    user_data["alerts"].append({
        "id": alert_id,
        "symbol": symbol.upper(),
        "direction": "above",
        "target": target_price,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    })
    save_data(all_data)

    await update.message.reply_text(
        f"✅ 已设置提醒：当 **{symbol}** 涨到 **{target_price}** 以上时通知你。",
        parse_mode="Markdown",
    )


# ---- 智能提醒 ----

async def set_smart_alert(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """设置智能提醒，格式：/alert <breakout|volume|rsi> <代码> [参数]"""
    if len(context.args) < 2:
        await update.message.reply_text(
            "❌ 智能提醒用法：\n"
            "• /alert breakout <代码> — 突破前高提醒\n"
            "• /alert volume <代码> — 放量提醒\n"
            "• /alert rsi <代码> below — RSI 超卖提醒\n"
            "• /alert rsi <代码> above — RSI 超买提醒\n"
            "例：/alert breakout 600519"
        )
        return

    alert_type = context.args[0].lower()
    symbol = context.args[1].strip().upper()

    valid_types = {"breakout", "volume", "rsi"}
    if alert_type not in valid_types:
        await update.message.reply_text(f"❌ 不支持的提醒类型：{alert_type}\n支持：breakout, volume, rsi")
        return

    # 验证股票
    info = get_stock_info(symbol)
    if info is None:
        await update.message.reply_text(f"❌ 没有找到 {symbol}。")
        return

    params = {}
    if alert_type == "rsi":
        if len(context.args) >= 3:
            direction = context.args[2].lower()
            if direction not in ("below", "above"):
                await update.message.reply_text("❌ RSI 方向参数：below（超卖）或 above（超买）")
                return
            params["direction"] = direction
        else:
            params["direction"] = "below"

    user_data, all_data, uid = get_user_data(update.effective_user.id)
    if "smart_alerts" not in user_data:
        user_data["smart_alerts"] = []

    alert_id = len(user_data["alerts"]) + len(user_data["smart_alerts"]) + 1

    user_data["smart_alerts"].append({
        "id": alert_id,
        "smart_type": alert_type,
        "symbol": symbol.upper(),
        "params": params,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    })
    save_data(all_data)

    type_names = {"breakout": "突破前高", "volume": "放量", "rsi": "RSI 超卖/超买"}
    await update.message.reply_text(
        f"✅ 已设置智能提醒：**{type_names[alert_type]}** — {symbol}",
        parse_mode="Markdown",
    )


async def list_alerts(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_data, _, _ = get_user_data(update.effective_user.id)

    alerts = user_data.get("alerts", [])
    smart_alerts = user_data.get("smart_alerts", [])

    if not alerts and not smart_alerts:
        await update.message.reply_text(
            "📭 没有提醒。\n"
            "价格提醒：/alert <代码> <价格>\n"
            "智能提醒：/alert breakout <代码>"
        )
        return

    lines = ["🔔 **我的提醒列表**\n"]
    for a in alerts:
        direction_text = "📉 跌到" if a["direction"] == "below" else "📈 涨到"
        lines.append(f"`{a['id']}.` **{a['symbol']}** {direction_text} **{a['target']}**（{a['created_at']}）")

    type_names = {"breakout": "突破前高", "volume": "放量", "rsi": "RSI"}
    for a in smart_alerts:
        extra = ""
        if a.get("params", {}).get("direction"):
            extra = f"（{a['params']['direction']}）"
        lines.append(f"`{a['id']}.` 🤖 **{a['symbol']}** {type_names.get(a['smart_type'], a['smart_type'])}{extra}（{a['created_at']}）")

    lines.append("\n💡 /removealert <id> 删除提醒")

    await update.message.reply_text("\n".join(lines), parse_mode="Markdown")


async def remove_alert(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("❌ 用法：/removealert <ID>")
        return

    try:
        alert_id = int(context.args[0])
    except ValueError:
        await update.message.reply_text("❌ ID 必须是数字。")
        return

    user_data, all_data, uid = get_user_data(update.effective_user.id)

    # 从普通提醒中查找
    for i, a in enumerate(user_data["alerts"]):
        if a["id"] == alert_id:
            removed = user_data["alerts"].pop(i)
            save_data(all_data)
            await update.message.reply_text(f"🗑️ 已删除提醒：{removed['symbol']}")
            return

    # 从智能提醒中查找
    for i, a in enumerate(user_data.get("smart_alerts", [])):
        if a["id"] == alert_id:
            removed = user_data["smart_alerts"].pop(i)
            save_data(all_data)
            await update.message.reply_text(f"🗑️ 已删除智能提醒：{removed['symbol']}")
            return

    await update.message.reply_text(f"❌ 没有找到 ID 为 {alert_id} 的提醒。")


# ---- 后台提醒检查 ----

async def check_alerts_job(context: ContextTypes.DEFAULT_TYPE):
    """定时任务：检查价格提醒和智能提醒"""
    data = load_data()
    if not data:
        return

    triggered = []

    for uid_str, user_data in data.items():
        uid = int(uid_str)
        remaining_alerts = []

        # 检查普通价格提醒
        for alert in user_data.get("alerts", []):
            try:
                info = get_stock_info(alert["symbol"])
                if info is None:
                    remaining_alerts.append(alert)
                    continue

                price = info["price"]
                should_trigger = False
                if alert["direction"] == "below" and price < alert["target"]:
                    should_trigger = True
                elif alert["direction"] == "above" and price > alert["target"]:
                    should_trigger = True

                if should_trigger:
                    triggered.append((uid, alert, info, "price"))
                else:
                    remaining_alerts.append(alert)
            except Exception as e:
                logger.error(f"检查提醒出错: {e}")
                remaining_alerts.append(alert)

        user_data["alerts"] = remaining_alerts

        # 检查智能提醒
        remaining_smart = []
        for alert in user_data.get("smart_alerts", []):
            try:
                from analysis import get_technical_indicators

                ind = get_technical_indicators(alert["symbol"], days=60)
                if ind is None:
                    remaining_smart.append(alert)
                    continue

                alert_type = alert["smart_type"]
                message = None

                if alert_type == "breakout":
                    high = ind.get("high_20d")
                    if high and ind["price"] >= high:
                        message = (
                            f"🚀 **突破前高！**\n\n"
                            f"{alert['symbol']} 当前 **{ind['price']}** "
                            f"已突破20日高点 **{high}**。"
                        )
                elif alert_type == "volume":
                    vol = ind["volume"]
                    if vol["ratio"] and vol["ratio"] > 1.8:
                        message = (
                            f"🔥 **放量提醒！**\n\n"
                            f"{alert['symbol']} 量比 **{vol['ratio']}**，"
                            f"成交量 {_fmt_vol(vol['current'])}。"
                            f" 当前 **{ind['price']}**（{ind['change_pct']}%）"
                        )
                elif alert_type == "rsi":
                    rsi_val = ind["rsi"]["value"]
                    direction = alert.get("params", {}).get("direction", "below")
                    if direction == "below" and rsi_val is not None and rsi_val < 30:
                        message = (
                            f"💡 **RSI 超卖提醒！**\n\n"
                            f"{alert['symbol']} RSI(14) **{rsi_val}**，进入超卖区。\n"
                            f"当前 **{ind['price']}**，可能存在反弹机会。"
                        )
                    elif direction == "above" and rsi_val is not None and rsi_val > 70:
                        message = (
                            f"⚠️ **RSI 超买提醒！**\n\n"
                            f"{alert['symbol']} RSI(14) **{rsi_val}**，进入超买区。\n"
                            f"当前 **{ind['price']}**，注意回调风险。"
                        )

                if message:
                    triggered.append((uid, alert, {"price": ind["price"]}, f"smart_{alert_type}"))
                    # 发送通知
                    try:
                        await context.bot.send_message(chat_id=uid, text=message, parse_mode="Markdown")
                    except Exception as e:
                        logger.error(f"发送智能提醒失败: {e}")
                else:
                    remaining_smart.append(alert)
            except Exception as e:
                logger.error(f"检查智能提醒出错: {e}")
                remaining_smart.append(alert)

        user_data["smart_alerts"] = remaining_smart

    # 保存被触发后更新过的数据
    if triggered:
        save_data(data)

    # 发送普通价格提醒
    for uid, alert, info, atype in triggered:
        if atype == "price":
            try:
                direction_text = "跌至" if alert["direction"] == "below" else "涨至"
                sign = "+" if info.get("change", 0) >= 0 else ""
                message = (
                    f"🚨 **提醒触发！**\n\n"
                    f"**{alert['symbol']}** 当前 **{info['price']}**\n"
                    f"📌 目标：{direction_text} {alert['target']}"
                )
                await context.bot.send_message(chat_id=uid, text=message, parse_mode="Markdown")
            except Exception as e:
                logger.error(f"发送通知失败: {e}")


# ==== 主程序 ====

async def alert_dispatcher(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    统一 /alert 命令分发：根据参数判断是价格提醒还是智能提醒。
    如果第一个参数是 breakout/volume/rsi → 智能提醒
    否则 → 价格提醒（跌破）
    """
    if not context.args:
        await update.message.reply_text(
            "❌ 用法：\n"
            "• /alert <代码> <价格> — 跌破提醒\n"
            "• /alert breakout <代码> — 突破前高提醒\n"
            "• /alert volume <代码> — 放量提醒\n"
            "• /alert rsi <代码> below — RSI 超卖提醒"
        )
        return

    first = context.args[0].lower()
    if first in ("breakout", "volume", "rsi"):
        await set_smart_alert(update, context)
    else:
        await set_alert_below(update, context)


def main():
    if not BOT_TOKEN:
        print("❌ 未设置 BOT_TOKEN，请检查 .env 文件。")
        return

    # Python 3.14 兼容
    try:
        asyncio.get_event_loop()
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())

    print("🤖 私人交易助理 Bot 启动中...")
    if not DEEPSEEK_KEY:
        print("⚠️  未配置 DEEPSEEK_API_KEY，AI 分析功能不可用。")
        print("   如需使用请在 .env 中添加 DEEPSEEK_API_KEY=你的Key")

    app = Application.builder().token(BOT_TOKEN).build()

    # 注册命令
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("price", price))
    app.add_handler(CommandHandler("indicator", indicator))
    app.add_handler(CommandHandler("add", add_to_watchlist))
    app.add_handler(CommandHandler("remove", remove_from_watchlist))
    app.add_handler(CommandHandler("list", list_watchlist))
    app.add_handler(CommandHandler("analyze", analyze))
    app.add_handler(CommandHandler("sector", analyze_sector))
    app.add_handler(CommandHandler("market", analyze_market))
    app.add_handler(CommandHandler("radar", radar))
    app.add_handler(CommandHandler("review", review))
    app.add_handler(CommandHandler("alert", alert_dispatcher))
    app.add_handler(CommandHandler("alertabove", set_alert_above))
    app.add_handler(CommandHandler("alerts", list_alerts))
    app.add_handler(CommandHandler("removealert", remove_alert))
    app.add_handler(CommandHandler("buy", buy))
    app.add_handler(CommandHandler("sell", sell))
    app.add_handler(CommandHandler("profile", profile))
    app.add_handler(CommandHandler("summary", daily_summary))

    # 定时检查提醒（每 120 秒减轻 API 压力）
    app.job_queue.run_repeating(check_alerts_job, interval=120, first=60)

    # 每日市场总结推送（交易日 15:30）
    app.job_queue.run_daily(daily_summary_push, time=time(hour=15, minute=30))

    print("✅ Bot 已启动！去 Telegram 上试试看吧。")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
