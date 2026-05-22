# 私人交易助理 Telegram Bot

一个综合性的 Telegram 股票机器人，支持 A 股、美股、港股。
功能覆盖行情查询、技术分析、AI 智能分析、机会扫描和价格提醒。

## 功能总览

### 📊 行情查询
- `/price <代码>` — 实时股价
- `/indicator <代码>` — 技术指标（RSI, MACD, 均线, 布林带, 量比）

### 🧠 AI 分析（需 DeepSeek API Key）
- `/analyze <代码>` — AI 深度分析个股
- `/sector <板块名>` — AI 分析板块机会
- `/market` — AI 分析市场情绪

### 📋 自选股管理
- `/add <代码>` — 加入自选
- `/remove <代码>` — 移除
- `/list` — 查看自选行情

### 🔍 机会扫描
- `/radar` — 扫描自选股，评分排序交易机会
- `/review` — 复盘自选股表现（含 AI 点评）

### 🔔 提醒系统
- `/alert <代码> <价格>` — 跌破提醒
- `/alertabove <代码> <价格>` — 涨破提醒
- `/alert breakout <代码>` — 突破前高提醒
- `/alert volume <代码>` — 放量提醒
- `/alert rsi <代码> below|above` — RSI 超卖/超买提醒
- `/alerts` — 查看所有提醒
- `/removealert <id>` — 删除提醒

## 快速开始

### 1. 创建 Telegram Bot
1. 打开 Telegram，搜索 [@BotFather](https://t.me/BotFather)
2. 发送 `/newbot`，设置名称，拿到 Token

### 2. 配置
```bash
copy .env.example .env
```
编辑 `.env`：
```
BOT_TOKEN=你的Token
# AI 分析需要（可选）：https://platform.deepseek.com
DEEPSEEK_API_KEY=你的DeepSeekKey
```

### 3. 安装 & 启动
```bash
pip install -r requirements.txt
python stock_bot.py
```

## 股票代码示例

### A 股（直接输入 6 位代码）
| 公司 | 代码 |
|------|------|
| 贵州茅台 | 600519 |
| 宁德时代 | 300750 |
| 中国平安 | 601318 |
| 招商银行 | 600036 |
| 平安银行 | 000001 |

### 美股
| 公司 | 代码 |
|------|------|
| 苹果 | AAPL |
| 特斯拉 | TSLA |
| 英伟达 | NVDA |

### 港股
| 公司 | 代码 |
|------|------|
| 腾讯 | 0700.HK |
| 阿里巴巴 | 9988.HK |

## 技术说明

- **数据源**: yfinance + 新浪财经实时行情 + 东方财富历史K线（A股）
- **技术指标**: RSI(14), MACD, 均线(MA5/10/20/60), 布林带, 量比
- **AI 引擎**: DeepSeek API（OpenAI 兼容接口）
- **提醒检查**: 每 120 秒后台运行
- **存储**: JSON 文件（无需数据库）
