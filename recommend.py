# -*- coding: utf-8 -*-
"""
台股四條件通報系統(手動觸發版)
================================
執行方式:
    python recommend.py            # 直接執行掃描
    python recommend.py 推薦股票    # 同上(語意化指令)

四項通報條件:
    條件一:大盤/ETF 日KD之K值 < 30(超賣)
    條件二:個股 週K收盤價由下往上站上週20MA,且週成交量增加
    條件三:個股 日K最低價「首次」觸及/跌破 日20MA
    條件四:個股 日K最低價「首次」觸及/跌破 日60MA(季線)

資料來源:Yahoo Finance(yfinance),免費來源、偶有延遲缺漏屬正常。
本程式僅為技術訊號提醒,非投資建議。
"""

import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    print("缺少 yfinance 套件,請先安裝: pip install yfinance")
    sys.exit(1)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")

# 抓取天數:60MA + 緩衝;週線 20MA 需要約 20 週 → 抓 400 個交易日最保險
FETCH_PERIOD = "2y"
BATCH_SIZE = 40          # yfinance 批次下載大小
BATCH_SLEEP = 1.0        # 批次間隔秒數,避免被限流


# ---------------------------------------------------------------------------
# 指標計算
# ---------------------------------------------------------------------------
def calc_kd(df: pd.DataFrame, rsv_period=9, k_smooth=3, d_smooth=3):
    """計算 KD(9,3,3)。台股常用演算法:
    RSV = (C - L9) / (H9 - L9) * 100
    K = (k_smooth-1)/k_smooth * K_prev + 1/k_smooth * RSV   (即 2/3*K + 1/3*RSV)
    D = (d_smooth-1)/d_smooth * D_prev + 1/d_smooth * K
    初始 K、D 以 50 起算。
    回傳 (K序列, D序列)
    """
    low_min = df["Low"].rolling(rsv_period).min()
    high_max = df["High"].rolling(rsv_period).max()
    rng = (high_max - low_min).replace(0, np.nan)
    rsv = (df["Close"] - low_min) / rng * 100

    k_vals, d_vals = [], []
    k, d = 50.0, 50.0
    for r in rsv:
        if np.isnan(r):
            k_vals.append(np.nan)
            d_vals.append(np.nan)
            continue
        k = (k_smooth - 1) / k_smooth * k + 1 / k_smooth * r
        d = (d_smooth - 1) / d_smooth * d + 1 / d_smooth * k
        k_vals.append(k)
        d_vals.append(d)
    return pd.Series(k_vals, index=df.index), pd.Series(d_vals, index=df.index)


def to_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """日K轉週K(以週五為結算)。最新未收完的週也會納入(視為進行中的週K棒)。"""
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    wk = df.resample("W-FRI").agg(agg).dropna(subset=["Close"])
    return wk


# ---------------------------------------------------------------------------
# 四條件判斷(各自吃整理好的 df,回傳 None 或說明文字)
# ---------------------------------------------------------------------------
def check_cond1_kd(df_daily, kd_params):
    """條件一:日KD K值 < 門檻"""
    if len(df_daily) < kd_params["rsv_period"] + 10:
        return None
    k, _ = calc_kd(df_daily, kd_params["rsv_period"],
                   kd_params["k_smooth"], kd_params["d_smooth"])
    latest_k = k.iloc[-1]
    if np.isnan(latest_k):
        return None
    if latest_k < kd_params["k_threshold"]:
        return f"K值 {latest_k:.1f},已進入超賣區間(<{kd_params['k_threshold']})"
    return None


def check_cond2_weekly_ma(df_daily, params):
    """條件二:最新週K收盤由下往上穿越/站上週20MA,且量增"""
    wk = to_weekly(df_daily)
    n = params["weekly_ma"]
    if len(wk) < n + 2:
        return None
    ma = wk["Close"].rolling(n).mean()

    c_now, c_prev = wk["Close"].iloc[-1], wk["Close"].iloc[-2]
    ma_now, ma_prev = ma.iloc[-1], ma.iloc[-2]
    if np.isnan(ma_now) or np.isnan(ma_prev):
        return None

    crossed = (c_prev < ma_prev) and (c_now >= ma_now)
    if not crossed:
        return None

    v_now, v_prev = wk["Volume"].iloc[-1], wk["Volume"].iloc[-2]
    if params.get("volume_compare", "prev_week") == "avg":
        w = params.get("volume_avg_weeks", 4)
        base = wk["Volume"].iloc[-(w + 1):-1].mean()
        label = f"近{w}週均量"
    else:
        base = v_prev
        label = "前週量"
    if base <= 0 or np.isnan(base):
        return None
    if v_now > base:
        pct = (v_now / base - 1) * 100
        return f"週收盤 {c_now:.2f} 站上週{n}MA({ma_now:.2f}),本週量較{label}增加 {pct:.0f}%"
    return None


def _check_first_touch_ma(df_daily, n):
    """條件三/四共用:最新日K最低價觸及/跌破 nMA,且前一日最低價仍在 nMA 之上(首次觸及)"""
    if len(df_daily) < n + 2:
        return None
    ma = df_daily["Close"].rolling(n).mean()
    low_now, low_prev = df_daily["Low"].iloc[-1], df_daily["Low"].iloc[-2]
    ma_now, ma_prev = ma.iloc[-1], ma.iloc[-2]
    if np.isnan(ma_now) or np.isnan(ma_prev):
        return None
    if (low_now <= ma_now) and (low_prev > ma_prev):
        close_now = df_daily["Close"].iloc[-1]
        state = "跌破" if close_now < ma_now else "觸及"
        return (f"當日最低 {low_now:.2f} {state}日{n}MA({ma_now:.2f}),"
                f"前一日仍在均線上方")
    return None


# ---------------------------------------------------------------------------
# 資料抓取
# ---------------------------------------------------------------------------
def fetch_batch(tickers):
    """批次下載日K資料,回傳 {ticker: DataFrame}(欄位 Open/High/Low/Close/Volume)"""
    out = {}
    for i in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[i:i + BATCH_SIZE]
        try:
            raw = yf.download(batch, period=FETCH_PERIOD, interval="1d",
                              group_by="ticker", auto_adjust=False,
                              progress=False, threads=True)
        except Exception as e:
            print(f"  [警告] 批次下載失敗: {e}")
            continue
        for t in batch:
            try:
                df = raw[t] if len(batch) > 1 else raw
                df = df.dropna(subset=["Close"])
                if len(df) > 0:
                    out[t] = df[["Open", "High", "Low", "Close", "Volume"]].copy()
            except (KeyError, TypeError):
                pass
        done = min(i + BATCH_SIZE, len(tickers))
        print(f"  已下載 {done}/{len(tickers)} 檔…")
        if i + BATCH_SIZE < len(tickers):
            time.sleep(BATCH_SLEEP)
    return out


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    etfs = cfg["etf_targets"]
    stocks = cfg["stock_targets"]
    kd_params = cfg["kd_params"]
    c2 = cfg["condition2_params"]
    n3 = cfg["condition3_params"]["daily_ma"]
    n4 = cfg["condition4_params"]["daily_ma"]

    now = datetime.now()
    print("=" * 60)
    print(f"台股四條件通報系統  執行時間:{now:%Y-%m-%d %H:%M}")
    print(f"監控:ETF {len(etfs)} 檔 / 個股 {len(stocks)} 檔")
    print("=" * 60)

    print("\n[1/3] 下載 ETF 資料…")
    etf_data = fetch_batch(list(etfs))
    print("\n[2/3] 下載個股資料…")
    stock_data = fetch_batch(list(stocks))

    print("\n[3/3] 計算指標與條件…\n")
    r1, r2, r3, r4 = [], [], [], []
    failed = []

    for t, name in etfs.items():
        df = etf_data.get(t)
        if df is None:
            failed.append(f"{t} {name}")
            continue
        msg = check_cond1_kd(df, kd_params)
        if msg:
            r1.append((t, name, msg))

    for t, name in stocks.items():
        df = stock_data.get(t)
        if df is None:
            failed.append(f"{t} {name}")
            continue
        m2 = check_cond2_weekly_ma(df, c2)
        if m2:
            r2.append((t, name, m2))
        m3 = _check_first_touch_ma(df, n3)
        if m3:
            r3.append((t, name, m3))
        m4 = _check_first_touch_ma(df, n4)
        if m4:
            r4.append((t, name, m4))

    # ---- 組報告 ----
    lines = []
    lines.append(f"台股四條件通報  資料時間:{now:%Y-%m-%d %H:%M}")
    lines.append("(資料來源:Yahoo Finance,可能有延遲;僅為技術訊號提醒,非投資建議)")
    lines.append("")

    def section(title, rows):
        lines.append(title)
        if rows:
            for t, name, msg in rows:
                code = t.replace(".TW", "").replace(".TWO", "")
                lines.append(f"•  {code} {name} — {msg}")
        else:
            lines.append("•  本次無符合標的")
        lines.append("")

    section(f"【條件一:大盤/ETF KD < {kd_params['k_threshold']}】", r1)
    section("【條件二:週K站上週20MA且量增】", r2)
    section(f"【條件三:日K跌至日{n3}MA(首次觸及)】", r3)
    section(f"【條件四:日K跌至日{n4}MA/季線(首次觸及)】", r4)

    if failed:
        lines.append(f"※ 下載失敗 {len(failed)} 檔:{'、'.join(failed[:10])}"
                     + ("…" if len(failed) > 10 else ""))

    report = "\n".join(lines)
    print(report)

    fname = os.path.join(BASE_DIR, f"report_{now:%Y%m%d_%H%M}.txt")
    with open(fname, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n報告已存檔:{fname}")


if __name__ == "__main__":
    # 支援 `python recommend.py 推薦股票` 或直接執行
    run()
