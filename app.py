# -*- coding: utf-8 -*-
"""
台股四條件通報系統 — 網頁版(Streamlit)
部署於 Streamlit Community Cloud,任何人開網址即可使用。
僅為技術訊號提醒,非投資建議。
"""
import json
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

TAIPEI = ZoneInfo("Asia/Taipei")

import pandas as pd
import streamlit as st
import yfinance as yf

# 重用桌面版已驗證過的計算邏輯
from recommend import (
    calc_kd, check_cond1_kd, check_cond2_weekly_ma, _check_first_touch_ma,
    FETCH_PERIOD,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BATCH_SIZE = 40

st.set_page_config(page_title="台股四條件通報系統", page_icon="📈", layout="wide")


# ---------------------------------------------------------------------------
# 資料載入
# ---------------------------------------------------------------------------
@st.cache_data(ttl=86400)
def load_config():
    with open(os.path.join(BASE_DIR, "config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_all(tickers: tuple):
    """批次抓日K。cache 30 分鐘:多人同時使用不會重複抓,也降低被 Yahoo 限流的機率。
    回傳 ({ticker: DataFrame}, 失敗清單)"""
    out, failed = {}, []
    tickers = list(tickers)
    prog = st.progress(0.0, text="下載資料中…")
    for i in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[i:i + BATCH_SIZE]
        try:
            raw = yf.download(batch, period=FETCH_PERIOD, interval="1d",
                              group_by="ticker", auto_adjust=False,
                              progress=False, threads=True)
        except Exception:
            failed.extend(batch)
            continue
        for t in batch:
            try:
                df = raw[t] if len(batch) > 1 else raw
                df = df.dropna(subset=["Close"])
                if len(df) > 30:
                    out[t] = df[["Open", "High", "Low", "Close", "Volume"]].copy()
                else:
                    failed.append(t)
            except (KeyError, TypeError):
                failed.append(t)
        done = min(i + BATCH_SIZE, len(tickers))
        prog.progress(done / len(tickers), text=f"下載資料中… {done}/{len(tickers)} 檔")
        if i + BATCH_SIZE < len(tickers):
            time.sleep(1.0)
    prog.empty()
    return out, failed


def scan(cfg):
    etfs, stocks = cfg["etf_targets"], cfg["stock_targets"]
    kd_params = cfg["kd_params"]
    c2 = cfg["condition2_params"]
    n3 = cfg["condition3_params"]["daily_ma"]
    n4 = cfg["condition4_params"]["daily_ma"]

    all_tickers = tuple(list(etfs) + list(stocks))
    data, failed = fetch_all(all_tickers)

    r1, r2, r3, r4 = [], [], [], []
    status = st.status("計算指標與條件中…", expanded=False)
    for t, name in etfs.items():
        df = data.get(t)
        if df is None:
            continue
        m = check_cond1_kd(df, kd_params)
        if m:
            r1.append((t, name, m))
    for t, name in stocks.items():
        df = data.get(t)
        if df is None:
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
    status.update(label="計算完成", state="complete")

    name_map = {**etfs, **stocks}
    failed_names = [f"{t.replace('.TW','').replace('.TWO','')} {name_map.get(t,'')}"
                    for t in failed]
    return r1, r2, r3, r4, failed_names


# ---------------------------------------------------------------------------
# 畫面
# ---------------------------------------------------------------------------
def rows_to_df(rows):
    return pd.DataFrame(
        [{"代號": t.replace(".TW", "").replace(".TWO", ""), "名稱": n, "說明": m}
         for t, n, m in rows]
    )


def build_txt_report(now, cfg, r1, r2, r3, r4, failed):
    kd_th = cfg["kd_params"]["k_threshold"]
    n3 = cfg["condition3_params"]["daily_ma"]
    n4 = cfg["condition4_params"]["daily_ma"]
    lines = [f"台股四條件通報  掃描時間(台北):{now:%Y-%m-%d %H:%M}",
             "(資料來源:Yahoo Finance,可能有延遲;僅為技術訊號提醒,非投資建議)", ""]

    def sec(title, rows):
        lines.append(title)
        if rows:
            for t, n, m in rows:
                code = t.replace(".TW", "").replace(".TWO", "")
                lines.append(f"•  {code} {n} — {m}")
        else:
            lines.append("•  本次無符合標的")
        lines.append("")

    sec(f"【條件一:大盤/ETF KD < {kd_th}】", r1)
    sec("【條件二:週K站上週20MA且量增】", r2)
    sec(f"【條件三:日K跌至日{n3}MA(首次觸及)】", r3)
    sec(f"【條件四:日K跌至日{n4}MA/季線(首次觸及)】", r4)
    if failed:
        lines.append(f"※ 下載失敗 {len(failed)} 檔:{'、'.join(failed[:10])}"
                     + ("…" if len(failed) > 10 else ""))
    return "\n".join(lines)


def main():
    cfg = load_config()

    st.title("📈 台股四條件通報系統")
    st.caption("資料來源:Yahoo Finance(免費來源,盤中可能延遲)。"
               "本工具僅為技術訊號提醒,**非投資建議**,買賣決策請自行研究判斷。")

    with st.expander("ℹ️ 四項條件說明", expanded=False):
        st.markdown(f"""
| 條件 | 監控標的 | 觸發邏輯 |
|---|---|---|
| 一 | 0050、006208、科技型 ETF({len(cfg['etf_targets'])} 檔) | 日 KD(9,3,3)之 K 值 < {cfg['kd_params']['k_threshold']}(超賣) |
| 二 | 市值前段個股({len(cfg['stock_targets'])} 檔) | 週K收盤由下往上站上週20MA,且週量增 |
| 三 | 同上 | 日K最低價**首次**觸及/跌破日20MA |
| 四 | 同上 | 日K最低價**首次**觸及/跌破日60MA(季線) |

個股清單為「台灣50+中型100」近似清單,成分股每季調整,僅供參考。
""")

    col1, col2 = st.columns([1, 3])
    with col1:
        go = st.button("🔍 推薦股票(開始掃描)", type="primary", use_container_width=True)
    with col2:
        st.caption("掃描約需 1–3 分鐘。結果快取 30 分鐘:期間內其他人查詢會直接看到相同結果,不會重複抓資料。")

    if not go and "last_result" not in st.session_state:
        st.info("按上方按鈕開始掃描。")
        return

    if go:
        now = datetime.now(TAIPEI)
        r1, r2, r3, r4, failed = scan(cfg)
        st.session_state["last_result"] = (now, r1, r2, r3, r4, failed)

    now, r1, r2, r3, r4, failed = st.session_state["last_result"]
    kd_th = cfg["kd_params"]["k_threshold"]
    n3 = cfg["condition3_params"]["daily_ma"]
    n4 = cfg["condition4_params"]["daily_ma"]

    st.success(f"掃描完成!掃描時間(台北):{now:%Y-%m-%d %H:%M}")

    m1, m2_, m3_, m4_ = st.columns(4)
    m1.metric(f"條件一 KD<{kd_th}", f"{len(r1)} 檔")
    m2_.metric("條件二 週K突破", f"{len(r2)} 檔")
    m3_.metric(f"條件三 觸{n3}MA", f"{len(r3)} 檔")
    m4_.metric(f"條件四 觸{n4}MA", f"{len(r4)} 檔")

    sections = [
        (f"【條件一】大盤/ETF KD < {kd_th}(超賣)", r1),
        ("【條件二】週K站上週20MA 且量增(偏多轉折)", r2),
        (f"【條件三】日K首次觸及/跌破 日{n3}MA(留意支撐)", r3),
        (f"【條件四】日K首次觸及/跌破 日{n4}MA 季線(趨勢防線)", r4),
    ]
    for title, rows in sections:
        st.subheader(title)
        if rows:
            st.dataframe(rows_to_df(rows), use_container_width=True, hide_index=True)
        else:
            st.write("本次無符合標的")

    if failed:
        with st.expander(f"⚠️ 下載失敗 {len(failed)} 檔(Yahoo 資料缺漏屬正常)"):
            st.write("、".join(failed))

    report = build_txt_report(now, cfg, r1, r2, r3, r4, failed)
    st.download_button("⬇️ 下載文字報告", report,
                       file_name=f"report_{now:%Y%m%d_%H%M}.txt",
                       mime="text/plain")


if __name__ == "__main__":
    main()
