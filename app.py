import datetime
import numpy as np
import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(
    page_title="수익지킴이 PRO — 최종 실전판 (클라이맥스 + 30/20/50 + 위험점수)",
    page_icon="🛡️",
    layout="centered",
)

# ---------------------------------------------------------
# 핵심 파라미터 (오닐·리버모어 보편 원칙)
# ---------------------------------------------------------
NORMAL_STOP_PCT = 7.0        # 밀물(상승장) 초기 손절 한도 -7%
BEAR_STOP_PCT = 4.0          # 썰물(약세장) 초기 손절 한도 -4%
BREAKEVEN_PCT = 15.0         # +15% 돌파 시 본절 잠금 (무위험 전환)
MA20W_DAYS = 100             # 20주선 ≈ 100거래일선
MAX_HISTORY_ROWS = 30        # 세션 비교 게시판 최대 보관 건수


def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df


@st.cache_data(ttl=600)
def fetch_stock_data(raw_ticker: str, period: str = "1y"):
    t = raw_ticker.strip().upper()
    if not t:
        return None, False, pd.DataFrame()
    candidates = [f"{t}.KS", f"{t}.KQ"] if (t.isdigit() and len(t) == 6) else [t]
    for cand in candidates:
        df = yf.download(cand, period=period, interval="1d", progress=False)
        df = normalize_df(df)
        if not df.empty and len(df) >= 25:
            return cand, (cand.endswith(".KS") or cand.endswith(".KQ")), df
    return None, False, pd.DataFrame()


@st.cache_data(ttl=600)
def fetch_market_df(is_kr: bool, period: str = "1y") -> pd.DataFrame:
    idx_ticker = "^KS11" if is_kr else "^IXIC"
    df = yf.download(idx_ticker, period=period, interval="1d", progress=False)
    return normalize_df(df)


def compute_tide_series(mdf: pd.DataFrame) -> pd.DataFrame:
    """날짜별 시장 조류(밀물/썰물) 계산"""
    m = mdf.copy()
    m["Ret"] = m["Close"].pct_change()
    m["VolUp"] = m["Volume"] > m["Volume"].shift(1)
    m["MA20"] = m["Close"].rolling(20).mean()
    m["DistDay"] = ((m["Ret"] <= -0.002) & m["VolUp"]).astype(int)
    m["Dist25"] = m["DistDay"].rolling(25).sum()
    m["BelowMA20"] = m["Close"] < m["MA20"]

    def _tide(row):
        if pd.isna(row["MA20"]):
            return "flood"
        if (row["Dist25"] >= 5) and row["BelowMA20"]:
            return "ebb_danger"
        elif (row["Dist25"] >= 4) or row["BelowMA20"]:
            return "ebb_caution"
        return "flood"

    m["Tide"] = m.apply(_tide, axis=1)
    return m


def analyze_market_tide(is_kr: bool) -> dict:
    idx_name = "KOSPI(한국)" if is_kr else "NASDAQ(미국)"
    df = fetch_market_df(is_kr, period="6mo")
    if len(df) < 65:
        return {"name": idx_name, "tide": "flood", "dist_days": 0, "below_ma20": False, "ftd": False, "msg": "데이터 부족"}

    m = compute_tide_series(df)
    last = m.iloc[-1]
    dist_days = int(last["Dist25"]) if pd.notna(last["Dist25"]) else 0
    below_ma20 = bool(last["BelowMA20"])
    tide = last["Tide"]

    last5 = m.tail(5)
    ftd = bool(((last5["Ret"] >= 0.0125) & last5["VolUp"]).any()) and below_ma20

    if tide == "ebb_danger":
        msg = f"🚨 썰물(하락 경고) — 분배일 {dist_days}회 누적 + 지수 20일선 이탈"
    elif tide == "ebb_caution":
        msg = f"🟡 썰물 초입(경계) — 분배일 {dist_days}회 / 20일선 {'이탈' if below_ma20 else '위'}"
    else:
        msg = f"🟢 밀물(상승 추세) — 분배일 {dist_days}회 / 지수 20일선 위"

    if ftd:
        msg += " | 💡 팔로스루데이(FTD) 후보 포착!"

    return {"name": idx_name, "tide": tide, "dist_days": dist_days, "below_ma20": below_ma20, "ftd": ftd, "msg": msg}


def detect_climax_top(df: pd.DataFrame, return_pct: float) -> dict:
    """윌리엄 오닐식 진짜 고점 클라이맥스 감지 (수직 폭등 + 역대급 거래량 + 윗꼬리/장대음봉)"""
    if len(df) < 60:
        return {"detected": False, "date": "", "detail": ""}

    d = df.copy()
    d["VolMA60"] = d["Volume"].rolling(60).mean()
    d["VolMax120"] = d["Volume"].rolling(120, min_periods=60).max()
    d["VolRatio60"] = d["Volume"] / d["VolMA60"]
    d["Ret15"] = d["Close"].pct_change(15) * 100

    recent = d.tail(5)
    for idx, row in recent.iloc[::-1].iterrows():
        o = float(row["Open"])
        h = float(row["High"])
        l = float(row["Low"])
        c = float(row["Close"])
        v = float(row["Volume"])

        vol_ratio60 = float(row["VolRatio60"]) if pd.notna(row["VolRatio60"]) else 0.0
        vol_max120 = float(row["VolMax120"]) if pd.notna(row["VolMax120"]) else 0.0
        ret15 = float(row["Ret15"]) if pd.notna(row["Ret15"]) else 0.0

        candle_range = max(h - l, 1e-6)
        upper_wick = h - max(o, c)
        wick_ratio = upper_wick / candle_range
        body_drop_pct = (o - c) / o * 100 if o > 0 else 0.0

        is_vertical_surge = (return_pct >= 50.0) or (ret15 >= 40.0)
        is_extreme_vol = (v >= vol_max120 and vol_max120 > 0) or (vol_ratio60 >= 3.0)
        is_reversal_candle = (wick_ratio >= 0.5) or (body_drop_pct >= 4.0)

        if is_vertical_surge and is_extreme_vol and is_reversal_candle:
            reason = f"긴 윗꼬리({wick_ratio*100:.0f}%)" if wick_ratio >= 0.5 else f"장대음봉(-{body_drop_pct:.1f}%)"
            vol_desc = "최근 6개월 최대 거래량" if v >= vol_max120 else f"60일 평균 대비 {vol_ratio60:.1f}배"
            return {
                "detected": True,
                "date": idx.strftime("%Y-%m-%d"),
                "detail": (
                    f"**{idx.strftime('%Y-%m-%d')}** | 15일 수익률 **{ret15:+.1f}%** (내 수익률 **{return_pct:+.1f}%**) "
                    f"+ **{vol_desc}** + **{reason}**"
                ),
            }

    return {"detected": False, "date": "", "detail": ""}


def compute_risk_score_100(df: pd.DataFrame, tide: str = "flood") -> dict:
    """원래 배점(10/10/15/15/10/20/20): 1~7번 세부 매도 조건을 0~100점 + 근거로 환산"""
    if len(df) < 30:
        return {"score": 0, "grade": "안정", "threshold_shift": 0, "reasons": [], "rows": []}

    d = df.copy()
    close = d["Close"].astype(float)
    open_p = d["Open"].astype(float)
    high = d["High"].astype(float)
    low = d["Low"].astype(float)
    vol = d["Volume"].astype(float)

    ma20 = close.rolling(20).mean()
    vol_ma20 = vol.rolling(20).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26

    disparity_20 = (close / ma20 - 1.0) * 100.0
    ret = close.pct_change()
    std20 = ret.rolling(20).std().replace(0, np.nan)
    sigma_20 = (ret - ret.rolling(20).mean()) / std20

    rng = (high - low).replace(0, np.nan)
    upper_wick = high - np.maximum(close, open_p)
    wick_ratio = upper_wick / rng
    close_pos = (close - low) / rng

    i = len(d) - 1
    rows = []
    reasons = []

    # 1. 주가 상승 중 MACD 하락 (10점)
    c1 = bool(i >= 3 and close.iloc[i] > close.iloc[i - 3] and macd.iloc[i] < macd.iloc[i - 3])
    s1 = 10 if c1 else 0
    r1 = (
        f"3일 종가 {((close.iloc[i]/close.iloc[i-3]-1)*100):+.1f}% 상승했으나 MACD {macd.iloc[i-3]:.2f}→{macd.iloc[i]:.2f} 하락"
        if i >= 3 else "데이터 부족"
    )
    if c1:
        reasons.append(f"1번({s1}점): {r1}")
    rows.append({"항목": "1. 주가 상승 중 MACD 하락", "점수": f"{s1}/10", "상태": "감지" if c1 else "정상", "근거": r1})

    # 2. 이격도 과열 (10점)
    disp = float(disparity_20.iloc[i]) if pd.notna(disparity_20.iloc[i]) else 0.0
    if disp <= 10.0:
        s2 = 0
    elif disp >= 25.0:
        s2 = 10
    else:
        s2 = int(round((disp - 10.0) / 15.0 * 10))
    r2 = f"20일선 이격도 {disp:+.1f}% (10% 이하 0점, 25% 이상 10점)"
    if s2 > 0:
        reasons.append(f"2번({s2}점): {r2}")
    rows.append({"항목": "2. 20일선 이격도 과열", "점수": f"{s2}/10", "상태": "과열" if s2 > 0 else "정상", "근거": r2})

    # 3. 시그마 과도 음수 (15점)
    sig = float(sigma_20.iloc[i]) if pd.notna(sigma_20.iloc[i]) else 0.0
    if sig > -1.5:
        s3 = 0
    elif sig <= -2.5:
        s3 = 15
    else:
        s3 = int(round((-1.5 - sig) * 15))
    r3 = f"일간 수익률 Z-score {sig:+.2f}σ (-1.5σ 초과 0점, -2.5σ 이하 15점)"
    if s3 > 0:
        reasons.append(f"3번({s3}점): {r3}")
    rows.append({"항목": "3. 시그마 과도 음수", "점수": f"{s3}/15", "상태": "충격" if s3 > 0 else "정상", "근거": r3})

    # 4. 20일선 이탈 + 거래량 증가 (15점, 단독 이탈 8점)
    vol_ratio = float(vol.iloc[i] / vol_ma20.iloc[i]) if pd.notna(vol_ma20.iloc[i]) and vol_ma20.iloc[i] > 0 else 0.0
    broke20 = bool(close.iloc[i - 1] >= ma20.iloc[i - 1] and close.iloc[i] < ma20.iloc[i])
    vol_up = bool(vol_ratio >= 1.5)
    s4 = 15 if (broke20 and vol_up) else (8 if broke20 else 0)
    r4 = f"전일 20MA {'위' if close.iloc[i-1] >= ma20.iloc[i-1] else '아래'} → 당일 {'이탈' if close.iloc[i] < ma20.iloc[i] else '유지'}, 거래량 {vol_ratio:.2f}배"
    if s4 > 0:
        reasons.append(f"4번({s4}점): {r4}")
    rows.append({"항목": "4. 20일선 이탈 + 거래량 증가", "점수": f"{s4}/15", "상태": "이탈+거래량" if s4 == 15 else ("단순이탈" if s4 == 8 else "정상"), "근거": r4})

    # 5. 20일선 하락 전환 (10점)
    ma20_down = bool(i >= 3 and pd.notna(ma20.iloc[i]) and pd.notna(ma20.iloc[i - 3]) and ma20.iloc[i] < ma20.iloc[i - 3])
    s5 = 10 if ma20_down else 0
    r5 = f"3일 전 20MA {ma20.iloc[i-3]:,.1f} → 현재 {ma20.iloc[i]:,.1f}" if i >= 3 and pd.notna(ma20.iloc[i-3]) else "데이터 부족"
    if s5 > 0:
        reasons.append(f"5번({s5}점): {r5}")
    rows.append({"항목": "5. 20일선 하락 전환", "점수": f"{s5}/10", "상태": "하락중" if s5 > 0 else "유지/상승", "근거": r5})

    # 6. 20일선 이탈 + 다음날 반등 실패 + 거래량 증가 (20점)
    vol_ratio_6 = float(vol.iloc[i] / vol_ma20.iloc[i]) if pd.notna(vol_ma20.iloc[i]) and vol_ma20.iloc[i] > 0 else 0.0
    prev_broke = bool(i >= 2 and close.iloc[i - 2] >= ma20.iloc[i - 2] and close.iloc[i - 1] < ma20.iloc[i - 1])
    rebound_fail = bool(close.iloc[i] <= close.iloc[i - 1] and close.iloc[i] < ma20.iloc[i])
    c6 = bool(prev_broke and rebound_fail and vol_ratio_6 >= 1.3)
    s6 = 20 if c6 else 0
    r6 = f"전일 20MA 이탈={prev_broke}, 당일 반등실패={rebound_fail}, 거래량 {vol_ratio_6:.2f}배(기준 1.3배)"
    if c6:
        reasons.append(f"6번({s6}점): {r6}")
    rows.append({"항목": "6. 20일선 이탈·반등실패·거래량", "점수": f"{s6}/20", "상태": "감지" if c6 else "정상", "근거": r6})

    # 7. 장중 폭발 거래량 + 긴 윗꼬리 + 종가 약세 + 다음날 하락 (20점)
    y_vol_ratio = float(vol.iloc[i - 1] / vol_ma20.iloc[i - 1]) if pd.notna(vol_ma20.iloc[i - 1]) and vol_ma20.iloc[i - 1] > 0 else 0.0
    y_wick_val = float(wick_ratio.iloc[i - 1]) if pd.notna(wick_ratio.iloc[i - 1]) else 0.0
    y_pos_val = float(close_pos.iloc[i - 1]) if pd.notna(close_pos.iloc[i - 1]) else 0.0
    today_drop = bool(close.iloc[i] < close.iloc[i - 1])
    c7 = bool(y_vol_ratio >= 2.0 and y_wick_val >= 0.45 and y_pos_val <= 0.30 and today_drop)
    s7 = 20 if c7 else 0
    r7 = f"전일 거래량 {y_vol_ratio:.2f}배(≥2.0), 윗꼬리 {y_wick_val*100:.0f}%(≥45%), 종가위치 {y_pos_val*100:.0f}%(≤30%), 당일하락={today_drop}"
    if c7:
        reasons.append(f"7번({s7}점): {r7}")
    rows.append({"항목": "7. 폭발거래량·윗꼬리·약세·하락", "점수": f"{s7}/20", "상태": "감지" if c7 else "정상", "근거": r7})

    score = int(min(100, max(0, s1 + s2 + s3 + s4 + s5 + s6 + s7)))
    shift = -10 if tide == "ebb_danger" else 0

    if score >= 75 + shift:
        grade = "최고위험"
    elif score >= 50 + shift:
        grade = "경고"
    elif score >= 25 + shift:
        grade = "주의"
    else:
        grade = "안정"

    return {"score": score, "grade": grade, "threshold_shift": shift, "reasons": reasons, "rows": rows}


def record_scan_history(entry: dict):
    """세션 비교 게시판에 검색 결과를 누적(동일 티커+기준일은 최신값으로 갱신)"""
    history = st.session_state.setdefault("scan_history", [])
    key = (entry["티커"], entry["기준일"])
    history = [item for item in history if (item.get("티커"), item.get("기준일")) != key]
    history.insert(0, entry)
    st.session_state["scan_history"] = history[:MAX_HISTORY_ROWS]


def fmt(val: float, is_kr: bool) -> str:
    return f"₩{val:,.0f}" if is_kr else f"${val:,.2f}"


# ---------------------------------------------------------
# 백테스트 엔진 (재진입 없는 깔끔한 30/20/50 20주선 전략)
# ---------------------------------------------------------
def run_backtest(stock_df: pd.DataFrame, market_df: pd.DataFrame):
    s = stock_df.copy()
    s["MA20"] = s["Close"].rolling(20).mean()
    s["MA100"] = s["Close"].rolling(MA20W_DAYS).mean()

    m = compute_tide_series(market_df)
    df = s.join(m[["Tide", "Dist25"]], how="inner").dropna(subset=["MA100"])

    if len(df) < 30:
        return None

    cash = 1.0
    shares = 0.0
    init_shares = 0.0
    in_pos = False
    buy_price = 0.0
    highest_price = 0.0
    sold_ebb_30 = False
    sold_ma20_20 = False
    trades = []
    equity_curve = []

    closes = df["Close"].values
    highs = df["High"].values
    ma20s = df["MA20"].values
    ma100s = df["MA100"].values
    tides = df["Tide"].values
    dates = df.index

    for i in range(len(df)):
        price = float(closes[i])
        high = float(highs[i])
        ma20 = float(ma20s[i])
        ma100 = float(ma100s[i])
        prev_price = float(closes[i - 1]) if i > 0 else price
        prev_ma100 = float(ma100s[i - 1]) if i > 0 else ma100
        tide = tides[i]

        if not in_pos:
            if (tide == "flood") and (price > ma20) and (price > ma100):
                in_pos = True
                buy_price = price
                highest_price = high
                sold_ebb_30 = False
                sold_ma20_20 = False
                shares = cash / price
                init_shares = shares
                cash = 0.0
        else:
            if high > highest_price:
                highest_price = high

            max_ret = (highest_price - buy_price) / buy_price * 100
            cur_ret = (price - buy_price) / buy_price * 100
            is_ebb = tide in ("ebb_caution", "ebb_danger")
            stop_pct = BEAR_STOP_PCT if is_ebb else NORMAL_STOP_PCT
            stop_price = buy_price * (1 - stop_pct / 100)
            if max_ret >= BREAKEVEN_PCT:
                stop_price = max(stop_price, buy_price)

            ma100_broken_2d = (price < ma100) and (prev_price < prev_ma100)

            if (tide == "ebb_danger") and (cur_ret > 0) and (not sold_ebb_30) and shares > 0:
                sell_qty = min(shares, init_shares * 0.3)
                cash += sell_qty * price
                shares -= sell_qty
                sold_ebb_30 = True
                trades.append({"매도일": dates[i].strftime("%Y-%m-%d"), "비중": "30%", "수익률(%)": round(cur_ret, 2), "사유": "1단계: 썰물 경고"})

            if (price < ma20) and (cur_ret > 0) and (not sold_ma20_20) and shares > 0:
                sell_qty = min(shares, init_shares * 0.2)
                cash += sell_qty * price
                shares -= sell_qty
                sold_ma20_20 = True
                trades.append({"매도일": dates[i].strftime("%Y-%m-%d"), "비중": "20%", "수익률(%)": round(cur_ret, 2), "사유": "2단계: 20일선 이탈"})

            if shares > 0:
                if price <= stop_price:
                    cash += shares * price
                    shares = 0.0
                    in_pos = False
                    trades.append({"매도일": dates[i].strftime("%Y-%m-%d"), "비중": "잔량", "수익률(%)": round(cur_ret, 2), "사유": "방어선/본절 이탈"})
                elif ma100_broken_2d:
                    cash += shares * price
                    shares = 0.0
                    in_pos = False
                    trades.append({"매도일": dates[i].strftime("%Y-%m-%d"), "비중": "50%(잔량)", "수익률(%)": round(cur_ret, 2), "사유": "3단계: 20주선(100일선) 이탈"})

        equity_curve.append(cash + shares * price)

    eq_series = pd.Series(equity_curve, index=dates)
    bh_series = df["Close"] / float(df["Close"].iloc[0])

    sys_ret = (float(eq_series.iloc[-1]) - 1.0) * 100
    bh_ret = (float(bh_series.iloc[-1]) - 1.0) * 100

    sys_mdd = float(((eq_series / eq_series.cummax()) - 1.0).min() * 100)
    bh_mdd = float(((bh_series / bh_series.cummax()) - 1.0).min() * 100)

    win_trades = [t for t in trades if t["수익률(%)"] > 0]
    win_rate = (len(win_trades) / len(trades) * 100) if trades else 0.0

    return {
        "eq_series": eq_series,
        "bh_series": bh_series,
        "sys_ret": sys_ret,
        "bh_ret": bh_ret,
        "sys_mdd": sys_mdd,
        "bh_mdd": bh_mdd,
        "num_trades": len(trades),
        "win_rate": win_rate,
        "trades": trades,
    }


# ---------------------------------------------------------
# UI 레이아웃 (탭 2개: 실시간 진단 / 과거 백테스트)
# ---------------------------------------------------------
st.title("🛡️ 수익지킴이 PRO")
st.caption("손실은 짧게(-7%/-4%), 클라이맥스·위험점수(0~100)로 선제 매도, 추세는 30/20/50으로 확정")

tab1, tab2 = st.tabs(["🎯 실시간 매도 진단", "📊 과거 백테스트 검증"])

with tab1:
    with st.form("search_form"):
        c1, c2, c3 = st.columns([1.4, 1.2, 1.2])
        with c1:
            ticker_input = st.text_input("종목 티커 (예: NVDA, 000660)", value="000660")
        with c2:
            buy_price = st.number_input("내 매수가", min_value=0.01, value=200000.0, format="%.2f")
        with c3:
            buy_date = st.date_input("매수일", value=datetime.date.today() - datetime.timedelta(days=30))
        submitted = st.form_submit_button("🔍 고점 클라이맥스 & 매도 진단", width="stretch")

    if submitted:
        with st.spinner("시장 조류, 고점 클라이맥스, 위험점수, 20일·20주선을 분석 중..."):
            ticker, is_kr, df = fetch_stock_data(ticker_input, period="1y")

        if df.empty:
            st.error("종목을 찾을 수 없습니다. 미국은 티커(예: NVDA), 한국은 6자리 코드(예: 000660)를 입력하세요.")
            st.stop()

        market = analyze_market_tide(is_kr)
        df["MA20"] = df["Close"].rolling(20).mean()
        df["MA100"] = df["Close"].rolling(MA20W_DAYS).mean()

        latest = df.iloc[-1]
        prev = df.iloc[-2]
        last_date_str = df.index[-1].strftime("%Y-%m-%d")

        close = float(latest["Close"])
        prev_close = float(prev["Close"])
        ma20 = float(latest["MA20"]) if pd.notna(latest["MA20"]) else close
        has_ma100 = pd.notna(latest["MA100"]) and pd.notna(prev["MA100"])
        ma100 = float(latest["MA100"]) if has_ma100 else None
        ma100_broken_2d = has_ma100 and (close < ma100) and (prev_close < float(prev["MA100"]))

        since_buy = df.loc[df.index >= pd.Timestamp(buy_date)]
        highest_price = float(since_buy["High"].max()) if not since_buy.empty else max(close, buy_price)

        return_pct = (close - buy_price) / buy_price * 100
        max_return_pct = (highest_price - buy_price) / buy_price * 100
        giveback_pct = (highest_price - close) / highest_price * 100 if highest_price > 0 else 0.0
        daily_ret = (close - prev_close) / prev_close * 100 if prev_close > 0 else 0.0

        is_ebb = market["tide"] in ("ebb_caution", "ebb_danger")
        active_stop_pct = BEAR_STOP_PCT if is_ebb else NORMAL_STOP_PCT
        initial_stop = buy_price * (1 - active_stop_pct / 100)
        stop_price = max(buy_price, initial_stop) if max_return_pct >= BREAKEVEN_PCT else initial_stop

        climax = detect_climax_top(df, return_pct)
        risk = compute_risk_score_100(df, tide=market["tide"])

        if close <= stop_price:
            action_title = "🔴 전량 청산 (초기 손절 / 본절 방어선 이탈)"
            action_desc = f"방어선({fmt(stop_price, is_kr)})에 도달했습니다. 미련 없이 현금화하세요."
            box_type = "error"
        elif ma100_broken_2d:
            action_title = "🔴 3단계 최종 청산 — 남은 50% 전량 매도 (20주선 이탈)"
            action_desc = f"대세 추세선인 **20주선(100일선, {fmt(ma100, is_kr)})**을 2거래일 연속 이탈했습니다. 남은 물량을 모두 정리하세요."
            box_type = "error"
        elif risk["grade"] == "최고위험":
            action_title = f"🔴 위험점수 {risk['score']}점(최고위험) — 전량/대폭 축소 검토"
            action_desc = "1~7번 세부 매도 조건이 강하게 누적되었습니다. 클라이맥스 여부와 함께 비중을 크게 줄이세요."
            box_type = "error"
        elif climax["detected"]:
            action_title = "🔥 고점 클라이맥스 감지 — 오를 때 30~50% 선제 매도!"
            action_desc = (
                f"{climax['detail']}\n\n"
                f"이평선이 깨지길 기다리지 말고 **강세일 때 먼저 수익의 30~50%를 현금화**하세요. "
                f"남은 물량은 **20일선({fmt(ma20, is_kr)})** 또는 **20주선({fmt(ma100, is_kr) if has_ma100 else 'N/A'})** 이탈 시 정리하면 됩니다."
            )
            box_type = "warning"
        else:
            signals = []
            if risk["grade"] == "경고":
                signals.append(f"위험점수 **{risk['score']}점(경고) → 20~30% 분할 매도 검토**")
            elif risk["grade"] == "주의":
                signals.append(f"위험점수 **{risk['score']}점(주의) → 추가 매수 자제 및 추세 감시**")
            if market["tide"] == "ebb_danger" and return_pct > 0:
                signals.append("1단계: **썰물 경고 → 30% 선제 매도**")
            if close < ma20 and return_pct > 0:
                signals.append(f"2단계: **20일선({fmt(ma20, is_kr)}) 이탈 → 20% 추가 매도**")

            if signals:
                action_title = "🟡 매도/축소 신호 발생"
                action_desc = "\n".join([f"- {s}" for s in signals]) + f"\n\n*남은 핵심 물량은 **20주선({fmt(ma100, is_kr) if has_ma100 else 'N/A'}) 2일 연속 이탈**을 기준으로 관리하세요.*"
                box_type = "warning"
            elif market["tide"] == "ebb_danger":
                action_title = f"🟠 썰물 경계 — 신규 매수 금지 / 손절선 -{active_stop_pct:.0f}%로 축소"
                action_desc = f"지수가 무너지고 있습니다. 추가 매수를 멈추고 **자동 손절가를 {fmt(stop_price, is_kr)}**로 바짝 당겨두세요."
                box_type = "warning"
            else:
                action_title = f"🟢 보유 유지 (위험점수 {risk['score']}점 · {risk['grade']})"
                action_desc = f"20일선과 20주선이 건강하며 과열 매도 신호가 없습니다. **방어선({fmt(stop_price, is_kr)})**만 확인하세요."
                box_type = "success"

        # 세션 비교 게시판에 누적 저장
        summary_reasons = " / ".join(risk["reasons"]) if risk["reasons"] else "특이 위험 신호 없음"
        if climax["detected"]:
            summary_reasons = f"[클라이맥스] {summary_reasons}"
        record_scan_history({
            "티커": ticker,
            "기준일": last_date_str,
            "현재가": fmt(close, is_kr),
            "수익률": f"{return_pct:+.1f}%",
            "위험점수": risk["score"],
            "등급": risk["grade"],
            "조류": market["tide"],
            "핵심 사유": summary_reasons,
        })

        st.divider()
        if market["tide"] == "ebb_danger":
            st.error(f"### {market['name']}: {market['msg']}")
        elif market["tide"] == "ebb_caution":
            st.warning(f"**{market['name']}: {market['msg']}**")
        else:
            st.success(f"**{market['name']}: {market['msg']}**")

        st.caption(f"데이터 기준일: {last_date_str} | 해석 티커: {ticker}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("현재가", fmt(close, is_kr), f"{daily_ret:+.2f}%")
        m2.metric("내 수익률", f"{return_pct:+.2f}%", f"최고 +{max_return_pct:.1f}% / -{giveback_pct:.1f}%")
        m3.metric("적용 손절/본절선", fmt(stop_price, is_kr), f"기준 -{active_stop_pct:.0f}% / 본절")
        m4.metric("위험점수", f"{risk['score']} / 100점", f"{risk['grade']} · {'🔥클라이맥스' if climax['detected'] else '정상'}")

        st.progress(min(1.0, max(0.0, risk["score"] / 100.0)))

        st.subheader("🎯 최종 행동 지침")
        getattr(st, box_type)(f"### {action_title}\n\n{action_desc}")

        # 위험점수 사유 게시판 (현재 종목)
        st.subheader("📌 위험점수 발생 사유 게시판")
        if risk["threshold_shift"] < 0:
            st.caption(f"썰물 위험 보정 적용: 등급 임계치가 {risk['threshold_shift']}점 하향 반영됨")
        if risk["reasons"]:
            st.markdown("\n".join([f"- {item}" for item in risk["reasons"]]))
        else:
            st.info("현재 1~7번 세부 위험 항목 중 점수가 발생한 항목이 없습니다. (0점 안정)")

        st.dataframe(pd.DataFrame(risk["rows"]), width="stretch", hide_index=True)

        chart_df = df.tail(150)
        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=chart_df.index, open=chart_df["Open"], high=chart_df["High"],
            low=chart_df["Low"], close=chart_df["Close"], name="캔들"
        ))
        fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df["MA20"], mode="lines", name="20일선 (20% 매도선)", line=dict(color="orange", width=1.5)))
        if has_ma100:
            fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df["MA100"], mode="lines", name="20주선/100일선 (50% 최종선)", line=dict(color="blue", width=2.2)))
        fig.add_hline(y=stop_price, line_dash="dash", line_color="red", annotation_text=f"방어선 {fmt(stop_price, is_kr)}")
        fig.add_hline(y=buy_price, line_dash="dot", line_color="gray", annotation_text=f"매수가 {fmt(buy_price, is_kr)}")
        fig.update_layout(height=420, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, width="stretch")

    # 최근 검색 종목 누적 비교 게시판 (검색 전/후 모두 확인 가능)
    history = st.session_state.get("scan_history", [])
    if history:
        st.divider()
        hdr_l, hdr_dl, hdr_rst = st.columns([2.4, 1, 0.8])
        history_df = pd.DataFrame(history)
        with hdr_l:
            st.subheader("🗂️ 최근 검색 종목 위험점수 비교 게시판")
        with hdr_dl:
            st.download_button(
                "⬇️ CSV 저장",
                data=history_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"suik_scan_history_{datetime.date.today().isoformat()}.csv",
                mime="text/csv",
                width="stretch",
            )
        with hdr_rst:
            if st.button("🗑️ 초기화", width="stretch"):
                st.session_state["scan_history"] = []
                st.rerun()
        st.dataframe(history_df, width="stretch", hide_index=True)

with tab2:
    st.subheader("과거 데이터로 30/20/50 전략 성적표 확인하기")
    st.caption("1단계: 썰물 경고 시 30% 매도 / 2단계: 20일선 이탈 시 20% 매도 / 3단계: 20주선(100일선) 이탈 시 남은 50% 전량 청산")

    with st.form("bt_form"):
        b1, b2 = st.columns([2, 1])
        with b1:
            bt_ticker = st.text_input("검증할 종목 (예: NVDA, TSLA, AAPL, 000660)", value="000660")
        with b2:
            bt_period = st.selectbox("검증 기간", ["2y", "3y", "5y"], index=1, format_func=lambda x: f"최근 {x[0]}년")
        bt_submit = st.form_submit_button("🚀 백테스트 실행", width="stretch")

    if bt_submit:
        with st.spinner("과거 주가와 지수 데이터를 불러와 시뮬레이션 중..."):
            r_ticker, is_kr, s_df = fetch_stock_data(bt_ticker, period=bt_period)
            m_df = fetch_market_df(is_kr, period=bt_period)

        if s_df.empty or m_df.empty:
            st.error("데이터를 불러올 수 없습니다. 종목 코드를 다시 확인해 주세요.")
        else:
            res = run_backtest(s_df, m_df)
            if res is None:
                st.warning("백테스트를 하기에 상장 기간(데이터)이 너무 짧습니다.")
            else:
                st.divider()
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("우리 시스템 수익률", f"{res['sys_ret']:+.1f}%", f"최대낙폭 {res['sys_mdd']:.1f}%")
                c2.metric("그냥 보유(존버)", f"{res['bh_ret']:+.1f}%", f"최대낙폭 {res['bh_mdd']:.1f}%")
                c3.metric("총 매도 체결 수", f"{res['num_trades']}회")
                c4.metric("승률", f"{res['win_rate']:.1f}%")

                fig_bt = go.Figure()
                fig_bt.add_trace(go.Scatter(x=res["eq_series"].index, y=res["eq_series"] * 100, mode="lines", name="우리 시스템 (100 시작)", line=dict(color="blue", width=2.2)))
                fig_bt.add_trace(go.Scatter(x=res["bh_series"].index, y=res["bh_series"] * 100, mode="lines", name="그냥 보유(존버) (100 시작)", line=dict(color="gray", width=1.5, dash="dot")))
                fig_bt.update_layout(height=380, yaxis_title="자산 지수 (시작=100)", margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig_bt, width="stretch")

                if res["trades"]:
                    st.markdown("#### 📋 최근 매매 내역")
                    st.dataframe(pd.DataFrame(res["trades"]).tail(15), width="stretch")
                else:
                    st.info("선택한 기간 동안 청산 완료된 매매 기록이 없습니다.")
