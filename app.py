import datetime
import inspect
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

try:
    import sell_engine_v3 as eng
except Exception:
    eng = None

st.set_page_config(
    page_title="수익지킴이 PRO v3",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_ohlcv(ticker: str, period: str = "6mo") -> Tuple[Optional[pd.DataFrame], str]:
    clean = (ticker or "").strip().upper()
    if not clean:
        return None, "티커가 비어 있습니다."
    try:
        df = yf.download(clean, period=period, interval="1d", auto_adjust=True, progress=False)
        if df is None or df.empty:
            return None, f"{clean} 시세 데이터를 찾지 못했습니다."
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns={c: str(c).capitalize() for c in df.columns})
        needed = {"Open", "High", "Low", "Close"}
        if not needed.issubset(df.columns):
            return None, f"{clean} OHLC 컬럼이 불완전합니다."
        if "Volume" not in df.columns:
            df["Volume"] = 0
        df = df.dropna(subset=["Close"]).copy()
        df.index = pd.to_datetime(df.index)
        return df, ""
    except Exception as exc:
        return None, f"조회 오류: {exc}"


def call_engine_safely(payload: Dict[str, Any]) -> Dict[str, Any]:
    """sell_engine_v3의 함수명/인자 차이가 있어도 안전하게 판정 결과를 정규화합니다."""
    if eng is not None:
        fn = getattr(eng, "evaluate_sell_signal", None)
        if callable(fn):
            try:
                sig = inspect.signature(fn)
                params = sig.parameters
                if len(params) == 1:
                    raw = fn(payload)
                else:
                    filtered = {k: v for k, v in payload.items() if k in params}
                    raw = fn(**filtered)
                if isinstance(raw, dict):
                    return raw
            except Exception:
                pass

    # 폴백(엔진 시그니처 불일치 시에도 화면이 멈추지 않게 계산)
    entry = float(payload["entry_price"])
    price = float(payload["current_price"])
    high = float(payload["high_price"])
    floor_price = payload.get("ratchet_floor")
    narrative = payload.get("narrative_status", "유지")
    regime = payload.get("regime", "밀물")
    dist_days = int(payload.get("distribution_days", 0))
    streak = int(payload.get("loss_streak", 0))

    pnl_pct = ((price - entry) / entry * 100.0) if entry > 0 else 0.0
    dd_from_high = ((price - high) / high * 100.0) if high > 0 else 0.0

    if narrative in ("붕괴", "무효", "훼손"):
        return {
            "action": "SELL_ALL",
            "rank": 1,
            "qty_ratio": 1.0,
            "label": "전량 매도",
            "reason": "내러티브 게이트 이탈(붕괴/무효)",
        }
    if floor_price is not None and float(floor_price) > 0 and price <= float(floor_price):
        return {
            "action": "SELL_PARTIAL",
            "rank": 2,
            "qty_ratio": 0.5,
            "label": "분할 매도 (50%)",
            "reason": f"Ratchet Floor({float(floor_price):.2f}) 이탈",
        }
    if streak >= 3:
        return {
            "action": "BLOCK_REENTRY",
            "rank": 3,
            "qty_ratio": 0.0,
            "label": "보유 유지 · 재진입 차단",
            "reason": "3연패 서킷브레이커 발동",
        }
    if regime == "썰물" and dist_days >= 5 and dd_from_high <= -8.0:
        return {
            "action": "SELL_PARTIAL",
            "rank": 4,
            "qty_ratio": 0.3,
            "label": "분할 매도 (30%)",
            "reason": "썰물 레짐 + 분배일 누적 + 고점 반납",
        }
    return {
        "action": "HOLD",
        "rank": 8,
        "qty_ratio": 0.0,
        "label": "보유 유지",
        "reason": f"매도 조건 미충족 (수익률 {pnl_pct:+.1f}%, 고점대비 {dd_from_high:+.1f}%)",
    }


def compute_ratchet_floor(entry: float, high: float, enabled: bool) -> Optional[float]:
    if not enabled or high <= entry:
        return None
    gain_pct = (high - entry) / entry * 100.0
    lock_ratio = 0.0
    if gain_pct >= 50:
        lock_ratio = 0.70
    elif gain_pct >= 30:
        lock_ratio = 0.60
    elif gain_pct >= 15:
        lock_ratio = 0.40
    if lock_ratio == 0.0:
        return None
    return entry + (high - entry) * lock_ratio


def render_verdict_banner(result: Dict[str, Any], ticker: str, price: float) -> None:
    action = str(result.get("action", "HOLD")).upper()
    rank = result.get("rank", 8)
    qty_ratio = float(result.get("qty_ratio", 0.0))
    sell_pct = int(round(qty_ratio * 100))
    reason = result.get("reason", "규칙 평가 완료")

    is_sell = "SELL" in action and sell_pct > 0
    if is_sell:
        bg = "#3b1116"
        border = "#ef4444"
        badge = "최종 판정: 매도 실행"
        verdict_main = f"전량 매도 ({sell_pct}%)" if sell_pct >= 100 else f"분할 매도 ({sell_pct}%)"
    else:
        bg = "#0f291e"
        border = "#22c55e"
        badge = "최종 판정: 보유 유지"
        verdict_main = "매도 안 함 (매도 0%)"

    st.markdown(
        f"""
        <div style="
            background:{bg};
            border:2px solid {border};
            border-radius:12px;
            padding:18px 22px;
            margin:10px 0 16px 0;
        ">
            <div style="font-size:13px;font-weight:700;letter-spacing:0.4px;color:{border};">
                {badge} · {ticker} · 기준가 {price:,.2f} · Rank {rank}
            </div>
            <div style="font-size:28px;font-weight:800;color:#ffffff;margin-top:4px;">
                {verdict_main}
            </div>
            <div style="font-size:14px;color:#e5e7eb;margin-top:6px;">
                사유: {reason}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_price_chart(
    df: Optional[pd.DataFrame],
    ticker: str,
    entry_price: float,
    high_price: float,
    current_price: float,
    ratchet_floor: Optional[float],
) -> go.Figure:
    fig = go.Figure()

    if df is not None and not df.empty:
        ma20 = df["Close"].rolling(20).mean()
        ma60 = df["Close"].rolling(60).mean()

        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name=ticker,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=ma20,
                mode="lines",
                name="20일선",
                line=dict(width=1.5, color="#38bdf8"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=ma60,
                mode="lines",
                name="60일선",
                line=dict(width=1.5, color="#a78bfa"),
            )
        )
        x_start, x_end = df.index.min(), df.index.max()
    else:
        today = datetime.date.today()
        x_start = pd.Timestamp(today - datetime.timedelta(days=30))
        x_end = pd.Timestamp(today)
        fig.add_trace(
            go.Scatter(
                x=[x_start, x_end],
                y=[current_price, current_price],
                mode="markers+lines",
                name="현재가(수동)",
                line=dict(width=2, color="#f59e0b"),
            )
        )

    def add_hline(y_val: Optional[float], label: str, color: str, dash: str = "dash") -> None:
        if y_val is None or y_val <= 0:
            return
        fig.add_trace(
            go.Scatter(
                x=[x_start, x_end],
                y=[y_val, y_val],
                mode="lines",
                name=f"{label} ({y_val:,.2f})",
                line=dict(color=color, width=1.6, dash=dash),
            )
        )

    add_hline(entry_price, "진입가", "#94a3b8", "dot")
    add_hline(high_price, "최고가", "#eab308", "dash")
    add_hline(ratchet_floor, "잠금 바닥선", "#ef4444", "solid")

    fig.update_layout(
        template="plotly_dark",
        height=460,
        margin=dict(l=12, r=12, t=36, b=12),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


# ---------------- 사이드바 ----------------
with st.sidebar:
    st.header("1. 포지션 & 내러티브")
    ticker = st.text_input("종목 티커", value="NVDA").strip().upper()
    period = st.selectbox("차트 기간", ["3mo", "6mo", "1y", "2y"], index=1)
    auto_fetch = st.checkbox("yfinance 자동 시세 조회", value=True)

    df_ohlcv, fetch_err = (None, "")
    if auto_fetch:
        df_ohlcv, fetch_err = fetch_ohlcv(ticker, period=period)
        if fetch_err:
            st.caption(f"⚠️ {fetch_err} (수동 입력값 사용)")

    default_price = float(df_ohlcv["Close"].iloc[-1]) if df_ohlcv is not None and not df_ohlcv.empty else 122.0
    default_high = float(df_ohlcv["High"].max()) if df_ohlcv is not None and not df_ohlcv.empty else max(122.0, default_price)

    entry_price = st.number_input("진입가", min_value=0.01, value=100.0, step=1.0)
    current_price = st.number_input("현재가 / 체결가", min_value=0.01, value=round(default_price, 2), step=1.0)
    high_price = st.number_input("보유 중 최고가", min_value=0.01, value=round(max(default_high, current_price), 2), step=1.0)
    ratchet_on = st.checkbox("Ratchet Floor 자동 계산", value=True)
    narrative_status = st.selectbox("내러티브 상태", ["유지", "주의", "붕괴", "무효"], index=0)

    st.header("2. 시장 조류 (M)")
    regime = st.selectbox("레짐", ["밀물", "중립", "썰물"], index=0)
    distribution_days = st.slider("25일 분배일 누적", 0, 10, 2)
    loss_streak = st.number_input("연속 손절 횟수", min_value=0, max_value=10, value=0)

    st.header("3. 유예 / 제어")
    grace_days = st.number_input("유예 잔여일", min_value=0, max_value=120, value=0)


# ---------------- 메인 화면 ----------------
st.title("수익지킴이 PRO v3")
st.caption("내러티브 게이트 · 시장 조류(M) · 계단식 수익 잠금(Ratchet Floor) · 3연패 서킷브레이커")

ratchet_floor = compute_ratchet_floor(entry_price, high_price, ratchet_on)
pnl_pct = ((current_price - entry_price) / entry_price * 100.0) if entry_price > 0 else 0.0
dd_high_pct = ((current_price - high_price) / high_price * 100.0) if high_price > 0 else 0.0

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("시장 조류", f"{regime}", f"분배일 {distribution_days}")
k2.metric("현재가", f"{current_price:,.2f}", f"{pnl_pct:+.1f}%")
k3.metric("최고가", f"{high_price:,.2f}", f"{dd_high_pct:+.1f}%")
k4.metric("잠금 바닥선", f"{ratchet_floor:,.2f}" if ratchet_floor else "미설정", "Ratchet Floor")
k5.metric("3연패 차단", "차단됨" if loss_streak >= 3 else "정상", f"연속손절 {loss_streak}회")

if "last_verdict" not in st.session_state:
    st.session_state["last_verdict"] = None

col_btn1, col_btn2 = st.columns([3, 1])
with col_btn1:
    run_eval = st.button("오늘 매도 판정 실행", type="primary", use_container_width=True)
with col_btn2:
    if st.button("8주 유예(+40일) 부여", use_container_width=True):
        grace_days += 40
        st.toast("40일 유예가 반영되었습니다.")

payload = {
    "ticker": ticker,
    "entry_price": entry_price,
    "current_price": current_price,
    "high_price": high_price,
    "ratchet_floor": ratchet_floor,
    "narrative_status": narrative_status,
    "regime": regime,
    "distribution_days": distribution_days,
    "loss_streak": loss_streak,
    "grace_days": grace_days,
}

if run_eval or st.session_state["last_verdict"] is None:
    st.session_state["last_verdict"] = call_engine_safely(payload)

render_verdict_banner(st.session_state["last_verdict"], ticker, current_price)

fig = build_price_chart(
    df=df_ohlcv,
    ticker=ticker,
    entry_price=entry_price,
    high_price=high_price,
    current_price=current_price,
    ratchet_floor=ratchet_floor,
)
st.plotly_chart(fig, use_container_width=True)
