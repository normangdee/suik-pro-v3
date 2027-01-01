import datetime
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

KNOWN_STOCK_NAMES: Dict[str, str] = {
    "005930.KS": "삼성전자",
    "000660.KS": "SK하이닉스",
    "011200.KS": "HMM",
    "035420.KS": "NAVER",
    "035720.KS": "카카오",
    "005380.KS": "현대차",
    "000270.KS": "기아",
    "373220.KS": "LG에너지솔루션",
    "150900.KQ": "디앤씨미디어",
    "247540.KQ": "에코프로비엠",
    "086520.KQ": "에코프로",
    "196170.KQ": "알테오젠",
    "NVDA": "NVIDIA",
    "AAPL": "Apple",
    "TSLA": "Tesla",
    "MSFT": "Microsoft",
    "AMZN": "Amazon",
    "META": "Meta",
    "GOOGL": "Alphabet",
}


def get_market_label(resolved_ticker: str) -> str:
    upper = (resolved_ticker or "").strip().upper()
    if upper.endswith(".KS"):
        return "KOSPI"
    if upper.endswith(".KQ"):
        return "KOSDAQ"
    if upper.startswith("^"):
        return "INDEX"
    return "US" if upper else ""


def get_benchmark_ticker(resolved_ticker: str) -> str:
    upper = (resolved_ticker or "").strip().upper()
    if upper.endswith(".KS"):
        return "^KS11"
    if upper.endswith(".KQ"):
        return "^KQ11"
    return "^GSPC"


@st.cache_data(ttl=3600, show_spinner=False)
def resolve_stock_name(resolved_ticker: str) -> str:
    upper = (resolved_ticker or "").strip().upper()
    if not upper:
        return ""
    if upper in KNOWN_STOCK_NAMES:
        return KNOWN_STOCK_NAMES[upper]
    try:
        info = yf.Ticker(upper).info or {}
        for key in ("shortName", "longName", "displayName"):
            val = info.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    except Exception:
        pass
    return upper


@st.cache_data(ttl=300, show_spinner=False)
def fetch_ohlcv(ticker: str, period: str = "6mo") -> Tuple[Optional[pd.DataFrame], str, str]:
    clean = (ticker or "").strip().upper()
    if not clean:
        return None, "티커가 비어 있습니다.", ""

    if clean.isdigit() and len(clean) == 6:
        candidates = [f"{clean}.KS", f"{clean}.KQ"]
    else:
        candidates = [clean]

    last_err = f"{clean} 시세 데이터를 찾지 못했습니다."
    for cand in candidates:
        try:
            df = yf.download(cand, period=period, interval="1d", auto_adjust=True, progress=False)
            if df is None or df.empty:
                last_err = f"{cand} 시세 데이터를 찾지 못했습니다."
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.rename(columns={c: str(c).capitalize() for c in df.columns})
            needed = {"Open", "High", "Low", "Close"}
            if not needed.issubset(df.columns):
                last_err = f"{cand} OHLC 컬럼이 불완전합니다."
                continue
            if "Volume" not in df.columns:
                df["Volume"] = 0
            df = df.dropna(subset=["Close"]).copy()
            df.index = pd.to_datetime(df.index)
            return df, "", cand
        except Exception as exc:
            last_err = f"{cand} 조회 오류: {exc}"

    return None, f"{last_err} (수동으로 .KS/.KQ를 지정하거나 직접 입력하세요)", clean


@st.cache_data(ttl=300, show_spinner=False)
def detect_market_regime(resolved_ticker: str) -> Dict[str, Any]:
    bench = get_benchmark_ticker(resolved_ticker)
    df, err, _ = fetch_ohlcv(bench, period="6mo")
    if df is None or df.empty or len(df) < 25:
        return {
            "benchmark": bench,
            "regime": "중립",
            "distribution_days": 2,
            "summary": err or "지수 데이터 부족으로 중립 기본값 적용",
            "ok": False,
        }

    close = df["Close"]
    vol = df["Volume"] if "Volume" in df.columns else pd.Series(0, index=df.index)

    last_close = float(close.iloc[-1])
    ma20 = float(close.rolling(20).mean().iloc[-1]) if len(close) >= 20 else last_close
    ma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else ma20

    # 최근 25거래일 분배일 근사: 전일 대비 하락 + 거래량 증가
    recent_close = close.iloc[-26:]
    recent_vol = vol.iloc[-26:]
    price_down = recent_close.diff() < 0
    vol_up = recent_vol.diff() > 0
    dist_raw = int((price_down & vol_up).tail(25).sum())
    dist_days = max(0, min(10, dist_raw))

    above_20 = last_close >= ma20
    above_50 = last_close >= ma50

    if above_20 and above_50 and dist_days < 5:
        regime = "밀물"
    elif (not above_50) or (not above_20 and dist_days >= 5):
        regime = "썰물"
    else:
        regime = "중립"

    summary = (
        f"{bench} 종가 {last_close:,.2f} | 20MA {ma20:,.2f} · 50MA {ma50:,.2f} | "
        f"25일 분배일 {dist_raw}일(표시 {dist_days})"
    )
    return {
        "benchmark": bench,
        "regime": regime,
        "distribution_days": dist_days,
        "summary": summary,
        "ok": True,
    }


def compute_ratchet_floor(entry: float, high: float, enabled: bool) -> Optional[float]:
    if not enabled or entry <= 0 or high <= entry:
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


def _fallback_verdict(payload: Dict[str, Any]) -> Dict[str, Any]:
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
            "rank": 0,
            "qty_ratio": 1.0,
            "reason": "내러티브 소멸/붕괴로 전량 청산",
        }
    if floor_price is not None and float(floor_price) > 0 and price <= float(floor_price):
        return {
            "action": "SELL_PARTIAL",
            "rank": 4,
            "qty_ratio": 0.5,
            "reason": f"Ratchet Floor({float(floor_price):,.2f}) 이탈",
        }
    if streak >= 3:
        return {
            "action": "HOLD",
            "rank": 3,
            "qty_ratio": 0.0,
            "reason": "3연패 서킷브레이커 발동 (재진입 차단)",
        }
    if regime == "썰물" and dist_days >= 5 and dd_from_high <= -8.0:
        return {
            "action": "SELL_PARTIAL",
            "rank": 5,
            "qty_ratio": 0.3,
            "reason": "썰물 레짐 + 분배일 누적 + 고점 반납",
        }
    return {
        "action": "HOLD",
        "rank": 8,
        "qty_ratio": 0.0,
        "reason": f"보유 유지 (수익률 {pnl_pct:+.1f}%, 고점대비 {dd_from_high:+.1f}%)",
    }


def call_engine_safely(payload: Dict[str, Any], reset_state: bool = False) -> Tuple[Dict[str, Any], str, Any]:
    ticker = payload["ticker"]
    state_key = f"v3_state_{ticker}"

    if reset_state and state_key in st.session_state:
        del st.session_state[state_key]

    if eng is not None and hasattr(eng, "evaluate_sell_signal"):
        try:
            entry = float(payload["entry_price"])
            current = float(payload["current_price"])
            high = float(payload["high_price"])
            grace_days = int(payload.get("grace_days", 0))

            if state_key not in st.session_state:
                st.session_state[state_key] = {
                    "pos": eng.PositionState(
                        symbol=ticker,
                        entry_price=entry,
                        entry_day=0,
                        peak_price=max(high, current),
                        fast_leader_grace_until=grace_days,
                    ),
                    "acct": eng.AccountState(consecutive_stops=int(payload.get("loss_streak", 0))),
                    "day": 1,
                }

            st_obj = st.session_state[state_key]
            pos = st_obj["pos"]
            acct = st_obj["acct"]
            pos.entry_price = entry
            pos.peak_price = max(pos.peak_price, high, current)
            pos.fast_leader_grace_until = max(pos.fast_leader_grace_until, grace_days)

            narrative_map = {
                "유지": eng.NarrativeStatus.INTACT,
                "주의": eng.NarrativeStatus.WEAKENED,
                "붕괴": eng.NarrativeStatus.DISSOLVED,
                "무효": eng.NarrativeStatus.DISSOLVED,
            }
            regime_map = {
                "밀물": eng.MarketRegime.TIDE_IN,
                "중립": eng.MarketRegime.CAUTION,
                "썰물": eng.MarketRegime.TIDE_OUT,
            }
            pos.narrative = narrative_map.get(payload.get("narrative_status", "유지"), eng.NarrativeStatus.INTACT)

            market = eng.MarketContext(
                regime=regime_map.get(payload.get("regime", "밀물"), eng.MarketRegime.TIDE_IN),
                dist_days_25d=int(payload.get("distribution_days", 0)),
            )
            bar = eng.BarInput(
                day_idx=st_obj["day"],
                open_price=current,
                close_price=current,
                ma20=payload.get("ma20"),
                ma50=payload.get("ma50"),
                ma200=payload.get("ma200"),
            )
            cfg = eng.EngineConfig()

            decision = eng.evaluate_sell_signal(pos, bar, market, acct, cfg)
            st_obj["day"] += 1

            action_map = {
                "HOLD": "HOLD",
                "TRIM": "SELL_PARTIAL",
                "EXIT_ALL": "SELL_ALL",
            }
            normalized = {
                "action": action_map.get(decision.action, "HOLD"),
                "rank": decision.priority_rank,
                "qty_ratio": decision.effective_sell_ratio_of_initial,
                "reason": f"[{decision.rule_code}] {decision.reason} (잔량 {pos.qty_ratio * 100:.0f}%)",
            }
            raw_dump = {
                "decision": decision.__dict__,
                "remaining_qty_ratio": pos.qty_ratio,
                "floor_pnl": pos.floor_pnl,
                "peak_price": pos.peak_price,
                "consecutive_stops": acct.consecutive_stops,
            }
            return normalized, "sell_engine_v3.evaluate_sell_signal", raw_dump
        except Exception as exc:
            fb = _fallback_verdict(payload)
            fb["reason"] = f"{fb['reason']} (엔진 오류 폴백: {exc})"
            return fb, "fallback_on_error", {"error": str(exc)}

    return _fallback_verdict(payload), "fallback_no_engine", None


def render_verdict_banner(result: Dict[str, Any], stock_name: str, ticker: str, price: float) -> None:
    action = str(result.get("action", "HOLD")).upper()
    rank = result.get("rank", 8)
    qty_ratio = float(result.get("qty_ratio", 0.0))
    sell_pct = int(round(qty_ratio * 100))
    reason = result.get("reason", "규칙 평가 완료")

    title_target = f"{stock_name} ({ticker})" if stock_name and stock_name != ticker else ticker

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
                {badge} · {title_target} · 기준가 {price:,.2f} · Rank {rank}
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
        fig.add_trace(go.Scatter(x=df.index, y=ma20, mode="lines", name="20일선", line=dict(width=1.5, color="#38bdf8")))
        fig.add_trace(go.Scatter(x=df.index, y=ma60, mode="lines", name="60일선", line=dict(width=1.5, color="#a78bfa")))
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


if "grace_days" not in st.session_state:
    st.session_state["grace_days"] = 0

with st.sidebar:
    st.header("1. 포지션 & 내러티브")
    ticker = st.text_input("종목 티커 (6자리 숫자 가능)", value="011200").strip().upper()
    period = st.selectbox("차트 기간", ["3mo", "6mo", "1y", "2y"], index=2)
    auto_fetch = st.checkbox("yfinance 자동 시세 조회", value=True)

    df_ohlcv, fetch_err, resolved_ticker = (None, "", ticker)
    if auto_fetch:
        df_ohlcv, fetch_err, resolved_ticker = fetch_ohlcv(ticker, period=period)
        if fetch_err:
            st.caption(f"⚠️ {fetch_err}")
        elif resolved_ticker != ticker:
            st.caption(f"자동 매칭: {ticker} → {resolved_ticker}")

    stock_name = resolve_stock_name(resolved_ticker)
    market_label = get_market_label(resolved_ticker)
    if stock_name:
        st.caption(f"종목명: **{stock_name}** ({market_label})")

    default_price = float(df_ohlcv["Close"].iloc[-1]) if df_ohlcv is not None and not df_ohlcv.empty else 24700.0
    default_high = float(df_ohlcv["High"].max()) if df_ohlcv is not None and not df_ohlcv.empty else max(25100.0, default_price)
    default_entry = round(default_price * 0.97, 2) if df_ohlcv is not None and not df_ohlcv.empty else 24000.0

    entry_price = st.number_input("진입가", min_value=0.01, value=default_entry, step=100.0, key=f"entry_{resolved_ticker}")
    current_price = st.number_input("현재가 / 체결가", min_value=0.01, value=round(default_price, 2), step=100.0, key=f"curr_{resolved_ticker}")
    high_price = st.number_input("보유 중 최고가", min_value=0.01, value=round(max(default_high, current_price), 2), step=100.0, key=f"high_{resolved_ticker}")
    ratchet_on = st.checkbox("Ratchet Floor 자동 계산", value=True)
    narrative_status = st.selectbox("내러티브 상태", ["유지", "주의", "붕괴", "무효"], index=0)

    st.header("2. 시장 조류 (M)")
    auto_regime_on = st.checkbox("지수 기반 자동 판정", value=True)
    regime_info = detect_market_regime(resolved_ticker) if auto_regime_on else {
        "benchmark": get_benchmark_ticker(resolved_ticker),
        "regime": "밀물",
        "distribution_days": 2,
        "summary": "자동 판정 꺼짐 (수동 모드)",
        "ok": False,
    }
    st.caption(regime_info["summary"])

    regime_options = ["밀물", "중립", "썰물"]
    auto_regime_idx = regime_options.index(regime_info["regime"]) if regime_info["regime"] in regime_options else 0
    regime = st.selectbox(
        "레짐",
        regime_options,
        index=auto_regime_idx,
        key=f"regime_{resolved_ticker}_{regime_info['regime']}",
    )
    distribution_days = st.slider(
        "25일 분배일 누적",
        0,
        10,
        int(regime_info["distribution_days"]),
        key=f"dist_{resolved_ticker}_{regime_info['distribution_days']}",
    )
    loss_streak = st.number_input("연속 손절 횟수", min_value=0, max_value=10, value=0)

    st.header("3. 유예 / 상태 제어")
    st.caption(f"현재 유예 잔여일: {st.session_state['grace_days']}일")
    reset_pos = st.checkbox("이번 실행 시 포지션 상태 초기화", value=False)

st.title("수익지킴이 PRO v3")
st.markdown(
    f"""
    <div style="
        display:flex;
        align-items:baseline;
        gap:10px;
        margin:-4px 0 8px 0;
    ">
        <span style="font-size:24px;font-weight:800;color:#f8fafc;">{stock_name or resolved_ticker}</span>
        <span style="font-size:14px;color:#94a3b8;">{resolved_ticker}</span>
        <span style="
            font-size:12px;
            font-weight:700;
            color:#38bdf8;
            background:#0f2942;
            padding:2px 8px;
            border-radius:999px;
        ">{market_label}</span>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption("내러티브 게이트 · 시장 조류(M) · 계단식 수익 잠금(Ratchet Floor) · 3연패 서킷브레이커")

ratchet_floor = compute_ratchet_floor(entry_price, high_price, ratchet_on)
pnl_pct = ((current_price - entry_price) / entry_price * 100.0) if entry_price > 0 else 0.0
dd_high_pct = ((current_price - high_price) / high_price * 100.0) if high_price > 0 else 0.0

ma20_val = float(df_ohlcv["Close"].rolling(20).mean().iloc[-1]) if df_ohlcv is not None and len(df_ohlcv) >= 20 else None
ma50_val = float(df_ohlcv["Close"].rolling(50).mean().iloc[-1]) if df_ohlcv is not None and len(df_ohlcv) >= 50 else None
ma200_val = float(df_ohlcv["Close"].rolling(200).mean().iloc[-1]) if df_ohlcv is not None and len(df_ohlcv) >= 200 else None

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("시장 조류", f"{regime}", f"{regime_info['benchmark']} · 분배 {distribution_days}")
k2.metric("현재가", f"{current_price:,.2f}", f"{pnl_pct:+.1f}%")
k3.metric("최고가", f"{high_price:,.2f}", f"{dd_high_pct:+.1f}%")
k4.metric("잠금 바닥선", f"{ratchet_floor:,.2f}" if ratchet_floor else "미설정", "Ratchet Floor")
k5.metric("3연패 차단", "차단됨" if loss_streak >= 3 else "정상", f"연속손절 {loss_streak}회")

col_btn1, col_btn2 = st.columns([3, 1])
with col_btn1:
    run_eval = st.button("오늘 매도 판정 실행", type="primary", use_container_width=True)
with col_btn2:
    if st.button("8주 유예(+40일) 부여", use_container_width=True):
        st.session_state["grace_days"] += 40
        st.toast(f"유예 잔여일: {st.session_state['grace_days']}일")

payload = {
    "ticker": resolved_ticker,
    "stock_name": stock_name,
    "benchmark": regime_info["benchmark"],
    "auto_regime": regime_info["regime"],
    "entry_price": entry_price,
    "current_price": current_price,
    "high_price": high_price,
    "ratchet_floor": ratchet_floor,
    "narrative_status": narrative_status,
    "regime": regime,
    "distribution_days": distribution_days,
    "loss_streak": loss_streak,
    "grace_days": st.session_state["grace_days"],
    "ma20": ma20_val,
    "ma50": ma50_val,
    "ma200": ma200_val,
}

verdict_key = f"last_verdict_{resolved_ticker}"
if verdict_key not in st.session_state or run_eval or reset_pos:
    st.session_state[verdict_key] = call_engine_safely(payload, reset_state=reset_pos)

verdict, source, raw = st.session_state[verdict_key]
render_verdict_banner(verdict, stock_name, resolved_ticker, current_price)

with st.expander("엔진 진단 (호출 출처 / 원본 상태)"):
    st.caption(f"판정 출처: {source}")
    st.json({"payload": payload, "engine_raw": raw})

fig = build_price_chart(
    df=df_ohlcv,
    ticker=f"{stock_name} ({resolved_ticker})" if stock_name and stock_name != resolved_ticker else resolved_ticker,
    entry_price=entry_price,
    high_price=high_price,
    current_price=current_price,
    ratchet_floor=ratchet_floor,
)
st.plotly_chart(fig, use_container_width=True)
