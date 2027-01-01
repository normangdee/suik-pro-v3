from __future__ import annotations

import pandas as pd
import streamlit as st

from sell_engine_v3 import (
    AccountState,
    BarInput,
    EngineConfig,
    MarketContext,
    MarketRegime,
    NarrativeStatus,
    PositionState,
    evaluate_sell_signal,
)

st.set_page_config(page_title="수익지킴이 PRO v3", page_icon="🛡️", layout="wide")


def init_state() -> None:
    if "cfg" not in st.session_state:
        st.session_state.cfg = EngineConfig()
    if "acct" not in st.session_state:
        st.session_state.acct = AccountState()
    if "pos" not in st.session_state:
        st.session_state.pos = PositionState(symbol="NVDA", entry_price=100.0, entry_day=0, fast_leader_grace_until=40)
    if "logs" not in st.session_state:
        st.session_state.logs = []


def main() -> None:
    init_state()
    cfg: EngineConfig = st.session_state.cfg
    acct: AccountState = st.session_state.acct
    pos: PositionState = st.session_state.pos

    st.title("수익지킴이 PRO v3")
    st.caption("내러티브 게이트 · 시장 조류(M) · 계단식 수익 잠금(Ratchet Floor) · 3연패 서킷브레이커")

    with st.sidebar:
        st.header("1. 포지션 & 내러티브")
        pos.symbol = st.text_input("종목", value=pos.symbol)
        pos.entry_price = st.number_input("진입가", min_value=0.01, value=float(pos.entry_price), step=1.0)
        nar_map = {"유지": NarrativeStatus.INTACT, "약화": NarrativeStatus.WEAKENED, "소멸": NarrativeStatus.DISSOLVED}
        pos.narrative = nar_map[st.selectbox("내러티브 상태", list(nar_map.keys()), index=0)]

        st.header("2. 시장 조류 (M)")
        reg_map = {"밀물": MarketRegime.TIDE_IN, "경계": MarketRegime.CAUTION, "썰물": MarketRegime.TIDE_OUT}
        regime = reg_map[st.selectbox("레짐", list(reg_map.keys()), index=0)]
        dist_days = st.slider("25일 분배일 누적", 0, 10, 2)
        idx_below_20 = st.checkbox("지수 20일선 하회", value=False)
        ftd = st.checkbox("FTD 확인", value=False)
        lagging = st.checkbox("부진주(lagging)", value=False)

        st.header("3. 당일 차트·수급")
        day_idx = st.number_input("거래일", min_value=1, value=10, step=1)
        open_px = st.number_input("시가", min_value=0.01, value=125.0, step=1.0)
        close_px = st.number_input("종가", min_value=0.01, value=122.0, step=1.0)
        ma10 = st.number_input("MA10", min_value=0.0, value=124.0, step=1.0)
        ma20 = st.number_input("MA20", min_value=0.0, value=118.0, step=1.0)
        ma50 = st.number_input("MA50", min_value=0.0, value=105.0, step=1.0)
        ma200 = st.number_input("MA200", min_value=0.0, value=75.0, step=1.0)
        ma20_w = st.number_input("주봉 20주선", min_value=0.0, value=95.0, step=1.0)

        weekly_conf = st.checkbox("주봉 종가 확정", value=False)
        vol_50 = st.checkbox("50일선 대량거래 이탈", value=False)
        selloff = st.checkbox("급락 장대음봉", value=False)
        sup_brk = st.checkbox("핵심 매물대 붕괴", value=False)
        div_exit = st.checkbox("RSI다이버전스+MACD데드+수급이탈", value=False)
        climax = st.checkbox("클라이맥스/소진갭", value=False)
        val_hot = st.checkbox("극단적 밸류 과열", value=False)
        pivot_20 = st.checkbox("피벗 +20% 도달", value=True)

        run_demo = st.button("고점 반납 샘플 실행", use_container_width=True)
        if st.button("계좌·포지션 전체 초기화", use_container_width=True):
            st.session_state.pos = PositionState(symbol=pos.symbol, entry_price=pos.entry_price, entry_day=0, fast_leader_grace_until=40)
            st.session_state.acct = AccountState()
            st.session_state.logs = []
            st.rerun()

    market = MarketContext(regime=regime, index_below_ma20=idx_below_20, dist_days_25d=dist_days, ftd_confirmed=ftd, is_lagging_stock=lagging)
    bar = BarInput(
        day_idx=int(day_idx), open_price=float(open_px), close_price=float(close_px),
        ma10=ma10 or None, ma20=ma20 or None, ma50=ma50 or None, ma200=ma200 or None, ma20_weekly=ma20_w or None,
        weekly_close_confirmed=weekly_conf, vol_surge_50d_breakdown=vol_50, sudden_selloff_spike=selloff,
        support_broken=sup_brk, rsi_bearish_div=div_exit, macd_dead_cross=div_exit, smart_money_outflow=div_exit,
        climax_or_exhaustion_gap=climax, extreme_valuation_overheat=val_hot, pivot_reached_20pct=pivot_20,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("시장 조류", regime.value.upper(), f"분배일 {dist_days}")
    k2.metric("잔여 비중", f"{pos.qty_ratio * 100:.1f}%", f"누적실현 {pos.realized_pnl_weighted:+.1%}")
    k3.metric("최고가", f"{pos.peak_price:.2f}", f"{(pos.peak_price / pos.entry_price - 1):+.1%}")
    k4.metric("잠금 바닥선", "미설정" if pos.floor_pnl is None else f"{pos.floor_pnl:+.1%}", "Ratchet Floor")
    k5.metric("3연패 차단", "잠금" if acct.buy_locked else "정상", f"연속손절 {acct.consecutive_stops}회")

    c_btn1, c_btn2 = st.columns(2)
    eval_clicked = c_btn1.button("오늘 매도 판정 실행", type="primary", use_container_width=True)
    grace_clicked = c_btn2.button("8주 유예(+40일) 부여", use_container_width=True)

    if grace_clicked:
        pos.fast_leader_grace_until = bar.day_idx + cfg.grace_days
        st.success(f"{pos.fast_leader_grace_until}일차까지 8주 유예가 적용되었습니다.")

    if run_demo:
        st.session_state.pos = PositionState(symbol=pos.symbol, entry_price=100.0, entry_day=0, fast_leader_grace_until=40)
        st.session_state.acct = AccountState()
        pos = st.session_state.pos
        acct = st.session_state.acct
        demo_mkt = MarketContext(regime=MarketRegime.TIDE_IN, dist_days_25d=2)
        demo_bars = [
            BarInput(1, 102, 118, 110, 105, 98, 70, 92, False, pivot_reached_20pct=True),
            BarInput(5, 120, 145, 132, 122, 105, 75, 96, False, climax_or_exhaustion_gap=True, pivot_reached_20pct=True),
            BarInput(12, 138, 130, 128, 124, 108, 78, 98, False, pivot_reached_20pct=True),
            BarInput(18, 126, 122, 125, 123, 110, 80, 100, True, pivot_reached_20pct=True),
        ]
        rows = []
        for b in demo_bars:
            d = evaluate_sell_signal(pos, b, demo_mkt, acct, cfg)
            rows.append({"day": b.day_idx, "close": b.close_price, "action": d.action, "rank": d.priority_rank, "rule": d.rule_code, "rem_qty": round(pos.qty_ratio, 2), "floor": pos.floor_pnl, "realized_pnl": round(pos.realized_pnl_weighted, 4)})
        st.session_state.logs = rows

    if eval_clicked:
        d = evaluate_sell_signal(pos, bar, market, acct, cfg)
        st.session_state.logs.append({"day": bar.day_idx, "close": bar.close_price, "action": d.action, "rank": d.priority_rank, "rule": d.rule_code, "rem_qty": round(pos.qty_ratio, 2), "floor": pos.floor_pnl, "realized_pnl": round(pos.realized_pnl_weighted, 4)})
        msg = f"**{d.action}** · Rank {d.priority_rank} (`{d.rule_code}`) — {d.reason} | 체결가 {d.execution_price:.2f}"
        {"HOLD": st.info, "TRIM": st.warning, "EXIT_ALL": st.error}[d.action](msg)

    st.divider()
    if st.session_state.logs:
        df = pd.DataFrame(st.session_state.logs)
        st.line_chart(df.set_index("day")[["close"]])
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.download_button("판정 로그 CSV 다운로드", df.to_csv(index=False).encode("utf-8-sig"), "suik_pro_logs.csv", "text/csv")


if __name__ == "__main__":
    main()