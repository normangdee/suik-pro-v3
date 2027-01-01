from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class NarrativeStatus(str, Enum):
    INTACT = "intact"        # 유지
    WEAKENED = "weakened"    # 약화(방어 상향)
    DISSOLVED = "dissolved"  # 소멸(전량 청산 후보)


class MarketRegime(str, Enum):
    TIDE_IN = "tide_in"      # 밀물(확장)
    CAUTION = "caution"      # 경계(분배일 누적)
    TIDE_OUT = "tide_out"    # 썰물(분배일 과다 또는 20일선 하회)


@dataclass
class EngineConfig:
    fee_rate: float = 0.0015              # 편도 수수료+세금 근사치(0.15%)
    slippage_rate: float = 0.002          # 기본 슬리피지(0.20%)
    gap_slippage_mult: float = 1.5        # 급락/이탈 시 슬리피지 가중치

    base_stop_loss: float = -0.075        # -7.5%
    tide_out_stop_loss: float = -0.05     # 썰물장 단축 손절 -5.0%
    grace_days: int = 40                  # 약 8거래주 유예 기간

    # 계단식 수익 잠금(Ratchet Floor): (고점수익 임계, 최소보장 수익률)
    ratchet_tiers: Tuple[Tuple[float, float], ...] = (
        (0.40, 0.25),
        (0.25, 0.12),
        (0.15, 0.00),
    )

    ma200_overheat_mult: float = 1.80     # 200일선 +80%
    trim_ratio_default: float = 0.35      # 과열/분배 분할 회수 비율
    circuit_breaker_losses: int = 3       # 연속 손절 3회 시 매수 중단


@dataclass
class MarketContext:
    regime: MarketRegime
    index_below_ma20: bool = False
    dist_days_25d: int = 0
    ftd_confirmed: bool = False
    is_lagging_stock: bool = False


@dataclass
class BarInput:
    day_idx: int
    open_price: float
    close_price: float
    ma10: Optional[float] = None
    ma20: Optional[float] = None
    ma50: Optional[float] = None
    ma200: Optional[float] = None
    ma20_weekly: Optional[float] = None
    weekly_close_confirmed: bool = False
    vol_surge_50d_breakdown: bool = False
    sudden_selloff_spike: bool = False
    support_broken: bool = False
    rsi_bearish_div: bool = False
    macd_dead_cross: bool = False
    smart_money_outflow: bool = False
    climax_or_exhaustion_gap: bool = False
    extreme_valuation_overheat: bool = False
    pivot_reached_20pct: bool = False


@dataclass
class PositionState:
    symbol: str
    entry_price: float
    entry_day: int
    qty_ratio: float = 1.0
    peak_price: float = 0.0
    floor_pnl: Optional[float] = None
    fast_leader_grace_until: int = -1
    trimmed_ma20_in_tide_out: bool = False
    trimmed_overheat: bool = False
    narrative: NarrativeStatus = NarrativeStatus.INTACT
    realized_pnl_weighted: float = 0.0
    history: List[Dict[str, object]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.peak_price <= 0.0:
            self.peak_price = self.entry_price


@dataclass
class AccountState:
    consecutive_stops: int = 0
    buy_locked: bool = False
    review_required: bool = False


@dataclass
class SellDecision:
    action: str                            # HOLD | TRIM | EXIT_ALL
    sell_fraction_of_remaining: float      # 잔량 대비 매도 비율(0.0 ~ 1.0)
    effective_sell_ratio_of_initial: float # 초기 비중 대비 매도 비율
    execution_price: float
    priority_rank: int
    rule_code: str
    reason: str


def _effective_price(close_price: float, open_price: float, cfg: EngineConfig, stressed: bool) -> float:
    base_px = min(open_price, close_price) if stressed else close_price
    slip = cfg.slippage_rate * (cfg.gap_slippage_mult if stressed else 1.0)
    return max(0.01, base_px * (1.0 - slip - cfg.fee_rate))


def _update_ratchet_floor(pos: PositionState, cfg: EngineConfig) -> None:
    peak_pnl = (pos.peak_price - pos.entry_price) / pos.entry_price
    for threshold, floor in cfg.ratchet_tiers:
        if peak_pnl >= threshold:
            pos.floor_pnl = floor if pos.floor_pnl is None else max(pos.floor_pnl, floor)
            break


def _record_trade_outcome(acct: AccountState, pnl_pct: float, market: MarketContext, cfg: EngineConfig) -> None:
    if pnl_pct <= cfg.base_stop_loss:
        acct.consecutive_stops += 1
    elif pnl_pct > 0:
        acct.consecutive_stops = 0

    if acct.consecutive_stops >= cfg.circuit_breaker_losses:
        acct.buy_locked = True
        acct.review_required = True

    if acct.buy_locked and market.ftd_confirmed and market.regime == MarketRegime.TIDE_IN:
        acct.review_required = False


def evaluate_sell_signal(
    pos: PositionState,
    bar: BarInput,
    market: MarketContext,
    acct: AccountState,
    cfg: EngineConfig,
) -> SellDecision:
    if pos.qty_ratio <= 0.0:
        return SellDecision("HOLD", 0.0, 0.0, bar.close_price, 99, "FLAT", "이미 전량 청산됨")

    pos.peak_price = max(pos.peak_price, bar.close_price)
    _update_ratchet_floor(pos, cfg)

    current_pnl = (bar.close_price - pos.entry_price) / pos.entry_price
    in_grace = bar.day_idx <= pos.fast_leader_grace_until

    def commit(rank: int, code: str, reason: str, frac_remaining: float, stressed: bool) -> SellDecision:
        frac = max(0.0, min(1.0, frac_remaining))
        exec_px = _effective_price(bar.close_price, bar.open_price, cfg, stressed)
        sold_initial = pos.qty_ratio * frac
        pnl_leg = (exec_px - pos.entry_price) / pos.entry_price

        pos.realized_pnl_weighted += sold_initial * pnl_leg
        pos.qty_ratio = max(0.0, pos.qty_ratio - sold_initial)
        action = "EXIT_ALL" if pos.qty_ratio <= 1e-9 else "TRIM"
        if action == "EXIT_ALL":
            pos.qty_ratio = 0.0
            _record_trade_outcome(acct, pnl_leg, market, cfg)

        pos.history.append({
            "day": bar.day_idx,
            "code": code,
            "action": action,
            "sold_initial": round(sold_initial, 4),
            "px": round(exec_px, 2),
        })
        return SellDecision(action, frac, sold_initial, exec_px, rank, code, reason)

    # Rank 0: 비즈니스 내러티브 소멸
    if pos.narrative == NarrativeStatus.DISSOLVED:
        return commit(0, "NARRATIVE_DISSOLVED", "비즈니스 내러티브 소멸로 전량 청산", 1.0, stressed=False)

    # Rank 1: 생존 손절(8주 유예 불가)
    stop_cut = cfg.tide_out_stop_loss if market.regime == MarketRegime.TIDE_OUT else cfg.base_stop_loss
    if current_pnl <= stop_cut:
        return commit(1, "STOP_LOSS", f"손절선({stop_cut:.1%}) 하회", 1.0, stressed=True)

    # Rank 2: 구조·수급 붕괴(8주 유예 불가)
    smart_money_exit = bar.rsi_bearish_div and bar.macd_dead_cross and bar.smart_money_outflow
    structure_break = (
        bar.vol_surge_50d_breakdown
        or bar.sudden_selloff_spike
        or bar.support_broken
        or smart_money_exit
    )
    if structure_break:
        frac = 1.0 if (bar.support_broken and smart_money_exit) else 0.65
        return commit(2, "STRUCTURE_BREAK", "50일선/매물대/급락/수급 붕괴", frac, stressed=True)

    # Rank 3: 20주선 종가 하향 이탈(중기 추세 종결)
    if bar.weekly_close_confirmed and bar.ma20_weekly is not None and bar.close_price < bar.ma20_weekly:
        return commit(3, "MA20W_BREAK", "주봉 20주선 종가 이탈로 전량 청산", 1.0, stressed=True)

    # Rank 4: 계단식 수익 잠금(Ratchet Floor)
    if pos.floor_pnl is not None and current_pnl < pos.floor_pnl:
        return commit(4, "RATCHET_FLOOR", f"잠금 바닥선({pos.floor_pnl:+.1%}) 하회", 1.0, stressed=False)

    # Rank 5: 시장 조류(M) 연동 방어
    dist_alert = market.dist_days_25d >= 4 and market.index_below_ma20
    if market.regime == MarketRegime.TIDE_OUT or dist_alert:
        if market.is_lagging_stock:
            return commit(5, "REGIME_LAGGING_EXIT", "시장 썰물·분배일 누적 시 부진주 정리", 1.0, stressed=True)
        if not pos.trimmed_ma20_in_tide_out and bar.ma20 is not None and bar.close_price < bar.ma20:
            pos.trimmed_ma20_in_tide_out = True
            return commit(5, "REGIME_MA20_TRIM", "썰물장 20일선 하회 시 잔량 30% 축소", 0.30, stressed=False)

    # Rank 6: 과열·분배 선제 회수
    overheated = (
        (bar.ma200 is not None and bar.close_price >= bar.ma200 * cfg.ma200_overheat_mult)
        or bar.climax_or_exhaustion_gap
        or bar.extreme_valuation_overheat
    )
    if overheated and not pos.trimmed_overheat:
        pos.trimmed_overheat = True
        frac = 0.25 if in_grace else cfg.trim_ratio_default
        return commit(6, "OVERHEAT_TRIM", "과열/클라이맥스/분배 선제 회수", frac, stressed=False)

    # Rank 7: 추세 연장 가이드(10일선 이탈)
    if not in_grace and bar.pivot_reached_20pct and bar.ma10 is not None and bar.close_price < bar.ma10:
        return commit(7, "MA10_TRAIL_EXIT", "목표 초과 후 10일선 이탈", 1.0, stressed=False)

    return SellDecision("HOLD", 0.0, 0.0, bar.close_price, 8, "HOLD", "보유 유지")