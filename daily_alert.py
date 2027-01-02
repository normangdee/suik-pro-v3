import csv
import os
import re
import smtplib
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from app import analyze_market_tide, fetch_stock_data

BASE_DIR = Path(__file__).resolve().parent
PORTFOLIO_PATH = BASE_DIR / "portfolio.csv"

DEFAULT_WINDOW_DAYS = 5  # 최근 5거래일 기준
DEFAULT_INCLUDE_ALL = True  # 이상 없어도 매일 전체 리포트 메일 발송
STALE_WARN_DAYS = 5
ALERT_GRADES = {"경고", "위험"}
GRADE_ORDER = {"위험": 0, "경고": 1, "안전": 2}

STAR_WEIGHTS = {
    1: 2,  # 주가 상승 중 MACD 하락
    2: 1,  # 20일선 이격도 과열 (+15.0% 이상)
    3: 1,  # 시그마 과도 음수 (확장창 내 20일 수익률 Z-score <= -2.0σ)
    4: 3,  # 20일선 이탈 + 거래량 증가 (⑥과 max 반영)
    5: 3,  # 20일선 하락 전환 (⑨와 max 반영)
    6: 5,  # 이탈·반등실패·거래량 (④와 max 반영)
    7: 5,  # 폭발거래량·윗꼬리·약세·하락
    8: 2,  # 가격 상승 + 거래량 감소 + MACD 하락
    9: 5,  # 20일선·60일선·20주선 동시 하향 (⑤와 max 반영)
}

STAR_LABELS = {
    1: "주가 상승 중 MACD 하락",
    2: "20일선 이격도 과열",
    3: "시그마 과도 음수",
    4: "20일선 이탈 + 거래량 증가",
    5: "20일선 하락 전환",
    6: "이탈·반등실패·거래량",
    7: "폭발거래량·윗꼬리·약세·하락",
    8: "가격 상승 + 거래량 감소 + MACD 하락",
    9: "20일선·60일선·20주선 동시 하향",
}

KR_NAME_MAP = {
    "178320": "서진시스템",
    "000250": "삼천당제약",
    "247540": "에코프로비엠",
    "0039P0": "매드업",
    "051160": "지어소프트",
    "486990": "노타",
    "300080": "플리토",
    "028050": "삼성E&A",
    "011200": "HMM",
    "150900": "파수AI",
    "263860": "지니언스",
}

US_NAME_MAP = {
    "SGOV": "SGOV (iShares 0-3 Month Treasury Bond ETF)",
    "VCEL": "베리셀",
    "WELL": "웰타워",
    "IBB": "IBB (iShares Biotechnology ETF)",
    "REGN": "리제네론 파마슈티컬스",
    "SNY": "사노피 ADR",
    "ONC": "비원 메디슨스 ADR",
    "A": "애질런트 테크놀로지스",
    "BUG": "BUG (Global X Cybersecurity ETF)",
    "PANW": "팔로 알토 네트웍스",
    "ATEN": "A10 네트웍스",
    "BB": "블랙베리",
    "FFIV": "F5",
    "FTNT": "포티넷",
    "ANET": "아리스타 네트웍스",
    "OKTA": "옥타",
    "RBRK": "루브릭",
}

_NAME_LOOKUP_CACHE: dict[str, str] = {}


def _normalize_kr_code(ticker: str) -> str:
    return re.sub(r"\.(KS|KQ|KN)$", "", str(ticker or "").strip().upper())


def _lookup_kr_name(ticker: str, fallback_name: str = "") -> str:
    if fallback_name:
        return fallback_name.strip()

    raw = str(ticker or "").strip()
    code = _normalize_kr_code(raw)
    is_kr_like = bool(re.fullmatch(r"[0-9A-Z]{6}", code)) and (
        raw.upper().endswith((".KS", ".KQ", ".KN")) or code.isdigit() or code in KR_NAME_MAP
    )
    if not is_kr_like:
        return raw

    if code in KR_NAME_MAP:
        return KR_NAME_MAP[code]
    if code in _NAME_LOOKUP_CACHE:
        return _NAME_LOOKUP_CACHE[code]

    try:
        from pykrx import stock as krx_stock  # type: ignore

        name = krx_stock.get_market_ticker_name(code)
        if name:
            _NAME_LOOKUP_CACHE[code] = str(name).strip()
            return _NAME_LOOKUP_CACHE[code]
    except Exception:
        pass

    try:
        import yfinance as yf  # type: ignore

        yf_ticker = raw if "." in raw else f"{code}.KQ"
        info = yf.Ticker(yf_ticker).info or {}
        name = info.get("shortName") or info.get("longName") or ""
        if name:
            _NAME_LOOKUP_CACHE[code] = str(name).strip()
            return _NAME_LOOKUP_CACHE[code]
    except Exception:
        pass

    _NAME_LOOKUP_CACHE[code] = raw
    return raw


def _lookup_name(ticker: str, fallback_name: str = "") -> str:
    if fallback_name:
        return fallback_name.strip()

    raw = str(ticker or "").strip()
    upper = raw.upper()

    if upper in US_NAME_MAP:
        return US_NAME_MAP[upper]

    code = _normalize_kr_code(raw)
    if code in KR_NAME_MAP:
        return KR_NAME_MAP[code]

    return _lookup_kr_name(raw, fallback_name="")


def _format_display_label(ticker: str, name: str | None = None) -> str:
    resolved = _lookup_name(ticker, fallback_name=name or "")
    if resolved and resolved != ticker:
        return f"{resolved}({ticker})"
    return ticker


def load_portfolio(csv_path: Path = PORTFOLIO_PATH) -> list[dict]:
    if not csv_path.exists():
        raise FileNotFoundError(f"portfolio.csv를 찾을 수 없습니다: {csv_path}")

    items = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ticker = (row.get("ticker") or row.get("symbol") or "").strip()
            if not ticker:
                continue
            name = (row.get("name") or row.get("종목명") or "").strip()
            market_hint = (row.get("market") or "").strip()
            buy_price_raw = (row.get("buy_price") or "").strip()
            try:
                buy_price = float(buy_price_raw) if buy_price_raw else None
            except ValueError:
                buy_price = None
            items.append(
                {
                    "ticker": ticker,
                    "name": name,
                    "market": market_hint,
                    "buy_price": buy_price,
                }
            )
    return items


def _fetch_1y_dataframe(raw_ticker: str, market_hint: str = "") -> tuple[str | None, bool, pd.DataFrame]:
    try:
        res = fetch_stock_data(raw_ticker, period="1y")
    except TypeError:
        res = fetch_stock_data(raw_ticker)

    if isinstance(res, tuple) and len(res) == 3:
        ticker, is_kr, df = res
        return ticker, bool(is_kr), df if isinstance(df, pd.DataFrame) else pd.DataFrame()
    if isinstance(res, tuple) and len(res) == 2:
        ticker, df = res
        is_kr = market_hint.upper() in {"KR", "KS", "KQ"} or str(raw_ticker).endswith((".KS", ".KQ"))
        return ticker, is_kr, df if isinstance(df, pd.DataFrame) else pd.DataFrame()
    return None, False, pd.DataFrame()


def _format_dt(idx_val) -> str:
    return idx_val.strftime("%Y-%m-%d") if hasattr(idx_val, "strftime") else str(idx_val)


def compute_freshness_and_split_guard(df: pd.DataFrame, run_date_str: str) -> dict:
    if df is None or df.empty:
        return {"as_of": "N/A", "stale_days": None, "anomaly": "데이터없음"}

    d = df.sort_index()
    last_idx = d.index[-1]
    as_of = _format_dt(last_idx)

    stale_days = None
    try:
        run_dt = datetime.strptime(run_date_str, "%Y-%m-%d").date()
        last_dt = last_idx.date() if hasattr(last_idx, "date") else datetime.strptime(as_of[:10], "%Y-%m-%d").date()
        stale_days = max(0, (run_dt - last_dt).days)
    except Exception:
        stale_days = None

    close = d["Close"].astype(float)
    pct = close.pct_change().dropna()
    anomaly = ""
    if not pct.empty:
        min_ret = float(pct.min()) * 100.0
        max_ret = float(pct.max()) * 100.0
        if min_ret <= -45.0 or max_ret >= 100.0:
            anomaly = f"분할/급변의심({min_ret:+.1f}%/{max_ret:+.1f}%)"
    if stale_days is not None and stale_days > STALE_WARN_DAYS:
        stale_note = f"기준일지연({stale_days}d)"
        anomaly = f"{anomaly}, {stale_note}" if anomaly else stale_note

    return {"as_of": as_of, "stale_days": stale_days, "anomaly": anomaly}


def compute_midterm_context(df: pd.DataFrame) -> dict:
    if df is None or df.empty or len(df) < 25:
        return {
            "ret_1w_pct": None,
            "ret_1m_pct": None,
            "ret_3m_pct": None,
            "dd_3m_pct": None,
            "trend_1_3m": "데이터부족",
        }

    close = df["Close"].sort_index().astype(float)
    last_close = float(close.iloc[-1])

    idx_1w = max(0, len(close) - 6)
    idx_1m = max(0, len(close) - 21)
    idx_3m = max(0, len(close) - 63)

    base_1w = float(close.iloc[idx_1w])
    base_1m = float(close.iloc[idx_1m])
    base_3m = float(close.iloc[idx_3m])
    high_3m = float(close.iloc[idx_3m:].max())

    ret_1w_pct = (last_close / base_1w - 1.0) * 100.0 if base_1w > 0 else None
    ret_1m_pct = (last_close / base_1m - 1.0) * 100.0 if base_1m > 0 else None
    ret_3m_pct = (last_close / base_3m - 1.0) * 100.0 if base_3m > 0 else None
    dd_3m_pct = (last_close / high_3m - 1.0) * 100.0 if high_3m > 0 else None

    if ret_3m_pct is not None and ret_3m_pct <= -15.0:
        trend_1_3m = "중기하락"
    elif ret_3m_pct is not None and ret_3m_pct >= 15.0 and (dd_3m_pct is not None and dd_3m_pct <= -8.0):
        trend_1_3m = "고점조정"
    elif ret_1m_pct is not None and ret_1m_pct < 0:
        trend_1_3m = "단기약세"
    else:
        trend_1_3m = "중기유지"

    return {
        "ret_1w_pct": ret_1w_pct,
        "ret_1m_pct": ret_1m_pct,
        "ret_3m_pct": ret_3m_pct,
        "dd_3m_pct": dd_3m_pct,
        "trend_1_3m": trend_1_3m,
    }


def _compute_weekly_ma20_down(df: pd.DataFrame) -> tuple[bool, str]:
    if not isinstance(df.index, pd.DatetimeIndex):
        return False, "주봉미확인"

    weekly_close = df["Close"].sort_index().astype(float).resample("W-FRI").last().dropna()
    if len(weekly_close) < 22:
        return False, "주봉부족"

    w_ma20 = weekly_close.rolling(20).mean().dropna()
    if len(w_ma20) < 2:
        return False, "주봉이평부족"

    is_down = bool(w_ma20.iloc[-1] < w_ma20.iloc[-2])
    return is_down, f"20주선 {'↓' if is_down else '→/↑'}"


def _score_stars_exclusive(hits: dict[int, bool], tide: str = "flood") -> tuple[int, int, str, str]:
    star_1 = STAR_WEIGHTS[1] if hits.get(1) else 0
    star_2 = STAR_WEIGHTS[2] if hits.get(2) else 0
    star_3 = STAR_WEIGHTS[3] if hits.get(3) else 0
    star_46 = max(
        STAR_WEIGHTS[4] if hits.get(4) else 0,
        STAR_WEIGHTS[6] if hits.get(6) else 0,
    )
    star_7 = STAR_WEIGHTS[7] if hits.get(7) else 0
    star_8 = STAR_WEIGHTS[8] if hits.get(8) else 0
    star_59 = max(
        STAR_WEIGHTS[5] if hits.get(5) else 0,
        STAR_WEIGHTS[9] if hits.get(9) else 0,
    )

    star_count = star_1 + star_2 + star_3 + star_46 + star_7 + star_8 + star_59
    max_stars = (
        STAR_WEIGHTS[1]
        + STAR_WEIGHTS[2]
        + STAR_WEIGHTS[3]
        + max(STAR_WEIGHTS[4], STAR_WEIGHTS[6])
        + STAR_WEIGHTS[7]
        + STAR_WEIGHTS[8]
        + max(STAR_WEIGHTS[5], STAR_WEIGHTS[9])
    )

    danger_min = 5 if tide == "ebb_danger" else 6
    warn_min = 3

    if star_count >= danger_min or (hits.get(6) and hits.get(7)):
        grade = "위험"
        action = "실제 매도 검토"
    elif star_count >= warn_min:
        grade = "경고"
        action = "주의(비중·손절선 점검)"
    else:
        grade = "안전"
        action = "관찰"

    return star_count, max_stars, grade, action


def compute_star_risk(
    df: pd.DataFrame,
    tide: str = "flood",
    window: int = DEFAULT_WINDOW_DAYS,
) -> dict:
    w = max(3, min(7, int(window)))
    empty_hits = {k: False for k in range(1, 10)}
    context = compute_midterm_context(df)

    if df is None or df.empty or len(df) < 35:
        star_count, max_stars, grade, action = _score_stars_exclusive(empty_hits, tide=tide)
        details = [{"num": k, "name": STAR_LABELS[k], "hit": False, "note": ""} for k in range(1, 10)]
        return {
            "hits": empty_hits,
            "details": details,
            "star_count": star_count,
            "max_stars": max_stars,
            "grade": grade,
            "action": action,
            "window_days": w,
            "context": context,
        }

    d = df.sort_index().copy()
    close = d["Close"].astype(float)
    open_p = d["Open"].astype(float) if "Open" in d.columns else close
    high = d["High"].astype(float) if "High" in d.columns else close
    low = d["Low"].astype(float) if "Low" in d.columns else close
    vol = d["Volume"].astype(float) if "Volume" in d.columns else pd.Series(0.0, index=d.index)

    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(60).mean()
    vol_ma20 = vol.rolling(20).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26

    ret = close.pct_change()
    std20 = ret.rolling(20).std().replace(0, np.nan)
    sigma_20 = (ret - ret.rolling(20).mean()) / std20

    rng = (high - low).replace(0, np.nan)
    wick_ratio = (high - np.maximum(close, open_p)) / rng
    close_pos = (close - low) / rng
    vol_ratio = vol / vol_ma20.replace(0, np.nan)
    disp_20 = (close - ma20) / ma20.replace(0, np.nan) * 100.0

    n = len(d)
    i = n - 1
    start = max(2, i - w + 1)
    look_w = min(i, w)

    s1 = bool(
        look_w >= 1
        and close.iloc[i] > close.iloc[i - look_w]
        and pd.notna(macd.iloc[i])
        and pd.notna(macd.iloc[i - look_w])
        and macd.iloc[i] < macd.iloc[i - look_w]
    )

    disp_val = float(disp_20.iloc[i]) if pd.notna(disp_20.iloc[i]) else 0.0
    s2 = bool(pd.notna(disp_20.iloc[i]) and disp_val >= 15.0)

    sig_win = sigma_20.iloc[start : i + 1].dropna()
    sig_min = float(sig_win.min()) if not sig_win.empty else 0.0
    s3 = bool(not sig_win.empty and sig_min <= -2.0)

    s4 = False
    hit_4_note = ""
    for k in range(start, i + 1):
        broke = bool(
            pd.notna(ma20.iloc[k - 1])
            and pd.notna(ma20.iloc[k])
            and close.iloc[k - 1] >= ma20.iloc[k - 1]
            and close.iloc[k] < ma20.iloc[k]
        )
        vr = float(vol_ratio.iloc[k]) if pd.notna(vol_ratio.iloc[k]) else 0.0
        if broke and vr >= 1.5:
            s4 = True
            hit_4_note = f"{_format_dt(d.index[k])}, vol {vr:.2f}x"
            break

    ma20_down_5d = bool(
        i >= 5 and pd.notna(ma20.iloc[i]) and pd.notna(ma20.iloc[i - 5]) and ma20.iloc[i] < ma20.iloc[i - 5]
    )
    win_slice = slice(max(0, i - 4), i + 1)
    valid_ma = ma20.iloc[win_slice].notna() & close.iloc[win_slice].notna()
    below_ma20_days = int((close.iloc[win_slice][valid_ma] < ma20.iloc[win_slice][valid_ma]).sum())
    s5 = bool(ma20_down_5d and below_ma20_days >= 3)

    s6 = False
    hit_6_note = ""
    for k in range(max(2, start), i + 1):
        prev_broke = bool(
            pd.notna(ma20.iloc[k - 2])
            and pd.notna(ma20.iloc[k - 1])
            and close.iloc[k - 2] >= ma20.iloc[k - 2]
            and close.iloc[k - 1] < ma20.iloc[k - 1]
        )
        rebound_fail = bool(
            pd.notna(ma20.iloc[k]) and close.iloc[k] <= close.iloc[k - 1] and close.iloc[k] < ma20.iloc[k]
        )
        vr = float(vol_ratio.iloc[k]) if pd.notna(vol_ratio.iloc[k]) else 0.0
        if prev_broke and rebound_fail and vr >= 1.3:
            s6 = True
            hit_6_note = f"{_format_dt(d.index[k])}, vol {vr:.2f}x"
            break

    s7 = False
    hit_7_note = ""
    for k in range(max(1, start), i + 1):
        vr_prev = float(vol_ratio.iloc[k - 1]) if pd.notna(vol_ratio.iloc[k - 1]) else 0.0
        wick_prev = float(wick_ratio.iloc[k - 1]) if pd.notna(wick_ratio.iloc[k - 1]) else 0.0
        pos_prev = float(close_pos.iloc[k - 1]) if pd.notna(close_pos.iloc[k - 1]) else 1.0
        drop_k = bool(close.iloc[k] < close.iloc[k - 1])
        if vr_prev >= 2.0 and wick_prev >= 0.45 and pos_prev <= 0.30 and drop_k:
            s7 = True
            hit_7_note = f"{_format_dt(d.index[k])}, vol {vr_prev:.2f}x"
            break

    vol_down_w = bool(
        look_w >= 1 and pd.notna(vol.iloc[i]) and pd.notna(vol.iloc[i - look_w]) and vol.iloc[i] < vol.iloc[i - look_w]
    )
    vol_below_ma20 = bool(pd.notna(vol_ma20.iloc[i]) and vol.iloc[i] < vol_ma20.iloc[i])
    s8 = bool(s1 and (vol_down_w or vol_below_ma20))

    ma20_down_w = bool(i >= 5 and pd.notna(ma20.iloc[i]) and pd.notna(ma20.iloc[i - 5]) and ma20.iloc[i] < ma20.iloc[i - 5])
    ma60_down_w = bool(
        len(d) >= 65 and pd.notna(ma60.iloc[i]) and pd.notna(ma60.iloc[i - 5]) and ma60.iloc[i] < ma60.iloc[i - 5]
    )
    w20_down, w20_note = _compute_weekly_ma20_down(d)
    s9 = bool(ma20_down_w and ma60_down_w and w20_down)

    hits = {1: s1, 2: s2, 3: s3, 4: s4, 5: s5, 6: s6, 7: s7, 8: s8, 9: s9}
    star_count, max_stars, grade, action = _score_stars_exclusive(hits, tide=tide)

    ma20_note = f"{below_ma20_days}/5일 하회, 5일선 {'↓' if ma20_down_5d else '→/↑'}"
    notes = {
        1: "5일 상승+MACD↓" if s1 else "",
        2: f"{disp_val:+.1f}%" if pd.notna(disp_20.iloc[i]) else "",
        3: f"min {sig_min:.2f}σ" if not sig_win.empty else "",
        4: "⑥ 반영됨(제외)" if (s4 and s6) else hit_4_note,
        5: "⑨ 반영됨(제외)" if (s5 and s9) else ma20_note,
        6: hit_6_note,
        7: hit_7_note,
        8: "거래량 둔화+MACD↓" if s8 else "",
        9: f"20d↓={ma20_down_w}, 60d↓={ma60_down_w}, {w20_note}",
    }
    details = [{"num": k, "name": STAR_LABELS[k], "hit": hits[k], "note": notes[k]} for k in range(1, 10)]

    return {
        "hits": hits,
        "details": details,
        "star_count": star_count,
        "max_stars": max_stars,
        "grade": grade,
        "action": action,
        "window_days": w,
        "context": context,
    }


def evaluate_ticker_1y(item: dict, run_date_str: str, window: int = DEFAULT_WINDOW_DAYS) -> dict:
    raw_ticker = item["ticker"]
    csv_name = item.get("name", "")
    market_hint = item.get("market", "")
    buy_price = item.get("buy_price")

    try:
        ticker, is_kr, df = _fetch_1y_dataframe(raw_ticker, market_hint=market_hint)
        if df.empty or ticker is None:
            return {
                "ticker": raw_ticker,
                "label": _format_display_label(raw_ticker, csv_name),
                "ok": False,
                "error": "데이터 부족/조회 실패",
            }

        resolved_name = _lookup_name(ticker, fallback_name=csv_name)
        label = _format_display_label(ticker, resolved_name)

        guard = compute_freshness_and_split_guard(df, run_date_str=run_date_str)
        try:
            market = analyze_market_tide(is_kr)
            tide = market.get("tide", "flood") if isinstance(market, dict) else "flood"
        except Exception:
            tide = "flood"

        star_res = compute_star_risk(df, tide=tide, window=window)
        last_close = float(df["Close"].iloc[-1])
        pnl_pct = (last_close - buy_price) / buy_price * 100.0 if (buy_price and buy_price > 0) else None

        return {
            "ticker": ticker,
            "name": resolved_name,
            "label": label,
            "ok": True,
            "close": last_close,
            "pnl_pct": pnl_pct,
            "tide": tide,
            "guard": guard,
            "hits": star_res["hits"],
            "details": star_res["details"],
            "star_count": star_res["star_count"],
            "max_stars": star_res["max_stars"],
            "grade": star_res["grade"],
            "action": star_res["action"],
            "context": star_res["context"],
        }
    except Exception as exc:
        return {
            "ticker": raw_ticker,
            "label": _format_display_label(raw_ticker, csv_name),
            "ok": False,
            "error": str(exc)[:120],
        }


def _format_detail_line(d: dict, hits: dict[int, bool]) -> str:
    num = d["num"]
    hit = bool(d["hit"])
    if num == 4 and hits.get(6):
        icon = "⬜"
    elif num == 5 and hits.get(9):
        icon = "⬜"
    else:
        icon = ("🟥" * STAR_WEIGHTS[num]) if hit else "🟩"
    note = f" ({d['note']})" if d.get("note") else ""
    return f"  {icon} {num}. {d['name']}{note}"


def build_alert_message(
    results: list[dict],
    run_date: str,
    window: int,
    include_all: bool = DEFAULT_INCLUDE_ALL,
) -> tuple[str, str]:
    ok_results = [r for r in results if r.get("ok")]
    errors = [r for r in results if not r.get("ok")]

    ok_sorted = sorted(
        ok_results,
        key=lambda r: (
            GRADE_ORDER.get(r.get("grade", "안전"), 9),
            -(r.get("star_count") or 0),
            r.get("label") or r["ticker"],
        ),
    )

    danger_labels = [r.get("label") or r["ticker"] for r in ok_sorted if r.get("grade") == "위험"]
    warn_labels = [r.get("label") or r["ticker"] for r in ok_sorted if r.get("grade") == "경고"]
    safe_labels = [r.get("label") or r["ticker"] for r in ok_sorted if r.get("grade") == "안전"]
    error_labels = [e.get("label") or e["ticker"] for e in errors]

    flagged = [r for r in ok_sorted if r.get("grade") in ALERT_GRADES]
    targets = ok_sorted if include_all else flagged

    subject = (
        f"[suik-pro-v3 최근 {window}거래일 리포트] {run_date} | "
        f"위험 {len(danger_labels)} · 경고 {len(warn_labels)} · 안전 {len(safe_labels)}"
        + (f" · 오류 {len(error_labels)}" if error_labels else "")
    )

    header_lines = [
        f"위험: {', '.join(danger_labels) if danger_labels else '없음'}",
        f"경고: {', '.join(warn_labels) if warn_labels else '없음'}",
        f"안전: {', '.join(safe_labels) if safe_labels else '없음'}",
    ]
    if error_labels:
        header_lines.append(f"오류: {', '.join(error_labels)}")

    lines = header_lines + [
        "",
        f"점검 기준: 최근 {window}거래일 / 0~2별 관찰, 3~5별 주의(비중·손절선 점검), 6별+ 실제 매도 검토",
        f"요약: 성공 {len(ok_results)} · 오류 {len(errors)} (위험 {len(danger_labels)}, 경고 {len(warn_labels)}, 안전 {len(safe_labels)})",
        "",
    ]

    for r in targets:
        label = r.get("label") or r["ticker"]
        pnl_str = f"{r['pnl_pct']:+.2f}%" if r.get("pnl_pct") is not None else "N/A"
        ctx = r.get("context") or {}
        guard = r.get("guard") or {}
        r1w = f"{ctx['ret_1w_pct']:+.1f}%" if ctx.get("ret_1w_pct") is not None else "N/A"
        r1m = f"{ctx['ret_1m_pct']:+.1f}%" if ctx.get("ret_1m_pct") is not None else "N/A"
        r3m = f"{ctx['ret_3m_pct']:+.1f}%" if ctx.get("ret_3m_pct") is not None else "N/A"
        dd3m = f"{ctx['dd_3m_pct']:+.1f}%" if ctx.get("dd_3m_pct") is not None else "N/A"
        guard_note = f" | 기준일={guard.get('as_of', 'N/A')}"
        if guard.get("anomaly"):
            guard_note += f" [가드: {guard['anomaly']}]"

        lines.append(
            f"[{label}] {r['grade']} ({r['star_count']}/{r['max_stars']}🟥) | "
            f"행동: {r['action']} | tide={r['tide']} | 종가={r['close']:.2f} | 손익={pnl_str}{guard_note}"
        )
        lines.append(f"  중기맥락: {ctx.get('trend_1_3m', 'N/A')} (1W {r1w}, 1M {r1m}, 3M {r3m}, 3M고점대비 {dd3m})")
        hits = r.get("hits") or {}
        for d in r.get("details") or []:
            lines.append(_format_detail_line(d, hits))
        lines.append("")

    if errors:
        lines.append(f"[조회 실패 {len(errors)}건 — 격리 보고]")
        for e in errors:
            label = e.get("label") or e["ticker"]
            lines.append(f"- {label}: {e.get('error', '오류')}")

    return subject, "\n".join(lines).strip()


def send_email(subject: str, body: str) -> None:
    smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com")
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    smtp_user = os.getenv("ALERT_FROM") or os.getenv("SMTP_USER") or ""
    smtp_pass = os.getenv("ALERT_PASS") or os.getenv("SMTP_PASS") or ""
    alert_to = os.getenv("ALERT_TO") or ""

    if not (smtp_user and smtp_pass and alert_to):
        print("[SKIP_MAIL] SMTP/ALERT_TO 환경변수가 없어 메일 발송을 건너뜁니다.")
        return

    recipients = [addr.strip() for addr in alert_to.split(",") if addr.strip()]
    msg = MIMEMultipart()
    msg["From"] = smtp_user
    msg["To"] = ", ".join(recipients)
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain", "utf-8"))

    with smtplib.SMTP(smtp_host, smtp_port, timeout=30) as server:
        server.starttls()
        server.login(smtp_user, smtp_pass)
        server.sendmail(smtp_user, recipients, msg.as_string())
    print(f"[MAIL_SENT] 수신자수={len(recipients)} | 제목={subject}")


def main() -> None:
    window = max(3, min(7, int(os.getenv("RISK_WINDOW_DAYS", str(DEFAULT_WINDOW_DAYS)))))
    dry_run = os.getenv("DRY_RUN", "0").strip() in {"1", "true", "TRUE", "yes"}
    include_all_raw = os.getenv("ALERT_INCLUDE_ALL")
    if include_all_raw is None or not include_all_raw.strip():
        include_all = DEFAULT_INCLUDE_ALL
    else:
        include_all = include_all_raw.strip() in {"1", "true", "TRUE", "yes"}

    run_date = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d")
    portfolio = load_portfolio(PORTFOLIO_PATH)
    results = []

    for item in portfolio:
        res = evaluate_ticker_1y(item, run_date_str=run_date, window=window)
        results.append(res)
        if res.get("ok"):
            active_nums = [str(k) for k, v in (res.get("hits") or {}).items() if v]
            hits_str = ",".join(active_nums) if active_nums else "-"
            guard = res.get("guard") or {}
            print(
                f"[CHECK] {res.get('label') or res['ticker']} | as_of={guard.get('as_of')} | tide={res['tide']} | "
                f"{res['grade']}({res['star_count']}/{res['max_stars']}) | "
                f"action={res['action']} | hits={hits_str}"
                + (f" | guard={guard['anomaly']}" if guard.get("anomaly") else "")
            )
        else:
            print(f"[CHECK] {res.get('label') or res['ticker']} | ERROR={res.get('error')}")

    ok_results = [r for r in results if r.get("ok")]
    flagged = [r for r in ok_results if r.get("grade") in ALERT_GRADES]
    subject, body = build_alert_message(results, run_date=run_date, window=window, include_all=include_all)

    if not ok_results and not flagged and not include_all:
        print("[NO_ALERT] 발송 대상 종목이 없어 메일을 발송하지 않습니다.")
        return

    print("\n--- ALERT SUMMARY ---\n" + body)
    if dry_run:
        print("[DRY_RUN] 메일 발송을 생략했습니다.")
        return

    send_email(subject, body)


if __name__ == "__main__":
    main()
