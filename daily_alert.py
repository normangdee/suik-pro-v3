import csv
import os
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

DEFAULT_WINDOW_DAYS = 4  # 3~5거래일 범위 내 테스트 기본값
ALERT_GRADES = {"경고", "위험"}

STAR_WEIGHTS = {
    1: 1,
    2: 1,
    3: 1,
    4: 1,
    5: 1,
    6: 3,  # 20일선 이탈 -> 다음날 반등 실패 + 거래량 증가 (강력 매도)
    7: 1,
    8: 1,
}

STAR_LABELS = {
    1: "주가 상승 중 MACD 하락",
    2: "20일선 이격도 과열",
    3: "시그마 과도 음수",
    4: "20일선 이탈 + 거래량 증가",
    5: "20일선 하락 전환",
    6: "20일선 이탈·반등실패·거래량 (강력 매도)",
    7: "폭발거래량·윗꼬리·약세·하락",
    8: "가격 상승 + 거래량 감소 + MACD 하락",
}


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
            market_hint = (row.get("market") or "").strip()
            buy_price_raw = (row.get("buy_price") or "").strip()
            buy_price = float(buy_price_raw) if buy_price_raw else None
            items.append(
                {
                    "ticker": ticker,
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


def _score_stars_and_grade(hits: dict[int, bool], tide: str = "flood") -> tuple[int, int, str]:
    star_count = sum(STAR_WEIGHTS[k] for k, active in hits.items() if active)
    max_stars = sum(STAR_WEIGHTS.values())  # 10

    shift = -1 if tide == "ebb_danger" else 0
    warn_min = max(1, 3 + shift)
    danger_min = max(2, 6 + shift)

    if star_count >= danger_min:
        grade = "위험"
    elif star_count >= warn_min:
        grade = "경고"
    else:
        grade = "안전"
    return star_count, max_stars, grade


def decide_action(star_count: int, grade: str, hits: dict[int, bool], tide: str = "flood") -> str:
    hit_6 = bool(hits.get(6))
    is_ebb_danger = tide == "ebb_danger"

    if grade == "위험" or (is_ebb_danger and star_count >= 5):
        return "전량 매도"
    if hit_6:
        return "30~50% 매도 (강력 축소)"
    if grade == "경고":
        return "20~30% 매도 (일부 축소)"
    return "보유"


def _format_dt(idx_val) -> str:
    return idx_val.strftime("%Y-%m-%d") if hasattr(idx_val, "strftime") else str(idx_val)


def compute_star_risk_8(
    df: pd.DataFrame,
    tide: str = "flood",
    window: int = DEFAULT_WINDOW_DAYS,
) -> dict:
    w = max(3, min(5, int(window)))
    empty_hits = {k: False for k in range(1, 9)}

    if df is None or df.empty or len(df) < 35:
        star_count, max_stars, grade = _score_stars_and_grade(empty_hits, tide=tide)
        details = [{"num": k, "name": STAR_LABELS[k], "hit": False, "note": ""} for k in range(1, 9)]
        return {
            "hits": empty_hits,
            "details": details,
            "star_count": star_count,
            "max_stars": max_stars,
            "star_icons": "🟩" * 8,
            "grade": grade,
            "action": decide_action(star_count, grade, empty_hits, tide=tide),
            "window_days": w,
        }

    d = df.sort_index().copy()
    close = d["Close"].astype(float)
    open_p = d["Open"].astype(float) if "Open" in d.columns else close
    high = d["High"].astype(float) if "High" in d.columns else close
    low = d["Low"].astype(float) if "Low" in d.columns else close
    vol = d["Volume"].astype(float) if "Volume" in d.columns else pd.Series(0.0, index=d.index)

    ma20 = close.rolling(20).mean()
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

    # 1. 주가 상승 중 MACD 하락 (최근 3거래일)
    s1 = bool(
        i >= 2
        and close.iloc[i] > close.iloc[i - 2]
        and pd.notna(macd.iloc[i])
        and pd.notna(macd.iloc[i - 2])
        and macd.iloc[i] < macd.iloc[i - 2]
    )

    # 2. 20일선 이격도 과열 (+15% 이상)
    disp_val = float(disp_20.iloc[i]) if pd.notna(disp_20.iloc[i]) else 0.0
    s2 = bool(pd.notna(disp_20.iloc[i]) and disp_val >= 15.0)

    # 3. 시그마 과도 음수 (확장창 내 Z-score <= -2.0)
    sig_win = sigma_20.iloc[start : i + 1].dropna()
    sig_min = float(sig_win.min()) if not sig_win.empty else 0.0
    s3 = bool(not sig_win.empty and sig_min <= -2.0)

    # 4. 20일선 이탈 + 거래량 증가 (확장창)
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

    # 5. 20일선 하락 전환 (3일 전 대비 OR 5일 기울기 + 5일 중 3일 이상 하회)
    ma20_down_3d = bool(
        i >= 3 and pd.notna(ma20.iloc[i]) and pd.notna(ma20.iloc[i - 3]) and ma20.iloc[i] < ma20.iloc[i - 3]
    )
    ma20_down_5d = bool(
        i >= 5 and pd.notna(ma20.iloc[i]) and pd.notna(ma20.iloc[i - 5]) and ma20.iloc[i] < ma20.iloc[i - 5]
    )
    below_ma20_days = int(
        (close.iloc[max(0, i - 4) : i + 1] < ma20.iloc[max(0, i - 4) : i + 1]).sum()
    )
    s5 = bool(ma20_down_3d or (ma20_down_5d and below_ma20_days >= 3))

    # 6. 20일선 이탈 -> 다음날 반등 실패 + 거래량 증가 (확장창, 별 3개 가중치)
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

    # 7. 폭발거래량·윗꼬리·약세·하락 (확장창)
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

    # 8. 가격 상승 + 거래량 감소 + MACD 하락
    vol_down_3d = bool(
        i >= 2 and pd.notna(vol.iloc[i]) and pd.notna(vol.iloc[i - 2]) and vol.iloc[i] < vol.iloc[i - 2]
    )
    vol_below_ma20 = bool(pd.notna(vol_ma20.iloc[i]) and vol.iloc[i] < vol_ma20.iloc[i])
    s8 = bool(s1 and (vol_down_3d or vol_below_ma20))

    hits = {1: s1, 2: s2, 3: s3, 4: s4, 5: s5, 6: s6, 7: s7, 8: s8}
    star_count, max_stars, grade = _score_stars_and_grade(hits, tide=tide)
    action = decide_action(star_count, grade, hits, tide=tide)

    notes = {
        1: "3일 상승+MACD↓" if s1 else "",
        2: f"{disp_val:+.1f}%" if pd.notna(disp_20.iloc[i]) else "",
        3: f"min {sig_min:.2f}σ" if not sig_win.empty else "",
        4: hit_4_note,
        5: f"{below_ma20_days}/5일 하회" if s5 else "",
        6: hit_6_note,
        7: hit_7_note,
        8: "거래량 둔화+MACD↓" if s8 else "",
    }
    details = [
        {"num": k, "name": STAR_LABELS[k], "hit": hits[k], "note": notes[k]}
        for k in range(1, 9)
    ]

    star_icons = "".join(("🟥" * STAR_WEIGHTS[k]) if hits[k] else "🟩" for k in range(1, 9))

    return {
        "hits": hits,
        "details": details,
        "star_count": star_count,
        "max_stars": max_stars,
        "star_icons": star_icons,
        "grade": grade,
        "action": action,
        "window_days": w,
    }


def evaluate_ticker_1y(item: dict, window: int = DEFAULT_WINDOW_DAYS) -> dict:
    raw_ticker = item["ticker"]
    market_hint = item.get("market", "")
    buy_price = item.get("buy_price")

    ticker, is_kr, df = _fetch_1y_dataframe(raw_ticker, market_hint=market_hint)
    if df.empty or ticker is None:
        return {"ticker": raw_ticker, "ok": False, "error": "데이터 부족/조회 실패"}

    market = analyze_market_tide(is_kr)
    tide = market.get("tide", "flood") if isinstance(market, dict) else "flood"
    star_res = compute_star_risk_8(df, tide=tide, window=window)

    last_close = float(df["Close"].iloc[-1])
    pnl_pct = (last_close - buy_price) / buy_price * 100.0 if (buy_price and buy_price > 0) else None

    return {
        "ticker": ticker,
        "ok": True,
        "close": last_close,
        "pnl_pct": pnl_pct,
        "tide": tide,
        "hits": star_res["hits"],
        "details": star_res["details"],
        "star_count": star_res["star_count"],
        "max_stars": star_res["max_stars"],
        "star_icons": star_res["star_icons"],
        "grade": star_res["grade"],
        "action": star_res["action"],
    }


def _format_detail_line(d: dict) -> str:
    num = d["num"]
    hit = bool(d["hit"])
    weight = STAR_WEIGHTS[num]
    icon = ("🟥" * weight) if hit else "🟩"
    note = f" ({d['note']})" if d.get("note") else ""
    tag = " [강력매도]" if (num == 6 and hit) else ""
    return f"  {icon} {num}. {d['name']}{tag}{note}"


def build_alert_message(
    results: list[dict],
    run_date: str,
    window: int,
    include_all: bool = False,
) -> tuple[str, str]:
    ok_results = [r for r in results if r.get("ok")]
    flagged = [r for r in ok_results if r.get("grade") in ALERT_GRADES]
    targets = ok_results if include_all else flagged

    subject = f"[suik-pro-v3 빨간별 알림] {run_date} | 경고·위험 {len(flagged)}종목 (1y / {window}일창)"
    lines = [
        f"점검 기준: 1y 조회 / 최근 {window}거래일 확장창 / 8항목(6번 🟥🟥🟥 가중, 총 10별)",
        f"알림 대상(경고·위험): {len(flagged)}개" + (" (전체 종목 포함)" if include_all else ""),
        "",
    ]

    for r in targets:
        pnl_str = f"{r['pnl_pct']:+.2f}%" if r.get("pnl_pct") is not None else "N/A"
        lines.append(
            f"[{r['ticker']}] {r['grade']} ({r['star_count']}/{r['max_stars']}별) | "
            f"최종 결론: {r['action']} | tide={r['tide']} | 종가={r['close']:.2f} | 손익={pnl_str}"
        )
        for d in r.get("details") or []:
            lines.append(_format_detail_line(d))
        lines.append("")

    errors = [r for r in results if not r.get("ok")]
    if errors:
        lines.append(f"[조회 실패 {len(errors)}건]")
        for e in errors:
            lines.append(f"- {e['ticker']}: {e.get('error', '오류')}")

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
    print(f"[MAIL_SENT] 수신자={recipients} | 제목={subject}")


def main() -> None:
    window = max(3, min(5, int(os.getenv("RISK_WINDOW_DAYS", str(DEFAULT_WINDOW_DAYS)))))
    dry_run = os.getenv("DRY_RUN", "0").strip() in {"1", "true", "TRUE", "yes"}
    include_all = os.getenv("ALERT_INCLUDE_ALL", "0").strip() in {"1", "true", "TRUE", "yes"}

    run_date = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d")
    portfolio = load_portfolio(PORTFOLIO_PATH)
    results = []

    for item in portfolio:
        res = evaluate_ticker_1y(item, window=window)
        results.append(res)
        if res.get("ok"):
            active_nums = [str(k) for k, v in (res.get("hits") or {}).items() if v]
            hits_str = ",".join(active_nums) if active_nums else "-"
            print(
                f"[CHECK] {res['ticker']} | tide={res['tide']} | "
                f"{res['grade']}({res['star_count']}/{res['max_stars']}) | "
                f"action={res['action']} | hits={hits_str}"
            )
        else:
            print(f"[CHECK] {res['ticker']} | ERROR={res.get('error')}")

    flagged = [r for r in results if r.get("ok") and r.get("grade") in ALERT_GRADES]
    subject, body = build_alert_message(results, run_date=run_date, window=window, include_all=include_all)

    if not flagged and not include_all:
        print("[NO_ALERT] 경고·위험 등급 종목이 없어 메일을 발송하지 않습니다.")
        return

    print("\n--- ALERT SUMMARY ---\n" + body)
    if dry_run:
        print("[DRY_RUN] 메일 발송을 생략했습니다.")
        return

    send_email(subject, body)


if __name__ == "__main__":
    main()
