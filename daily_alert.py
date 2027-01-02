import csv
import os
import smtplib
from email.mime.text import MIMEText

from app import (
    analyze_market_tide,
    compute_risk_score_100,
    fetch_stock_data,
)

ALERT_GRADES = {"주의", "경고", "최고위험", "위험"}


def load_portfolio(path: str = "portfolio.csv"):
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ticker = (row.get("ticker") or "").strip().upper()
            if not ticker:
                continue
            rows.append(
                {
                    "ticker": ticker,
                    "buy_price": float(row.get("buy_price") or 0),
                    "buy_date": (row.get("buy_date") or "").strip(),
                    "market": (row.get("market") or "US").strip().upper(),
                }
            )
    return rows


def build_alert_message(portfolio):
    triggered = []
    for item in portfolio:
        raw_ticker = item["ticker"]
        market_code = item["market"]

        if market_code == "KQ" and not raw_ticker.endswith((".KS", ".KQ")):
            query_ticker = f"{raw_ticker}.KQ"
        elif market_code == "KR" and not raw_ticker.endswith((".KS", ".KQ")):
            query_ticker = f"{raw_ticker}.KS"
        else:
            query_ticker = raw_ticker

        ticker, is_kr, df = fetch_stock_data(query_ticker, period="1y")
        if df is None or df.empty:
            print(f"[SKIP] {raw_ticker} ({market_code}) -> 데이터 없음")
            continue

        market = analyze_market_tide(is_kr)
        risk = compute_risk_score_100(df, tide=market.get("tide", "flood"))
        grade = str(risk.get("grade", "안정")).strip()
        score = risk.get("score", 0)
        last_close = float(df["Close"].iloc[-1])

        print(f"[CHECK] {ticker} | 종가={last_close:,.2f} | 점수={score} | 등급={grade}")

        if grade in ALERT_GRADES:
            buy_price = item["buy_price"]
            pnl_pct = ((last_close - buy_price) / buy_price * 100) if buy_price > 0 else 0.0
            reasons = "\n    - ".join(risk.get("reasons", [])[:5]) or "세부 사유 없음"
            currency = "₩" if is_kr else "$"
            triggered.append(
                f"[{grade} | {score}/100] {ticker}\n"
                f"  현재가: {currency}{last_close:,.2f} (수익률 {pnl_pct:+.1f}%)\n"
                f"  조류: {market.get('msg', '')}\n"
                f"  사유:\n    - {reasons}"
            )

    if not triggered:
        return None

    return "오늘 주의 이상 등급이 뜬 보유 종목입니다.\n\n" + "\n\n".join(triggered)


def send_email(body: str):
    sender = os.environ["GMAIL_USER"]
    app_password = os.environ["GMAIL_APP_PASSWORD"]
    recipient = os.environ["ALERT_TO"]

    msg = MIMEText(body, _charset="utf-8")
    msg["Subject"] = "[수익지킴이 PRO] 보유 종목 위험도 알림"
    msg["From"] = sender
    msg["To"] = recipient

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender, app_password)
        server.send_message(msg)


def main():
    portfolio = load_portfolio("portfolio.csv")
    body = build_alert_message(portfolio)
    if not body:
        print("주의 이상 등급 종목 없음 — 메일 미발송")
        return
    send_email(body)
    print("알림 메일 발송 완료")


if __name__ == "__main__":
    main()
