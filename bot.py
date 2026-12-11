"""
بوت توصيات يومي للأسهم الأمريكية من 1$ إلى 100$
التشغيل:  pip install yfinance pandas requests
          python daily_stock_bot.py
يُفضّل تشغيله مرة واحدة يوميًا بعد إغلاق السوق الأمريكي.
هذا أداة تحليل فني وليس نصيحة مالية ولا يضمن أرباحًا.
"""
import io, json, os, datetime as dt
import pandas as pd, requests, yfinance as yf

MIN_PRICE, MAX_PRICE = 1.0, 100.0
MIN_AVG_VOLUME = 500_000          # سيولة كافية
TOP_N = 15

def load_symbols():
    urls = ["https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt",
            "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"]
    syms = []
    for u in urls:
        df = pd.read_csv(io.StringIO(requests.get(u, timeout=30).text), sep="|")
        df = df[~df.iloc[:, 0].astype(str).str.startswith("File Creation")]
        if "ETF" in df.columns:
            df = df[df["ETF"] == "N"]
        if "Test Issue" in df.columns:
            df = df[df["Test Issue"] == "N"]
        col = "Symbol" if "Symbol" in df.columns else "ACT Symbol"
        syms += df[col].astype(str).tolist()
    return sorted({s for s in syms if s.isalpha() and len(s) <= 5})

def indicators(d):
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    d["sma20"], d["sma50"] = c.rolling(20).mean(), c.rolling(50).mean()
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1/14).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1/14).mean()
    d["rsi"] = 100 - 100 / (1 + up / dn)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1/14).mean()
    d["hh20"] = h.rolling(20).max().shift()
    d["volr"] = v / v.rolling(20).mean()
    return d

def evaluate(sym, d):
    d = d.dropna()
    if len(d) < 60: return None
    d = indicators(d.copy()).dropna()
    if d.empty: return None
    x, p = d.iloc[-1], d.iloc[-2]
    price = float(x.Close)
    if not (MIN_PRICE <= price <= MAX_PRICE): return None
    if d["Volume"].tail(20).mean() < MIN_AVG_VOLUME: return None

    score, why, action = 0, [], "HOLD"
    if x.Close > x.sma20 > x.sma50: score += 2; why.append("اتجاه صاعد")
    if x.Close > x.hh20 and x.volr > 1.5: score += 3; why.append("اختراق بحجم تداول عالي")
    if 50 <= x.rsi <= 70: score += 1; why.append("RSI قوي غير مبالغ")
    if p.rsi < 35 <= x.rsi: score += 2; why.append("ارتداد من تشبع بيعي")
    if x.rsi > 80: score -= 3; why.append("تشبع شرائي")
    if x.Close < x.sma20 < x.sma50: score -= 3; why.append("اتجاه هابط")

    if score >= 3: action = "BUY"
    elif score <= -3: action = "SELL/AVOID"
    atr = float(x.atr)
    return dict(symbol=sym, action=action, score=score, price=round(price, 2),
                buy_zone=f"{price - 0.3*atr:.2f}-{price:.2f}",
                stop_loss=round(price - 1.5*atr, 2),
                target=round(price + 3*atr, 2),
                rsi=round(float(x.rsi), 1), reasons=" + ".join(why))

def main():
    syms = load_symbols()
    print(f"symbols: {len(syms)}")
    rows = []
    for i in range(0, len(syms), 200):
        batch = syms[i:i+200]
        try:
            data = yf.download(batch, period="8mo", group_by="ticker",
                               threads=True, progress=False, auto_adjust=True)
        except Exception as e:
            print("batch error", i, e); continue
        for s in batch:
            try:
                r = evaluate(s, data[s])
                if r: rows.append(r)
            except Exception:
                pass
    df = pd.DataFrame(rows)
    if df.empty:
        print("no results; keeping previous data.json"); return
    buy = df[df.action == "BUY"].sort_values("score", ascending=False).head(TOP_N)
    sell = df[df.action == "SELL/AVOID"].sort_values("score").head(TOP_N)
    out = dict(updated=dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
               scanned=int(len(df)),
               buy=buy.to_dict("records"), sell=sell.to_dict("records"))
    os.makedirs("docs", exist_ok=True)
    with open("docs/data.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("saved docs/data.json", len(buy), len(sell))

if __name__ == "__main__":
    main()
