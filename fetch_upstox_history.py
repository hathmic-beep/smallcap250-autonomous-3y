import os
import time
import gzip
import json
import requests
import pandas as pd

UNIVERSE_CSV = "data/ind_niftysmallcap250list.csv"
OHLCV_DIR = "data/ohlcv"
INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
FROM_DATE = "2022-09-01"
TO_DATE = "2026-12-11"


def load_nse_instruments() -> pd.DataFrame:
    resp = requests.get(INSTRUMENTS_URL, timeout=60)
    resp.raise_for_status()
    raw = gzip.decompress(resp.content).decode("utf-8")
    data = json.loads(raw)
    df = pd.DataFrame(data)
    if df.empty:
        raise RuntimeError("Upstox NSE instrument list came back empty.")

    # Filter to NSE cash equities safely
    if "segment" in df.columns:
        df = df[df["segment"].astype(str).str.upper().isin(["NSE_EQ", "NSE_INDEX"])].copy()
    if "instrument_type" in df.columns:
        df = df[df["instrument_type"].astype(str).str.upper().isin(["EQ", "INDEX"])].copy()

    for col in ["tradingsymbol", "isin", "instrument_key"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].astype(str).str.strip()

    return df


def resolve_instrument_keys(universe_df: pd.DataFrame, inst_df: pd.DataFrame) -> list[tuple[str, str]]:
    symbol_col = next((c for c in ["Symbol", "SYMBOL", "symbol"] if c in universe_df.columns), None)
    isin_col = next((c for c in ["ISIN Code", "ISIN", "isin"] if c in universe_df.columns), None)
    if not symbol_col:
        raise RuntimeError("Could not find Symbol column in ind_niftysmallcap250list.csv")

    by_isin = {r["isin"].upper(): r["instrument_key"] for _, r in inst_df.iterrows() if r["isin"] and r["instrument_key"]}
    by_sym = {r["tradingsymbol"].upper(): r["instrument_key"] for _, r in inst_df.iterrows() if r["tradingsymbol"] and r["instrument_key"]}

    mapped = []
    missing = []
    for _, row in universe_df.iterrows():
        sym = str(row[symbol_col]).strip().upper()
        if not sym or sym == "NAN":
            continue
        isin = str(row[isin_col]).strip().upper() if isin_col and pd.notna(row[isin_col]) else ""
        key = by_isin.get(isin) or by_sym.get(sym)
        if key:
            mapped.append((sym, key))
        else:
            missing.append(sym)

    print(f"Mapped {len(mapped)} symbols to Upstox instrument keys; {len(missing)} missing.")
    if missing:
        print("Missing symbols:", ", ".join(missing[:20]))
    return mapped


def fetch_daily_candles(instrument_key: str, from_date: str, to_date: str, token: str) -> pd.DataFrame:
    encoded_key = requests.utils.quote(instrument_key, safe="")
    url = f"https://api.upstox.com/v2/historical-candle/{encoded_key}/day/{to_date}/{from_date}"
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    resp = requests.get(url, headers=headers, timeout=30)
    if resp.status_code != 200:
        return pd.DataFrame()

    payload = resp.json()
    candles = payload.get("data", {}).get("candles", [])
    if not candles:
        return pd.DataFrame()

    # Upstox candle format: [timestamp, open, high, low, close, volume, oi]
    rows = []
    for c in candles:
        if len(c) >= 6:
            rows.append({
                "Date": pd.to_datetime(c[0]).tz_localize(None).strftime("%Y-%m-%d"),
                "Open": float(c[1]),
                "High": float(c[2]),
                "Low": float(c[3]),
                "Close": float(c[4]),
                "Volume": int(float(c[5])),
            })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).drop_duplicates("Date").sort_values("Date").reset_index(drop=True)
    return df


def main():
    os.makedirs(OHLCV_DIR, exist_ok=True)
    token = os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()

    universe_df = pd.read_csv(UNIVERSE_CSV)
    inst_df = load_nse_instruments()
    targets = resolve_instrument_keys(universe_df, inst_df)

    saved = 0
    for idx, (sym, key) in enumerate(targets, start=1):
        out_path = os.path.join(OHLCV_DIR, f"{sym}.csv")
        try:
            df = fetch_daily_candles(key, FROM_DATE, TO_DATE, token)
            if not df.empty:
                df.to_csv(out_path, index=False)
                saved += 1
        except Exception as exc:
            print(f"[{idx}/{len(targets)}] {sym} error: {exc}")

        if idx % 25 == 0:
            print(f"Progress: {idx}/{len(targets)} processed ({saved} saved)")
        time.sleep(0.15)

    print(f"Done. Saved {saved} OHLCV CSVs in {OHLCV_DIR}.")
    if saved == 0:
        raise RuntimeError("No candle DataFrames returned from Upstox. Check UPSTOX_ACCESS_TOKEN and network access.")


if __name__ == "__main__":
    main()
