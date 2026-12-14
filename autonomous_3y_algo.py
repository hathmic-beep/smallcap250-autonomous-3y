import os
import glob
import json
import numpy as np
import pandas as pd

START_DATE = "2023-10-01"
END_DATE = "2026-12-11"
INITIAL_CAPITAL = 10_00_000.0
MAX_POSITIONS = 20
RANK_EXIT_BUFFER = 35
REBALANCE_FREQ = "ME"
TRAILING_STOP_PCT = 0.22
COST_PER_SIDE_BPS = 25.0
MIN_TURNOVER_20D = 2_00_00_000.0

OHLCV_DIR = "data/ohlcv"
FUNDAMENTALS_CSV = "data/fundamentals_pit.csv"
OUTPUT_DIR = "outputs"


def compute_rsi(series: pd.Series, period: int = 70) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def load_ohlcv_universe(folder: str) -> dict[str, pd.DataFrame]:
    universe: dict[str, pd.DataFrame] = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        sym = os.path.splitext(os.path.basename(path))[0].strip().upper()
        df = pd.read_csv(path)
        df.columns = [str(c).strip().title() for c in df.columns]
        if "Date" not in df.columns or "Close" not in df.columns:
            continue

        df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.tz_localize(None)
        df = df.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates("Date").set_index("Date")
        if len(df) < 260:
            continue

        if "Open" not in df.columns:
            df["Open"] = df["Close"]
        if "Volume" not in df.columns:
            df["Volume"] = 0.0

        close = df["Close"].astype(float)
        df["Open"] = df["Open"].astype(float)
        df["Volume"] = df["Volume"].astype(float)

        df["dma_50"] = close.rolling(50).mean()
        df["dma_200"] = close.rolling(200).mean()
        df["mom_6m"] = close.pct_change(126)
        df["mom_12m"] = close.pct_change(252)
        df["vol_60d"] = close.pct_change().rolling(60).std() * np.sqrt(252.0)
        df["turnover_20d"] = (close * df["Volume"]).rolling(20).mean()
        df["rsi_14w"] = compute_rsi(close, period=70)

        universe[sym] = df

    return universe


def load_fundamentals(path: str) -> pd.DataFrame | None:
    if not os.path.exists(path):
        return None
    fdf = pd.read_csv(path)
    required = {"Symbol", "AvailableDate"}
    if not required.issubset(set(fdf.columns)):
        return None
    fdf["Symbol"] = fdf["Symbol"].astype(str).str.strip().str.upper()
    fdf["AvailableDate"] = pd.to_datetime(fdf["AvailableDate"], errors="coerce").dt.tz_localize(None)
    fdf = fdf.dropna(subset=["Symbol", "AvailableDate"]).sort_values("AvailableDate")
    return fdf


def score_universe(
    universe: dict[str, pd.DataFrame],
    signal_date: pd.Timestamp,
    fund_df: pd.DataFrame | None,
) -> pd.DataFrame:
    candidates = []
    for sym, df in universe.items():
        if signal_date not in df.index:
            continue
        r = df.loc[signal_date]
        if pd.isna(r["dma_200"]) or pd.isna(r["mom_12m"]) or pd.isna(r["vol_60d"]) or pd.isna(r["rsi_14w"]):
            continue
        if r["Close"] <= r["dma_200"] or r["dma_50"] <= r["dma_200"]:
            continue
        if r["turnover_20d"] < MIN_TURNOVER_20D:
            continue
        if not (45.0 <= r["rsi_14w"] <= 82.0):
            continue

        adj_mom = (0.5 * float(r["mom_6m"]) + 0.5 * float(r["mom_12m"])) / max(float(r["vol_60d"]), 0.15)
        trend_dist = (float(r["Close"]) / float(r["dma_200"])) - 1.0

        f_score = 0.0
        if fund_df is not None:
            sub = fund_df[(fund_df["Symbol"] == sym) & (fund_df["AvailableDate"] <= signal_date)]
            if not sub.empty:
                latest = sub.iloc[-1]
                roe = float(latest.get("Roe", 0.0) or 0.0)
                sg = float(latest.get("SalesGrowth", 0.0) or 0.0)
                de = float(latest.get("DebtToEquity", 0.0) or 0.0)
                f_score = 0.4 * roe + 0.4 * sg - 0.2 * de

        candidates.append({
            "symbol": sym,
            "adj_mom": adj_mom,
            "trend_dist": trend_dist,
            "f_score": f_score,
            "rsi_14w": round(float(r["rsi_14w"]), 2),
        })

    if not candidates:
        return pd.DataFrame()

    cdf = pd.DataFrame(candidates)
    cdf["mom_pct"] = cdf["adj_mom"].rank(pct=True)
    cdf["trend_pct"] = cdf["trend_dist"].rank(pct=True)

    if fund_df is not None and cdf["f_score"].abs().sum() > 0:
        cdf["fund_pct"] = cdf["f_score"].rank(pct=True)
        cdf["score"] = 0.45 * cdf["fund_pct"] + 0.35 * cdf["mom_pct"] + 0.20 * cdf["trend_pct"]
    else:
        cdf["score"] = 0.65 * cdf["mom_pct"] + 0.35 * cdf["trend_pct"]

    return cdf.sort_values("score", ascending=False).reset_index(drop=True)


def run():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    universe = load_ohlcv_universe(OHLCV_DIR)
    if not universe:
        raise RuntimeError(f"No valid OHLCV CSVs found in {OHLCV_DIR}. Run fetch_upstox_history.py first.")

    fund_df = load_fundamentals(FUNDAMENTALS_CSV)
    all_dates = sorted(set().union(*(df.index for df in universe.values())))
    cal = pd.DatetimeIndex([d for d in all_dates if pd.Timestamp(START_DATE) <= d <= pd.Timestamp(END_DATE)])
    if len(cal) < 2:
        raise RuntimeError("Not enough trading dates in backtest window.")

    rebalance_days = set(pd.Series(cal, index=cal).resample(REBALANCE_FREQ).last().dropna().values)
    cost_rate = COST_PER_SIDE_BPS / 10_000.0

    cash = INITIAL_CAPITAL
    positions: dict[str, dict] = {}
    queued_sells: set[str] = set()
    queued_buys: list[str] = []
    nav_rows = []
    trades = []
    latest_ranked_df = pd.DataFrame()

    for i, dt in enumerate(cal):
        # 1. Execute queued sells & buys at today's Open
        for sym in list(queued_sells):
            if sym in positions and dt in universe[sym].index:
                px = float(universe[sym].loc[dt, "Open"])
                qty = positions[sym]["qty"]
                proceeds = qty * px * (1.0 - cost_rate)
                pnl_pct = ((px / positions[sym]["entry_price"]) - 1.0) * 100.0
                cash += proceeds
                trades.append({
                    "Date": dt.strftime("%Y-%m-%d"),
                    "Action": "SELL",
                    "Symbol": sym,
                    "Qty": qty,
                    "Price": round(px, 2),
                    "PnL_Pct": round(pnl_pct, 2),
                })
                del positions[sym]
                queued_sells.remove(sym)

        if queued_buys:
            open_slots = MAX_POSITIONS - len(positions)
            if open_slots > 0 and cash > 1000.0:
                alloc_per_pos = cash / open_slots
                for sym in queued_buys[:open_slots]:
                    if sym not in positions and dt in universe[sym].index:
                        px = float(universe[sym].loc[dt, "Open"])
                        qty = int(alloc_per_pos // (px * (1.0 + cost_rate)))
                        if qty > 0:
                            total_cost = qty * px * (1.0 + cost_rate)
                            cash -= total_cost
                            positions[sym] = {
                                "qty": qty,
                                "entry_price": px,
                                "peak_close": px,
                            }
                            trades.append({
                                "Date": dt.strftime("%Y-%m-%d"),
                                "Action": "BUY",
                                "Symbol": sym,
                                "Qty": qty,
                                "Price": round(px, 2),
                                "PnL_Pct": 0.0,
                            })
            queued_buys = []

        # 2. Mark-to-market at Close & evaluate autonomous stop / trend exits
        equity = cash
        for sym, pos in positions.items():
            df = universe[sym]
            if dt in df.index:
                close_px = float(df.loc[dt, "Close"])
                dma_200 = float(df.loc[dt, "dma_200"])
                pos["peak_close"] = max(pos["peak_close"], close_px)
                equity += pos["qty"] * close_px

                stop_hit = close_px < pos["peak_close"] * (1.0 - TRAILING_STOP_PCT)
                trend_broken = (not np.isnan(dma_200)) and (close_px < dma_200)
                if stop_hit or trend_broken:
                    queued_sells.add(sym)
            else:
                equity += pos["qty"] * pos["entry_price"]

        nav_rows.append({
            "Date": dt.strftime("%Y-%m-%d"),
            "NAV": round(equity, 2),
            "Cash": round(cash, 2),
            "Holdings": len(positions),
        })

        # 3. Periodic rebalance decision -> queue orders for next trading day's Open
        if dt in rebalance_days and i + 1 < len(cal):
            ranked = score_universe(universe, dt, fund_df)
            if not ranked.empty:
                latest_ranked_df = ranked
                keep_set = set(ranked.head(RANK_EXIT_BUFFER)["symbol"])
                for sym in list(positions.keys()):
                    if sym not in keep_set:
                        queued_sells.add(sym)

                remaining_after_sells = set(positions.keys()) - queued_sells
                needed = MAX_POSITIONS - len(remaining_after_sells)
                if needed > 0:
                    queued_buys = [
                        s for s in ranked["symbol"].tolist()
                        if s not in positions and s not in queued_sells
                    ][:needed]

    nav_df = pd.DataFrame(nav_rows)
    trades_df = pd.DataFrame(trades, columns=["Date", "Action", "Symbol", "Qty", "Price", "PnL_Pct"])

    final_nav = float(nav_df["NAV"].iloc[-1])
    total_return_pct = ((final_nav / INITIAL_CAPITAL) - 1.0) * 100.0
    start_dt = pd.to_datetime(nav_df["Date"].iloc[0])
    end_dt = pd.to_datetime(nav_df["Date"].iloc[-1])
    years = max((end_dt - start_dt).days / 365.25, 0.01)
    cagr_pct = (((final_nav / INITIAL_CAPITAL) ** (1.0 / years)) - 1.0) * 100.0

    nav_series = nav_df["NAV"].astype(float)
    drawdown_pct = ((nav_series / nav_series.cummax()) - 1.0) * 100.0
    max_dd_pct = float(drawdown_pct.min())

    active_holdings_summary = []
    for sym, pos in sorted(positions.items()):
        last_close = float(universe[sym]["Close"].iloc[-1])
        active_holdings_summary.append({
            "symbol": sym,
            "qty": pos["qty"],
            "entry_price": round(pos["entry_price"], 2),
            "last_close": round(last_close, 2),
            "unrealized_pct": round(((last_close / pos["entry_price"]) - 1.0) * 100.0, 2),
        })

    summary = {
        "window_start": nav_df["Date"].iloc[0],
        "window_end": nav_df["Date"].iloc[-1],
        "initial_capital": INITIAL_CAPITAL,
        "final_nav": round(final_nav, 2),
        "total_return_pct": round(total_return_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "total_trades": int(len(trades_df)),
        "open_positions_count": len(active_holdings_summary),
        "active_holdings": active_holdings_summary,
        "top_ranked": latest_ranked_df.head(15).to_dict(orient="records") if not latest_ranked_df.empty else [],
        "recent_trades": trades_df.tail(25).to_dict(orient="records") if not trades_df.empty else [],
    }

    nav_df.to_csv(os.path.join(OUTPUT_DIR, "nav_history.csv"), index=False)
    trades_df.to_csv(os.path.join(OUTPUT_DIR, "trades.csv"), index=False)
    with open(os.path.join(OUTPUT_DIR, "dashboard_data.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Window: {summary['window_start']} to {summary['window_end']}")
    print(f"Final NAV: Rs {final_nav:,.2f} | Return: {total_return_pct:.2f}% | CAGR: {cagr_pct:.2f}% | Max DD: {max_dd_pct:.2f}%")


if __name__ == "__main__":
    run()
