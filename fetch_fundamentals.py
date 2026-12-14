import os
import pandas as pd

UNIVERSE_CSV = "data/ind_niftysmallcap250list.csv"
OUT_CSV = "data/fundamentals_pit.csv"


def main():
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

    # If a point-in-time file already exists, keep it intact so historical dates are not overwritten
    if os.path.exists(OUT_CSV):
        existing = pd.read_csv(OUT_CSV)
        print(f"Existing {OUT_CSV} found with {len(existing)} rows. Preserving point-in-time records.")
        return

    if not os.path.exists(UNIVERSE_CSV):
        print(f"Universe CSV {UNIVERSE_CSV} not found; skipping fundamentals bootstrap.")
        return

    udf = pd.read_csv(UNIVERSE_CSV)
    symbol_col = next((c for c in ["Symbol", "SYMBOL", "symbol"] if c in udf.columns), None)
    symbols = sorted(
        {str(s).strip().upper() for s in udf[symbol_col].dropna()}
        if symbol_col
        else set()
    )

    # Bootstrap a neutral baseline row per symbol dated 2023-09-29 (pre-Oct 2023 backtest start)
    # Replace or append real quarterly/annual point-in-time rows with exact AvailableDate values.
    rows = [
        {
            "Symbol": sym,
            "AvailableDate": "2023-09-29",
            "Roe": 0.15,
            "SalesGrowth": 0.12,
            "DebtToEquity": 0.50,
        }
        for sym in symbols
        if sym and sym != "NAN"
    ]
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"Created initial {OUT_CSV} with {len(rows)} baseline rows.")


if __name__ == "__main__":
    main()
