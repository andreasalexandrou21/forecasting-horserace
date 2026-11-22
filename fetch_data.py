"""Download the Greek 10-year government bond yield (OECD, via FRED) into data/.

Run: python fetch_data.py
No API key needed: FRED serves any series as CSV at fredgraph.csv?id=<series>.
"""

from datetime import date
from pathlib import Path

import pandas as pd

SERIES = "IRLTLT01GRM156N"  # Long-Term Government Bond Yields: 10-Year: Main (Incl. Benchmark) for Greece
URL = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={SERIES}"
START = "2001-01-01"  # Greece joins the euro
OUT = Path(__file__).parent / "data" / "greece_10y_monthly.csv"


def main():
    df = pd.read_csv(URL, parse_dates=["observation_date"])
    df.columns = ["date", "greece_10y_yield_pct"]
    df = df[df["date"] >= START]
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False, date_format="%Y-%m-%d", float_format="%.2f")
    (OUT.parent / "DOWNLOADED.txt").write_text(f"{URL}\ndownloaded {date.today()}\n")
    print(
        f"{len(df)} rows, {df['date'].min():%Y-%m} to {df['date'].max():%Y-%m}, "
        f"{df['greece_10y_yield_pct'].isna().sum()} missing -> {OUT}"
    )


if __name__ == "__main__":
    main()
