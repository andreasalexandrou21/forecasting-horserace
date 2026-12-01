"""Download the extra series used by the research scripts (run once).

Run from the repo root: python analysis/research/get_data.py
Writes data/research_monthly.csv and data/research_daily.csv.
All sources are public and need no API key.
"""

from io import StringIO
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

# Step 1: monthly series from FRED (OECD long-term rates = monthly averages)
FRED_M = {
    "it10y": "IRLTLT01ITM156N",  # Italy 10Y
    "es10y": "IRLTLT01ESM156N",  # Spain 10Y
    "pt10y": "IRLTLT01PTM156N",  # Portugal 10Y
    "ie10y": "IRLTLT01IEM156N",  # Ireland 10Y
}


def fred(sid):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
    s = pd.read_csv(url, parse_dates=["observation_date"], index_col="observation_date",
                    na_values=".")[sid]
    return s


def ecb(key, start="2000-01-01"):
    flow, rest = key.split(".", 1)
    url = (f"https://data-api.ecb.europa.eu/service/data/{flow}/{rest}"
           f"?format=csvdata&startPeriod={start}")
    d = pd.read_csv(StringIO(requests.get(url, timeout=120).text))
    return pd.Series(d["OBS_VALUE"].values, index=pd.to_datetime(d["TIME_PERIOD"]))


def bundesbank(key):
    url = f"https://api.statistiken.bundesbank.de/rest/data/BBSIS/{key}"
    r = requests.get(url, timeout=120,
                     headers={"Accept": "application/vnd.sdmx.data+csv;version=1.0.0"})
    d = pd.read_csv(StringIO(r.text), sep=";")
    s = pd.to_numeric(d["OBS_VALUE"], errors="coerce")
    return pd.Series(s.values, index=pd.to_datetime(d["TIME_PERIOD"])).dropna()


monthly = pd.DataFrame({k: fred(v) for k, v in FRED_M.items()})
# ECB convergence yield for Greece (same concept as the OECD series, a monthly average)
gr_irs = ecb("IRS.M.GR.L.L40.CI.0000.EUR.N.Z")
gr_irs.index = gr_irs.index.to_period("M").to_timestamp()
monthly["gr10y_ecb_irs"] = gr_irs
# Greek Economic Sentiment Indicator (Eurostat ei_bssi_m_r2, seasonally adjusted).
# Published at the end of the survey month; the research scripts lag it one month.
url = ("https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/ei_bssi_m_r2/"
       "M.BS-ESI-I.SA.EL?format=SDMX-CSV&startPeriod=2000-01")
esi = pd.read_csv(url)
monthly["gr_esi"] = pd.Series(esi["OBS_VALUE"].values,
                              index=pd.to_datetime(esi["TIME_PERIOD"]))
monthly = monthly.loc["2000-01-01":]
monthly.index.name = "date"
monthly.to_csv(DATA / "research_monthly.csv", float_format="%.4f")

# Step 2: daily series
daily = pd.DataFrame({
    # Bund 10Y zero yield (Svensson), Bundesbank, daily
    "bund10y_d": bundesbank("D.I.ZST.ZI.EUR.S1311.B.A604.R10XX.R.A.A._Z._Z.A"),
    # ECB sovereign CISS for Greece (stress index built from Greek bond market data), daily
    "gr_sovciss_d": ecb("CISS.D.GR.Z0Z.4F.EC.SOV_CIN.IDX"),
    # ECB composite CISS, euro area, daily
    "ea_ciss_d": ecb("CISS.D.U2.Z0Z.4F.EC.SS_CIN.IDX"),
    # ECB euro area 10Y spot rate, all central-government bonds and AAA only (from 2004-09)
    "ea_all10y_d": ecb("YC.B.U2.EUR.4F.G_N_C.SV_C_YM.SR_10Y"),
    "ea_aaa10y_d": ecb("YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y"),
})
daily = daily.loc["2000-01-01":]
daily.index.name = "date"
daily.to_csv(DATA / "research_daily.csv", float_format="%.5f")
print(monthly.describe().T, daily.describe().T, sep="\n")
print(daily.apply(lambda s: s.first_valid_index()))
