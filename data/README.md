# Data

`fred_raw.csv`: raw monthly series from FRED, downloaded 2026-11-25, sample 2001-01 to 2026-10. No transformations, no filling: blanks are missing in the source.

| Column | FRED ID | Description |
|---|---|---|
| gr10y_yield_pct | IRLTLT01GRM156N | Greece 10Y government bond yield, % (target) |
| de10y_yield_pct | IRLTLT01DEM156N | Germany 10Y government bond yield, % |
| gr3m_interbank_pct | IR3TIB01GRM156N | Greece 3-month interbank rate, % |
| gr_hicp_index | CP0000GRM086NEST | Greece HICP all-items index, not seasonally adjusted |
| gr_hicp_annual_rate_pct | Eurostat prc_hicp_minr (geo=EL, coicop18=TOTAL, unit=RCH_A) | Greece HICP annual rate of change, %, as published by Eurostat (source: Eurostat API, not FRED; dataset updated 2026-11-18) |
| gr_unemployment_pct | LRHUTTTTGRM156S | Greece unemployment rate, %, seasonally adjusted |

Known gaps:  `gr10y_yield_pct` 2015-07 missing; `gr_unemployment_pct` 2026-10 not yet published.

`ols_candidates.csv`: extra OLS candidate regressors, downloaded from FRED on 2026-12-01 by `analysis/ols_selection.py` (it re-downloads only if the file is missing). Daily series averaged to monthly.

| Column | FRED ID | Description |
|---|---|---|
| it10y_yield_pct | IRLTLT01ITM156N | Italy 10Y government bond yield, % |
| baa_spread_pct | BAA10YM | Moody's Baa corporate yield minus US 10Y Treasury, % |
| vix | VIXCLS | CBOE VIX, monthly average of daily closes |
| ecb_dfr_pct | ECBDFR | ECB deposit facility rate, %, monthly average |
