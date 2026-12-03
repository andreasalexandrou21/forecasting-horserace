# The Forecasting Horserace

FIN41660 Financial Econometrics group project (UCD Smurfit, 2026/27) by **The Trojan Horse Race**. OLS, ARIMA and GARCH
race to forecast the monthly Greek 10-year government bond yield, against a naive benchmark.

**Status:** data loading, interactive controls, the naive benchmark and a leakage-free
Box-Jenkins ARIMA race work. OLS and GARCH are not built yet.

## Run it

Python 3.11 or 3.12.

On Windows, after installing the requirements, double-click `start.bat` (or `launcher.pyw`): it opens the
dashboard as an app window with a loading screen, no console. Close the window to stop the app.

```
pip install -r requirements.txt
python app.py          # dashboard at http://127.0.0.1:8050
python reproduce.py    # prints the same numbers as the app
python horserace.py    # self-check of the shared module
python fetch_data.py   # re-download the data from FRED (optional, the CSV is committed)
```

### Mac and Linux

`start.bat` is Windows-only. In a terminal, from the repo folder:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 app.py
```

Then open http://127.0.0.1:8050 in a browser. Stop the server with Ctrl+C. Next time, only
`source .venv/bin/activate` and `python3 app.py` are needed. The other scripts above run the
same way with `python3`.

On a Mac you can instead double-click `start.command` (after the setup above). With Chrome or
Edge installed it opens the dashboard as an app window with a loading screen, the Terminal
window closes itself, and closing the app window stops everything (log in
`~/Library/Application Support/ForecastingHorserace`). Without Chrome or Edge it opens the
dashboard in your browser instead; close its Terminal window to stop it. If macOS blocks it the
first time, right-click it, choose Open, then confirm.

## Files

| File | What it does |
|---|---|
| `horserace.py` | Shared module: data loading, models, losses, scoreboard. The app and `reproduce.py` both import it, so their numbers match. |
| `app.py` | Dash dashboard. Controls: evaluation window length, horizon (h = 1 or 3). |
| `reproduce.py` | Standalone script that prints the scoreboard for the default settings. |
| `fetch_data.py` | Downloads the series from FRED (no API key) into `data/`. |
| `launcher.pyw`, `loading.html` | App launcher (Windows: Edge; Mac: Chrome or Edge): loading screen, then the dashboard; closing the window stops the server. Log in `%LOCALAPPDATA%\ForecastingHorserace`. |
| `start.bat` | Runs `launcher.pyw` without a console. |
| `start.command` | Mac launcher: runs `launcher.pyw` and closes its Terminal window (falls back to the browser without Chrome or Edge). |
| `assets/style.css` | Dashboard styling (Dash loads it automatically). |
| `assets/team-mark.png`, `team-lockup.png`, `favicon.ico` | The Trojan Horse Race logo: header mark, full logo with name, browser/taskbar icon. |

## Data

- **Series:** Long-Term Government Bond Yields: 10-Year: Main (Including Benchmark) for Greece,
  OECD via FRED, ID [`IRLTLT01GRM156N`](https://fred.stlouisfed.org/series/IRLTLT01GRM156N).
  Monthly, % p.a.
- **Sample:** January 2001 (Greece joins the euro) to October 2026, 310 months.
- **Download date:** see `data/DOWNLOADED.txt`.
- **Missing values:** July 2015 is missing in the source (Greek bank holiday and capital
  controls). Currently filled by linear interpolation; to be confirmed by the team.
- Monthly series, so no non-trading days to handle.

## Forecasting design (so far)

- The evaluation window is the last *n* months (default 78, about 25%; minimum 60 per the
  brief). The rest is the estimation window.
- **Naive benchmark:** random walk, the forecast of y(t+h) made at t is y(t).
- **ARIMA:** the Box-Jenkins workflow in `arima_identify.py` uses the initial estimation
  sample only. In levels, ARIMA(4,1,0) left fat-tailed residuals (kurtosis 34) and ARCH
  effects, so following the lecture remedies the model is fitted on 100 x log(yield) with
  a dummy for March 2020 (COVID). Re-identified on that series: ADF/KPSS give d = 1, and
  ARIMA(0,1,1) without drift has the lowest BIC with clean Ljung-Box residuals (kurtosis
  falls to 7.2). That specification is held fixed in the race, coefficients are
  re-estimated on an expanding window at every forecast origin, and the h-step forecast
  is converted back to % with exp.
- **Losses:** RMSE and MAE, plus each model's ratio to the naive loss (below 1 beats naive).

## Adding a model

Add a column to the forecast table in `run_mean_race` in `horserace.py` (same index as
`Actual`, each forecast using only data up to its origin). It appears in the app's chart and
scoreboard and in `reproduce.py` automatically. Give it a colour in `COLORS` in `app.py`.
