# The Forecasting Horserace

FIN41660 Financial Econometrics group project (UCD Smurfit, 2026/27) by **The Trojan Horse Race**. OLS, ARIMA and GARCH
race to forecast the monthly Greek 10-year government bond yield, against a naive benchmark.

- **Mean race:** ARIMA, OLS and OLS-GARCH forecast the yield against a naive random walk, with
  Diebold-Mariano and Clark-West tests.
- **Volatility race:** ARIMA-GARCH(1,1)-t forecasts the variance against a rolling 60-month
  variance, with Diebold-Mariano tests.
- **Diagnostics:** unit root tests, coefficients and residual tests for every model.
- **Beat the Model:** a game in which the player draws the next 12 months of the yield and is
  scored against the models. High scores show each player once, with the best score and the number
  of games.

`reproduce.py` prints the numbers shown in the app.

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

## Live demo

https://dashboard-production-c3cfca76.up.railway.app

Hosted on Railway from the `Dockerfile`. The image build pre-computes every race window and
the game paths into `.cache/`, so the live app never refits on a visit. Game high scores are
shared by all visitors in a SQLite file on a Railway volume (`LEADERBOARD_DB=/data/leaderboard.db`);
run locally, they go to `leaderboard.db` in the repo folder.

Deploys are manual, from a logged-in Railway CLI in the repo folder: `railway up`. To wipe the
high scores, set `LEADERBOARD_RESET=1`, deploy once, then delete the variable.

## Files

| File | What it does |
|---|---|
| `horserace.py` | Shared module: data loading, models, losses, scoreboard. The app and `reproduce.py` both import it, so their numbers match. |
| `app.py` | Dash dashboard. Controls: evaluation window length, horizon (h = 1 or 3). |
| `reproduce.py` | Standalone script that prints the descriptive statistics, the diagnostics, and the scoreboards and tests for the default settings, then the OLS diagnostics and OLS-GARCH results on their own window (Feb 2015 to Nov 2025, `src/ols/models_tests_garch.py`). |
| `garch_identify.py` | GARCH identification on the estimation window, in steps: stylised facts, ARCH-LM, ARCH/GARCH/t/GJR/EGARCH on AIC, diagnostics. Picks GARCH(1,1)-t. Figures in `docs/garch/`. |
| `data_figure.py` | Plots the yield and the regressors of the final OLS model (Figure 1 of the report). Figure in `docs/data/`. |
| `game.py` | Beat the Model engine: model paths at every playable cutoff, points, scoring. `python game.py` self-checks it. |
| `src/ols/` | OLS model selection, diagnostics and OLS-GARCH. `horserace.py` uses its selected model, M3. |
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
  controls). Filled by linear interpolation.
- Monthly series, so no non-trading days to handle.
- **OLS regressors:** inflation, the German 10Y (Bund) and the interbank rate come from
  `data/fred_raw.csv`. `src/ols` reads `data/fred_raw_v2.csv`, the same series plus the VIX
  and Greek manufacturing growth. M3 only uses these three columns, so `horserace.py` builds
  the frame itself from `fred_raw.csv`.

## Forecasting design

- The evaluation window is the last *n* months (default 78, about 25%; minimum 60).
  The rest is the estimation window. The maximum is also 78: the ARIMA and GARCH
  specifications were chosen on the data up to April 2020, so a longer window would evaluate
  on months that were used to choose the models.
- **Naive benchmark:** random walk, the forecast of y(t+h) made at t is y(t).
- **ARIMA:** the Box-Jenkins workflow in `arima_identify.py` uses the initial estimation
  sample only. In levels, ARIMA(4,1,0) left fat-tailed residuals (kurtosis 34) and ARCH
  effects, so the model is fitted on 100 x log(yield) with
  a dummy for March 2020 (COVID). Re-identified on that series: ADF/KPSS give d = 1, and
  ARIMA(0,1,1) without drift has the lowest BIC with clean Ljung-Box residuals (kurtosis
  falls to 7.2). That specification is held fixed in the race, coefficients are
  re-estimated on an expanding window at every forecast origin, and the h-step forecast
  is converted back to % with exp.
- **OLS:** `M3_Diff_NoUnemp` from `src/ols` with the expanding window: the change in
  the yield on lagged changes in inflation, the Bund yield and the interbank rate.
  `select_model` picks the lags by BIC on 2001-01..2015-01 (lag 1 for all three), held
  fixed like the ARIMA order; coefficients are re-estimated on an expanding window from
  2001-01 at every origin. For h > 1 the model is direct: y(t) - y(t-h) on the same
  regressors shifted by h-1, so only data known at the origin enters. At h = 1 this equals
  the `src/ols` `forecast_model` output month for month (asserted in `horserace.py`).
  At the default 78 months: h=1 RMSE ratio 1.083, MAE ratio 1.112; h=3 RMSE ratio 1.030,
  MAE ratio 1.090. It does not beat naive.
- **July 2015 in the OLS:** running `src/ols/ols_horserace.py` alone gives an RMSE ratio of
  1.077 at 78 months, not 1.083, because it leaves July 2015 missing (dropping 2 training rows) while the dashboard uses
  the interpolated value so Actual and Naive match ARIMA.
- **OLS-GARCH:** the M3 regression estimated jointly with a GARCH(1,1) with Student-t errors
  (`arch_model` from the `arch` package), re-estimated at every origin. At h=1 it matches
  `src/ols/models_tests_garch.py` (checked in `horserace.py`). At h=3 the three-month changes
  overlap, so only its yield forecast is used, not its variance. At the default 78 months:
  h=1 RMSE ratio 0.978, h=3 RMSE ratio 1.012; neither differs significantly from naive.
- **Forecast tests (mean race):** Diebold-Mariano on squared and absolute errors (Newey-West
  variance with max(h-1, 1) lags, HLN correction, t(n-1), two-sided). The random walk is a
  special case of every model here, and DM has poor size for nested models (Clark and
  West, 2007), so Clark-West on squared errors (one-sided) is shown beside it. At 78 months, h=1:
  ARIMA vs naive DM p 0.098, Clark-West p 0.009; ARIMA vs OLS DM p 0.034. At h=3 nothing is
  significant.
- **GARCH (volatility race):** GARCH forecasts the variance, not the yield, so it races
  separately. Two steps, because `arch` cannot fit an MA term: at every origin
  the ARIMA(0,1,1) above is refitted on the log yield, then a zero-mean GARCH(1,1) with
  Student-t errors (picked by `garch_identify.py`) is fitted to its residuals. Units:
  (% monthly change in the yield)². At h=3 every forecast is the cumulative variance of
  the next three months. **Proxy:** the squared one-step ARIMA forecast errors, summed
  over the horizon, each from a fit at its own origin. **Benchmark:** mean of the last 60
  squared residuals (times h). **Losses:** QLIKE and RMSE on the variance, as ratios to the
  benchmark, and Diebold-Mariano p-values (Newey-West variance with max(h-1, 1) lags, HLN
  correction, t(n-1)). At the default 78 months: h=1 QLIKE ratio 0.760 (DM p < 0.001),
  RMSE ratio 0.906 (p 0.044); h=3 QLIKE ratio 0.594 (p 0.006), RMSE ratio 0.952 (p 0.023).
  GARCH wins.
- **Game points:** beating a model pays 100 / (its mean 12-month path MAE / naive's),
  rounded to 5, over every playable cutoff, so Naive pays 100 and a harder model pays more.
  Currently Naive 100, ARIMA 100, OLS 95.
- **High scores:** every game is saved; the table groups them by name, ignoring capitals, accents
  and extra spaces. Names are not protected, and all games without a name share "Anonymous".
- **Diagnostics:** `diagnostics` and `unit_root_tests` in `horserace.py` check each model on the
  data it was chosen on: ARIMA and its GARCH up to April 2020, OLS and OLS-GARCH on August 2001 to
  January 2015. ADF and KPSS, Ljung-Box (Breusch-Godfrey for the OLS), Ljung-Box on the squared
  residuals, ARCH-LM and Jarque-Bera. The ARIMA residuals have no autocorrelation but keep ARCH
  effects, which the GARCH removes. The OLS standard errors are Newey-West with 4 lags.
- **Losses:** RMSE and MAE, plus each model's ratio to the naive loss (below 1 beats naive).
- **R² vs naive (mean race):** 1 - MSE model / MSE naive, above 0 beats naive. The usual R² compares
  with the sample mean and is high for any slow-moving series. At 78 months, h=1: ARIMA 0.120,
  OLS-GARCH 0.043, OLS -0.173; h=3: 0.009, -0.024, -0.060.

## Adding a model

Add a column to the forecast table in `run_mean_race` in `horserace.py` (same index as
`Actual`, each forecast using only data up to its origin). It appears in the app's chart and
scoreboard and in `reproduce.py` automatically. Add its tests to `mean_race_tests` and give it a
colour in `COLORS` in `app.py`.
