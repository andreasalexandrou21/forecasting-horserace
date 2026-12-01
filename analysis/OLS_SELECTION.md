# OLS regressor selection

Run: `python analysis/ols_selection.py` (outputs in `analysis/output/`).

## Recommended specification

Forecast the monthly **change** in the Greek 10Y yield, then add it to the current level:

Δy(t+1) = β0 + β1 Δy(t) + β2 Δy(t−1) + β3 ΔBund(t) + β4 ΔECB(t) + ε(t+1)

ŷ(t+1) = y(t) + Δŷ(t+1)

| Regressor | Economic rationale |
|---|---|
| Δy(t), Δy(t−1) | Short-run dynamics; remove the residual autocorrelation |
| Δ Bund 10Y (t) | Risk-free euro anchor: Greek yield = Bund + spread |
| Δ ECB deposit rate (t) | Euro policy stance, which moves the whole euro curve |

All four are known at the end of month t, so these are genuine forecasts.

## How it was chosen (estimation window only)

- **Sample:** 2001-01 to 2020-04, i.e. everything before main's default 78-month evaluation window. An assert in the script checks that no later month is used.
- **Candidates (pre-specified, publication lags respected):**
  - Δ Bund, Δ Italy 10Y, Δ Baa spread, Δ VIX and Δ ECB rate, all at month t
  - Δ HICP inflation at t−1
  - Δ unemployment at t−2
  - Greece–Bund spread (level)
  - Δy lags
- **Search:** every set of 2–4 economic regressors, alone or with one or two Δy lags. 462 sets in total, all reported in `output/all_candidate_sets.csv`.
- **Hard filters:**
  - Breusch-Godfrey(4) p > 0.05 (4 lags, as in L6 and TA 3)
  - max VIF < 5 (L4)
  - every regressor stationary, ADF p < 0.05 (L10)
- **Ranking:** RMSE of expanding-window one-step forecasts over the validation slice 2015-01 to 2020-04, as a ratio to naive (no change). Ties are broken by BIC.

## Results

| | Value |
|---|---|
| N | 229 |
| R² / adj R² | 0.060 / 0.043 |
| BIC | 723.6 |
| Durbin-Watson | 1.96 |
| BG(4) p / BG(12) p | 0.077 / 0.154 (no serial correlation) |
| max VIF | 1.02 (no multicollinearity) |
| White p | 0.000 (heteroskedastic, so use HAC SEs) |
| Jarque-Bera p | 0.000 (fat tails: 2010-12 crisis) |
| RESET p | 0.000 |
| Validation RMSE / naive | 1.086 |
| Diebold-Mariano vs naive (validation) | t = 2.02, p = 0.043 |

**Robustness** (RMSE ratio vs naive):

| Check | Ratio |
|---|---|
| Validation from 2013-01 | 1.071 |
| Rolling 120-month window | 1.111 |
| With 2012 PSI dummies | 1.115 |
| h = 3, direct | 1.024 |

## What this means (say it plainly in the report)

- **Multicollinearity is not an issue once everything is in changes.** The highest VIF across all 462 sets is 2.0.
- **Serial correlation is removed only by including both Δy lags.** No set without them passes BG(4).
- **No OLS set that passes the diagnostics beats the naive forecast in validation.** The best one loses by 8.6%, and the Diebold-Mariano test (p = 0.043) says the loss is significant. This is the expected result for monthly yield changes: the random walk is hard to beat (Duffee 2013). The brief's FAQ says this is "a result".
- **Why a "winning" set wasn't picked:** the best raw forecaster (Δy(t) + ΔECB + Δunemp + spread) is 3.3% better than naive. But it fails BG(4) (p = 0.002), uses two non-stationary regressors, and its gain is not significant (DM p = 0.40).
- **R² cannot be high here without cheating.** Yield levels give R² ≈ 0.95, but that is a spurious regression: BG fails and the forecasts are about 10 times worse than naive out of sample (see `origin/ols`). The lecturer's L10 R² handout makes the same point.
- **The h = 3 forecast is closest to naive** (1.024).

## Issues found in the existing OLS branches (for the group)

- **`origin/ols`:**
  - regresses the yield level on levels (spurious: DW 0.15)
  - RMSE 2.78 against 0.28 for naive
- **`origin/feature/ols-model`:**
  - no lagged Δy, so BG fails
  - unemployment at lag 1, but it is published about 2 months late (look-ahead)
  - `ols_main.py` adds the previous yield to a level forecast
  - its split and 2015-07 handling differ from main's
  - its crisis dummies (`ols_main.py`, off by default) are dated ex post
