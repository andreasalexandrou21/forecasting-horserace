# Research: can OLS explain the monthly Greek 10Y yield change better?

Branch `research/ols-optimal`, built on `feature/ols-regressor-selection`.
Same rules as `analysis/ols_selection.py`: only the estimation window is used (targets up to 2020-04, before main's 78-month evaluation window), every regressor is known at the end of month t, validation is an expanding-window one-step forecast over 2015-01 to 2020-03 origins (64 forecasts), naive = no change.

Reproduce from the repo root:

```bash
python analysis/research/get_data.py
```

```bash
python analysis/research/ols_research.py
```

```bash
python analysis/research/ecm_regime.py
```

Outputs are in `analysis/research/output/` (`run_log.txt` is the full printout).

## Verdict

**Yes, the explanatory power can be raised legitimately, from adj R² 0.043 to about 0.19 to 0.22, but the forecasts do not get better than naive.** The gain comes from one data decision, not from a new regressor: the March 2012 change in the series (-10.2 pp) is the PSI bond exchange (9 to 12 March 2012, old bonds swapped for new ones), so the March monthly average mixes two different bonds. That single month is 35% of the total variance of the target in the estimation window, and it hides the real dynamics of the rest of the sample. Treating it as a series break (setting the March 2012 change to missing) lifts the R² of every specification to about 0.20.

What the extra R² is: almost all of it is **momentum**, the yield's own lag Δy(t) (coefficient 0.39, HAC t = 5.7). Two things produce it: the monthly-average construction of the series (Working 1960: averaging a random walk alone gives a lag coefficient of about 0.25) and trending moves during the 2010 to 2012 crisis. The economic regressors add only about 0.005 to R² and are individually insignificant with HAC standard errors.

Out of sample nothing changes materially. The best models are 2.5% to 4% worse than naive in validation, which is no longer a significant loss (DM p 0.55 to 0.75, against p 0.03 for the current baseline), but not a gain either. The random walk is still the benchmark to beat for monthly yield changes.

**A much higher R² (0.3 to 0.4) is achievable only with daily Greek yields**, through the averaging effect, and no public source for them can be downloaded by script from here (details below). On the Bund, where daily data are public, the effect is large: the gap between the last daily yield of month t and the month-t average explains **39%** of next month's change in the monthly-average Bund yield, with a coefficient of 0.94 (theory: 1), and it beats naive in validation by 21% (DM p 0.045).

## Recommended specification (P2)

Δy(t+1) = β0 + β1 Δy(t) + β2 ΔECB(t) + β3 ΔPortugal10Y(t) + ε(t+1), with the March 2012 change treated as a series break.

| Regressor | Rationale |
|---|---|
| Δy(t) | Momentum: monthly-average construction plus persistent moves in stress |
| Δ ECB deposit rate (t) | Euro policy stance |
| Δ Portugal 10Y (t), monthly average | Periphery contagion: the closest peer in the 2010 to 2012 crisis |

| Statistic | P2 | Current baseline (A0) |
|---|---|---|
| N | 227 | 229 |
| R² / adj R² | 0.204 / 0.193 | 0.060 / 0.043 |
| BIC | 534.2 | 723.6 (not comparable: different sample) |
| Durbin-Watson | 2.01 | 1.96 |
| BG(4) p, statsmodels | 0.164 | 0.077 |
| BG(4) p, residual lags matched by calendar month, HC-robust | 0.059 | |
| BG(12) p | 0.001 (fails) | 0.154 |
| max VIF | 1.34 | 1.02 |
| ADF p of every regressor | 0.000 | 0.000 |
| Validation RMSE / naive | 1.031 | 1.086 |
| Diebold-Mariano p vs naive | 0.683 | 0.030 |
| h = 3 (direct) validation RMSE / naive | 1.081 | 1.024 |

HAC (12 lags) coefficients: const -0.012 (p 0.80), Δy(t) 0.385 (p 0.000), ΔECB -0.429 (p 0.26), ΔPortugal 0.172 (p 0.52). Jarque-Bera rejects normality (kurtosis 9.8), so use HAC standard errors.

Why P2 and not a higher-R² option: it is the only specification with R² near 0.2 that passes BG(4) both with the standard statsmodels test and with the stricter calendar-aligned version (needed because removing the break months leaves a gap in the sample). BG(12) fails for every PSI-cleaned model: the crisis dynamics are not constant over time (see sub-periods), so say this in the report.

The DM p of 0.030 for the baseline differs from the 0.043 in `OLS_SELECTION.md` because this script uses the plain (h = 1) Diebold-Mariano t-test without a HAC correction. The conclusion is the same.

**Coefficients are not stable.** P2 by sub-period (R², Δy coefficient): 2001 to 2009 0.225, 0.92; 2010 to 2012 0.363, 0.42; 2013 to 2020-03 0.068, 0.12. Most of the explanatory power is pre-2013.

**Higher-R² option (P7), with a caveat.** Add stress-dependent momentum, Δy(t) × (Greek SovCISS average of month t-1 minus 0.5): adj R² 0.222, BIC 530.3 (lowest), BG(4) p 0.084 (statsmodels) but 0.016 calendar-aligned, VIF 3.3, validation 1.038, DM p 0.55. The interaction is significant (HAC p 0.004): momentum is stronger when Greek sovereign stress is high. It fails the stricter BG(4), its h = 3 ratio is 1.101, and the SovCISS index is built with an empirical-CDF transform whose real-time vintage we cannot check, so it is a reference, not the recommendation.

## Everything tried, ranked by adj R²

"Passes" = BG(4) p > 0.05 (statsmodels), max VIF < 5, every regressor ADF p < 0.05. Prefix P = March 2012 break removed. Validation RMSE / naive below 1 beats naive; a low DM p with a ratio above 1 means significantly worse than naive.

| Model | N | R² | adj R² | BIC | BG(4) p | BG(12) p | max VIF | max ADF p | Val RMSE / naive | DM p | Passes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P7 P2 + stress-dependent momentum | 227 | 0.236 | 0.222 | 530.3 | 0.084 | 0.001 | 3.34 | 0.000 | 1.038 | 0.551 | yes (fails calendar BG) |
| P5 dy lags + Bund + Spain + Portugal | 226 | 0.216 | 0.198 | 540.3 | 0.560 | 0.000 | 1.91 | 0.000 | 1.025 | 0.754 | yes |
| P6 dy(t) + averaging gaps (Bund, SovCISS) | 227 | 0.208 | 0.197 | 533.1 | 0.008 | 0.001 | 1.07 | 0.000 | 1.057 | 0.470 | no |
| P1 dy(t) only (not allowed: no economic regressor) | 227 | 0.197 | 0.194 | 525.3 | 0.001 | 0.000 | 1.00 | 0.000 | 1.026 | 0.730 | no |
| **P2 dy(t) + ECB + Portugal (recommended)** | 227 | 0.204 | 0.193 | 534.2 | 0.164 | 0.001 | 1.34 | 0.000 | 1.031 | 0.683 | yes |
| P3 dy lags + ECB + Portugal | 226 | 0.206 | 0.191 | 537.8 | 0.132 | 0.000 | 1.63 | 0.000 | 1.027 | 0.722 | yes |
| P4 dy lags + Bund + Portugal | 226 | 0.202 | 0.188 | 538.8 | 0.354 | 0.000 | 1.75 | 0.000 | 1.042 | 0.600 | yes |
| P0 baseline regressors | 226 | 0.202 | 0.187 | 539.0 | 0.000 | 0.000 | 1.23 | 0.000 | 1.026 | 0.736 | no |
| B3 periphery: Bund + Italy + Portugal | 229 | 0.179 | 0.161 | 697.9 | 0.031 | 0.016 | 1.63 | 0.000 | 1.406 | 0.000 | no |
| B2 periphery: Italy + Portugal + Ireland | 229 | 0.156 | 0.137 | 704.4 | 0.803 | 0.447 | 1.82 | 0.000 | 1.345 | 0.001 | yes |
| B1 periphery: Bund + Portugal | 229 | 0.148 | 0.133 | 701.0 | 0.213 | 0.061 | 1.25 | 0.000 | 1.240 | 0.009 | yes |
| B4 baseline + Portugal | 229 | 0.149 | 0.131 | 706.0 | 0.235 | 0.069 | 1.25 | 0.000 | 1.237 | 0.009 | yes |
| D2 Bund + Portugal, post-2012 sample | 87 | 0.098 | 0.053 | 186.3 | 0.803 | 0.285 | 1.81 | 0.000 | 1.060 | 0.575 | yes |
| A2 averaging gaps + Δ Bund | 229 | 0.073 | 0.053 | 725.6 | 0.022 | 0.047 | 1.17 | 0.000 | 1.157 | 0.032 | no |
| A1 averaging gaps: Bund + Greek SovCISS | 229 | 0.068 | 0.052 | 721.5 | 0.049 | 0.086 | 1.05 | 0.000 | 1.101 | 0.122 | no |
| C1 baseline + GR-Bund spread level (ECM-type) | 229 | 0.071 | 0.050 | 726.2 | 0.050 | 0.136 | 1.03 | 0.226 | 1.081 | 0.054 | no |
| A3 averaging gap: euro area all-bond curve (from 2004-09) | 187 | 0.068 | 0.048 | 630.4 | 0.003 | 0.037 | 1.16 | 0.000 | 1.210 | 0.008 | no |
| C2 sentiment (ESI, t-1) + Δ SovCISS | 229 | 0.063 | 0.046 | 722.8 | 0.012 | 0.060 | 1.07 | 0.000 | 1.093 | 0.076 | no |
| **A0 current baseline** | 229 | 0.060 | 0.043 | 723.6 | 0.077 | 0.154 | 1.02 | 0.000 | 1.086 | 0.030 | yes |
| C3 baseline + sentiment | 229 | 0.063 | 0.042 | 728.3 | 0.082 | 0.183 | 1.05 | 0.000 | 1.113 | 0.064 | yes |
| D1 baseline, post-2012 sample (validation 2017-01 on) | 87 | 0.073 | 0.027 | 188.7 | 0.512 | 0.537 | 1.12 | 0.000 | 0.950 | 0.620 | yes |

From `ecm_regime.py` (all add one term to the baseline A0):

| Model | adj R² | BG(4) p | Val RMSE / naive | DM p | Why it fails |
|---|---|---|---|---|---|
| ECM, GR on Bund, long run re-estimated at each origin | 0.045 | 0.036 | 1.144 | 0.010 | No cointegration (Engle-Granger p 0.53) |
| ECM, GR on Italy, re-estimated | 0.053 | 0.031 | 1.112 | 0.068 | No cointegration (p 0.50) |
| ECM, GR on Bund + Italy, re-estimated | 0.052 | 0.001 | 1.323 | 0.001 | No cointegration (p 0.41) |
| WLS, weights 1/(12-month rolling sd)² | 0.028 weighted, -0.029 unweighted | 0.570 | 1.006 | 0.889 | Just shrinks the coefficients to zero |
| WLS, weights 1/EWMA(0.94)² | 0.026 weighted, -0.042 unweighted | 0.183 | 1.028 | 0.622 | Same |
| Ex-post crisis dummy 2010-05 to 2012-12 (reference only) | 0.042 | 0.083 | 1.078 | 0.060 | Dated after the fact, not allowed |

Other checks (in `run_log.txt` or the exploratory runs):
- **Rolling windows:** the baseline is worse than naive for every window length (24, 36, 60, 120 months: 1.08 to 1.13). B1 with a 24-month window gives 0.980, but every other window length is above 1.13, so this is noise from picking the window.
- **Stress interaction with other state variables:** GR-Bund spread level × Δy reaches adj R² 0.226 but fails BG(4) (p 0.007). Rolling volatility × Δy adds nothing. A high-stress dummy × Δy has VIF 27.
- **Not tested:** rating-change dummies (no public rating history that a script can download from FRED, ECB or Eurostat) and ECB programme dummies (SMP 2010, OMT 2012, PSPP 2015: Greek bonds were excluded from PSPP, and a step dummy starting in 2015 has almost no history inside the validation window).
- **Reproducibility:** a fresh clone with the research data deleted, re-downloaded by `get_data.py` and re-run, reproduces `run_log.txt` exactly.
- **The SovCISS gap transformed:** logit or a fitted quadratic map to the spread lifts the gap regressor to p 0.04 at best (R² +0.01).

## Dead ends and why

1. **Daily Greek yields (averaging effect).** This is the one angle that could give a large, legitimate rise in R², and it is blocked by data access, not econometrics. Sources checked:
   - Eurostat `irt_lt_mcby_d` (daily convergence yields) and `irt_lt_gby10_d` are discontinued: the API returns 404.
   - ECB Data Portal: `IRS` is monthly only. `FM` has no Greek, Italian, Spanish or Portuguese 10Y series. `YC` covers euro area curves only.
   - The Bank of Greece site (bankofgreece.gr) returns "Access Denied" (Akamai) to this server, even from a real browser. It may work from a home connection. If the Bank of Greece daily 10Y benchmark yields can be downloaded there, rerun `A1` with `gap_greece` = last daily yield of month t minus the month-t average; the Bund result suggests R² of 0.3 to 0.4 is possible. This is unconfirmed: I could not see what that page offers.
   - Proxies tried instead: the Greek SovCISS daily gap (A1), the Bund gap (A1, A2) and the euro area all-bond curve gap (A3). All three add about 0.01 to R², because the Greek yield's own intra-month movement is mostly idiosyncratic, and the SovCISS index is a bounded, rank-transformed stress measure that saturates near 1 exactly when Greek yields explode.
2. **Lagged periphery yields (B1 to B4).** In-sample adj R² 0.13 to 0.16 and B1, B2 pass BG(4), but validation is 24% to 41% worse than naive. Cook's distance shows why: the March 2012 PSI change alone has D = 3.7; dropping that one month cuts the Portugal coefficient from 1.05 to 0.40, dropping two months to zero. The "contagion" effect was the bond exchange.
3. **Error correction (ECM).** No cointegration of the Greek yield with the Bund or Italy in the estimation window (Engle-Granger p 0.41 to 0.53; GR-Bund spread ADF p 0.23), so the ECM term is non-stationary. Adj R² rises by at most 0.01 and forecasts get worse.
4. **WLS and volatility scaling.** Removes the autocorrelation and brings validation close to naive, but only by shrinking the coefficients; the unweighted R² is negative.
5. **Post-2012 subsample.** The only setup that beats naive (D1, 0.950), but the R² falls (adj 0.027), and with 39 validation points the gain is not significant (DM p 0.62).
6. **Sentiment (ESI) and stress (SovCISS changes).** Add nothing (adj R² unchanged or lower).
7. **Contemporaneous regressors (reference only, not a forecast).** Δ Bund, Δ Italy and Δ Portugal in month t+1 itself explain only R² 0.142 of Δy(t+1). Even perfect knowledge of the peers' moves explains little, which puts a ceiling on what any peer-based forecasting model can reach.

## Look-ahead checks done

- An assert in each script checks that no target month after 2020-04 is used. Validation refits at every origin on rows whose target is known at t.
- **Dating of the monthly yields:** the ECB `IRS` convergence yield for Greece equals the FRED/OECD series (max difference 0.01 pp) and is a monthly average of daily yields (ECB attribute COLLECTION = A). FRED Italy, Portugal and Ireland equal the ECB `IRS` series for the same month (max difference 0.006 pp), and the lead and lag correlations of their changes are symmetric (about 0.2 both ways), so there is no shifted dating.
- **Daily gaps** use only trading days inside month t (last value and average of month t).
- **Publication lags:** ESI enters at t-1. The SovCISS level in P7 enters at t-1 because its release timing for past days is undocumented; with the month-t value adj R² is 0.239 and validation 1.050, so the result does not depend on it. Caveat: the SovCISS transform may use information from later observations (an empirical CDF); we cannot check vintages, which is one more reason P7 is not the recommendation.
- **The PSI break** is a data decision based on the bond history, not a residual-based outlier removal, but in fairness it was found through the Cook's distance check. Removing the rows is numerically identical to adding impulse dummies for them, so it changes the other coefficients exactly as dummies would. It touches only 2012 rows in the training data; the evaluation window (2020-05 on) is unaffected. The original robustness check with PSI dummies (ratio 1.115) dummied the March target only and left the -10.2 pp value inside the lag regressors of the next two months; here all three affected rows go.
- **R² comparability:** R² values for P models are on a sample without the break month, so they are not directly comparable with A to D models, which carry the 35% of target variance that one month represents. This is the honest way to put the gain: most of the "rise" is no longer being swamped by one non-market observation.

## Data sources (all public, no API key; downloaded by `get_data.py`)

| Column | Source and exact ID | Frequency |
|---|---|---|
| it10y, es10y, pt10y, ie10y | FRED `IRLTLT01ITM156N`, `IRLTLT01ESM156N`, `IRLTLT01PTM156N`, `IRLTLT01IEM156N` | monthly average |
| gr10y_ecb_irs (check only) | ECB `IRS.M.GR.L.L40.CI.0000.EUR.N.Z` | monthly average |
| gr_esi | Eurostat `ei_bssi_m_r2`, key `M.BS-ESI-I.SA.EL` | monthly |
| bund10y_d | Bundesbank `BBSIS/D.I.ZST.ZI.EUR.S1311.B.A604.R10XX.R.A.A._Z._Z.A` (10Y Svensson zero yield) | daily |
| gr_sovciss_d | ECB `CISS.D.GR.Z0Z.4F.EC.SOV_CIN.IDX` (Greek sovereign CISS) | daily |
| ea_ciss_d | ECB `CISS.D.U2.Z0Z.4F.EC.SS_CIN.IDX` | daily |
| ea_all10y_d, ea_aaa10y_d | ECB `YC.B.U2.EUR.4F.G_N_C.SV_C_YM.SR_10Y`, `YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y` | daily, from 2004-09 |

Also used, unchanged from the earlier work: `data/fred_raw.csv` (target and Bund, see `data/README.md`) and `data/ols_candidates.csv` (ECB deposit rate). All downloads were made on 2026-12-01.

## What to put in the group report

- Use P2 if the group wants a higher explanatory power: R² 0.20 instead of 0.06, with the PSI break stated as a data decision, and say plainly that the gain is momentum and that the out-of-sample accuracy is equal to naive (DM p 0.68), not better.
- Keep the message of `OLS_SELECTION.md`: high R² is not forecasting ability. The periphery models (B) are the textbook example: R² 0.15 in-sample, 24% worse than naive out of sample, and driven by one month.
- If someone can get daily Greek yields from the Bank of Greece at home, the averaging effect is the single most promising route to a genuinely better OLS forecast.
