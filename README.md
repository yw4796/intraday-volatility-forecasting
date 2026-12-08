# Reproducibility Guide: Forecasting Intraday Volatility from Trade and Quote Activity

**IEOR 4525 Final Project | Super ML**
Aoyu Huang, Yaqi Wang, Jason Yu, Yue Zhan, Erica Wang

This guide explains how to reproduce the data cleaning, model training, evaluation and outputs behind the report `Intraday_Volatility_Report.pdf`. The project uses one-minute trade, bid and ask bars for 17 US stocks from January to July 2021 to forecast the log realised volatility of the next 5, 15 and 30 minutes, and to estimate the probability that volatility will exceed a stock-specific high threshold. All analysis code is in one notebook, `Intraday_Volatility_Forecasting.ipynb`. It is saved with its outputs, so it can be read without running a cell.

## 1. Setup and Environment

1. **Python and packages.** The project was run with Python 3.12. From the project folder, create a fresh environment and install the pinned packages listed in `requirements.txt`:

   ```bash
   python3.12 --version
   python3.12 -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   python -m pip install -r requirements.txt
   ```

   `requirements.txt` pins numpy 1.26.4, pandas 2.2.3, scipy 1.15.3, scikit-learn 1.6.1, xgboost 2.1.4, matplotlib 3.10.1, contourpy 1.3.2, exchange-calendars 4.13.4, threadpoolctl 3.8.0 and ipykernel 7.4.0. On a Mac, if XGBoost reports that `libomp.dylib` is missing, install the OpenMP runtime with `brew install libomp` and restart the kernel.

2. **Project layout.** Keep the notebook, `intraday/` and `results/` side by side. All paths in the notebook are relative to the folder that contains it.

   | File or folder | Contents | Included in |
   | --- | --- | --- |
   | `Intraday_Volatility_Report.pdf` | The 19-page report | Both |
   | `Intraday_Volatility_Forecasting.ipynb` | The analysis notebook, saved with outputs | Both |
   | `requirements.txt` | Pinned package versions | Both |
   | `intraday/` | The 17 raw stock CSVs (see Section 2) | Course submission only |
   | `results/tables/` | 17 numbered result tables (CSV) | Both |
   | `results/figures/` | 8 figures written by the notebook (PNG) | Both |
   | `results/predictions/` | 15 per-minute prediction files, one per evaluation month and horizon | Both |
   | `previous_versions/` | The notebook before the final revision, for reference | GitHub only |
   | `intraday_project.pdf`, `Intraday_Volatility_Project_Brief.pdf` | The course assignment and the English edition of the brief | Course submission only |

3. **Fixed run settings.** The random seed is `SEED = 4500` and XGBoost uses `THREADS = 4`. Keep both unchanged to reproduce the saved results exactly; a different thread count can change XGBoost results in the last digits.

## 2. Data Preparation, Splits and Targets

- **Input data.** The 17 one-minute files provided with the course: ABR, AMZN, ASML, BA, COIN, GS, NET, NFLX, NIO, NKE, NVDA, TGP, TSLA, UAL, UBS, USX and ZNGA. Each CSV holds three side-by-side blocks (Trade, Bid, Ask) with their own timestamps. The raw data are part of the course submission but are not redistributed in the GitHub repository. To rerun from GitHub, place the files in `intraday/` with their original names (for example `intraday/TSLA.csv`).

- **Cleaning.** The notebook parses each block on its own, accepts the two date formats in the files, and drops stamps that cannot be parsed (one bid and one ask stamp in each of AMZN, NFLX and NKE). It then places every stock on the NYSE regular-session minute grid from `exchange-calendars`, stamps each bar at its end, and keeps missing minutes as missing. The cleaned panel has 849,810 stock-minutes.

- **Targets.** The target is log(RV + 10⁻⁶), where RV is the realised volatility of the next H = 5, 15 or 30 one-minute returns. A missing trade price may be carried forward for at most one minute, a window needs real trades at both ends and in at least 80% of its minutes, and no window crosses the close.

- **Validation design.** Models are trained on an expanding window by calendar month. March to June are the four validation folds and July 2021 is the final check. July had already been examined with an earlier version of the project, so it is a retrospective check rather than an untouched test set. Every training label ends before the evaluation month starts. Rows at H = 15:

  | Evaluation month | Training months | Training rows (pooled) | Scored rows |
  | --- | --- | --- | --- |
  | March | Jan–Feb | 146,937 | 109,383 |
  | April | Jan–Mar | 256,320 | 97,206 |
  | May | Jan–Apr | 357,968 | 100,607 |
  | June | Jan–May | 458,575 | 105,902 |
  | July | Jan–Jun | 564,477 | 76,008 |

## 3. Step-by-Step Execution Workflow

A full run overwrites everything in `results/`. To keep the delivered results for comparison, run from a second copy of the project folder.

### 3.1 Step 1: Check the inputs

Open the project folder in VS Code (or Jupyter), open the notebook and select the `.venv` interpreter as the kernel. Run the first code cell. It checks that `intraday/` holds the 17 CSV files and stops with an error if it does not, which usually means the notebook was started from the wrong folder.

### 3.2 Step 2: Run the notebook

Choose **Run All**. The cells share variables and must run from top to bottom. To run without an editor, install `nbconvert` and execute a copy of the notebook:

```bash
python -m pip install nbconvert
jupyter nbconvert --to notebook --execute Intraday_Volatility_Forecasting.ipynb \
  --output run_check.ipynb --ExecutePreprocessor.timeout=-1
```

The run fits every model for 5 months and 3 horizons under three pipelines, the control and sensitivity models, and 17 leave-one-stock-out models, so it takes a while.

| Notebook sections | What they do |
| --- | --- |
| 1–3 | Inputs and parameters, raw layout, parsing and the minute grid, data audit |
| 4–6 | Returns, realised volatility and targets; 49 predictors; masking check of the carry-forward rule |
| 7–9 | Expanding-window splits, preprocessing fitted on training data only, three pipelines and tuning |
| 10–12 | High-volatility alerts, month-by-month forecasts with controls, leave-one-stock-out test |
| 13–15 | Scoring, figures, day-block bootstrap intervals and sensitivity checks |
| 16–17 | Integrity checks and an index of every output file |

### 3.3 Step 3: Check the outputs

Section 16 checks that the features do not change when future data are removed, recomputes the cross-stock averages by hand and confirms that every fold and comparison is present. Section 17 lists the files written to `results/`. Compare the new tables with the reference values in Section 4.

## 4. Model Configuration and Reference Results

- **Models.** A historical-volatility (HV) baseline, Ridge, Lasso and XGBoost, each under three pipelines: per-stock, pooled across stocks, and pooled with stock identity.
  - Ridge penalty from {0.001, 0.05} and Lasso penalty from {0.001, 0.015}, per observation.
  - XGBoost: learning rate 0.075, row subsampling 0.9, column subsampling 0.85, minimum child weight 10, depth from {3, 5}, number of trees by early stopping with patience 50 and at most 300.
  - Hyper-parameters are chosen on the last 20% of each fold's training days, using evenly spaced subsamples of 24,000 training rows and 8,000 validation rows. A 120-minute long window is selected in all 15 fold–horizon combinations.

- **Alert models.** An event is a future RV above the stock's own 90th percentile, estimated on the earlier part of the training period. Model A is a logistic regression on past RV, B a logistic regression on all selected predictors, and C an XGBoost classifier on the same predictors. Probabilities are recalibrated on the last 20% of training days, and the alert threshold, set to flag about 10% of those minutes, is frozen for the evaluation month.

- **Intervals.** Paired comparisons in July use a bootstrap that resamples whole trading days 500 times.

- **Reference results, July 2021.** A correct run reproduces these values from `results/tables/08_regression_main.csv` and `12_alert_performance.csv` (rows with `month = 7`; alert rows with `dimension = all`):

  | Quantity | H = 5 | H = 15 | H = 30 |
  | --- | --- | --- | --- |
  | Scored rows | 83,023 | 76,008 | 67,113 |
  | Log RMSE, HV baseline (`history`) | 0.6924 | 0.3466 | 0.2853 |
  | Log RMSE, pooled Ridge (`pool_Ridge`) | 0.5373 | 0.3042 | 0.2592 |
  | Log RMSE, pooled XGBoost (`pool_XGB`) | 0.5160 | 0.2704 | 0.2219 |
  | Log RMSE, pooled XGBoost with stock identity (`pool_id_XGB`) | 0.5157 | 0.2729 | 0.2204 |
  | Alert average precision, A / B / C | 0.216 / 0.369 / 0.389 | 0.188 / 0.357 / 0.375 | 0.165 / 0.353 / 0.386 |

## 5. Tracing Report Results to the Outputs

- **Report tables.** Table 1 comes from `01_data_audit.csv`, Table 2 from `02_masking_check.csv`, Table 4 from `05_inner_window_selection.csv`, Table 6 from `06_fitted_parameters.csv` and `08_regression_main.csv`, Tables 7 and 8 from `08_regression_main.csv`, Tables 9, 12 and 15 from `10_paired_experiments_and_sensitivity.csv` and `11_day_block_intervals.csv`, Tables 10 and 11 from `09_regression_by_group.csv`, Table 13 from `07_leave_one_asset_out.csv`, and Table 14 from `12_alert_performance.csv`. Tables 3 and 5 describe the design and have no CSV.

- **Report figures.** The four report figures were drawn from the saved outputs. Figure 1 uses the stock-level rows of `09_regression_by_group.csv` at H = 15 for stocks with at least 500 scored rows. Figure 2 averages `actual_log`, `history` and `pool_XGB` by minute of the day in `predictions/fold_7_H15.csv.gz`. Figure 3 uses `07_leave_one_asset_out.csv`. Figure 4 uses `13_probability_calibration.csv` and keeps bins with at least 50 minutes.

- **A single forecast.** Each row of `results/predictions/fold_{month}_H{horizon}.csv.gz` is one stock at one forecast time. `rv` is the realised volatility on its original scale, `history` is the baseline, and the model columns (for example `pool_XGB`) are on the log(RV + 10⁻⁶) scale. Convert a forecast to basis points as `10000 * (exp(pool_XGB) - 1e-6)`. The alert probabilities are `prob_A`, `prob_B` and `prob_C`.

- **Column names in the tables.** `month` is the evaluation month and `H` the horizon in minutes. `n` is the number of scored rows, `rmse_log` the log RMSE, `mae_bp` the MAE in basis points (1 bp = 0.0001), `r2_hist` the R² against the HV baseline, `delta_qlike` the QLIKE difference from the baseline (negative is better), and `rho_equal` the within-stock Spearman correlation averaged across stocks.
