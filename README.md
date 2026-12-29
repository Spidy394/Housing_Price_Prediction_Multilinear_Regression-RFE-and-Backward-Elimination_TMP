# Project Title

**Housing Price Prediction Using Multiple Linear Regression, Backward Elimination, and Recursive Feature Elimination**

# Brief Problem Statement

Accurate house price estimation matters to buyers, sellers, and valuation teams, but a raw dataset contains many attributes of uneven usefulness. This project builds a **supervised regression** model to predict house `price` from property attributes in `Housing.csv` and investigates whether removing weak or redundant predictors improves a linear model's out-of-sample accuracy and interpretability.

The analysis compares three models on the same held-out 20% test split:

- **Baseline Multiple Linear Regression (MLR)**, using all 13 encoded predictors as a reference point.
- **Backward Elimination**, which uses statsmodels OLS p-values at a 0.05 threshold to prune predictors that add little independent explanatory power, followed by a **Variance Inflation Factor (VIF)** multicollinearity check.
- **Recursive Feature Elimination (RFE)**, which ranks predictors using a `LinearRegression` estimator on standardized features and retains the top 5.

Models are evaluated with **R², MAE, and RMSE** on the test set, and the residual plot checks the linear specification for bias and changing error spread. The complete analysis, visualizations, and report are contained in `Housing_Price_Prediction.ipynb`.

# Summary of Findings

- The dataset contains **545 house records and 13 columns**: `price` as the continuous target plus 12 raw attributes (5 numeric, 6 binary yes/no, and 3-level `furnishingstatus`). There are **no missing values or duplicate rows**.
- `price` is **right-skewed** (mean 4,766,729; median 4,340,000; range 1,750,000-13,300,000), and `area` shows a similar skew.
- Among numeric predictors, **`area` (r = 0.54)** and **`bathrooms` (r = 0.52)** have the strongest linear relationships with `price`, followed by `stories` (r = 0.42), `parking` (r = 0.38), and `bedrooms` (r = 0.37).
- After binary and one-hot encoding, the 13 predictors are split **80/20** into 436 training and 109 test rows, with `StandardScaler` fitted on the training data only.
- The **baseline full MLR** achieves **test R² = 0.6529**, **MAE = 970,043.40**, and **RMSE = 1,324,506.96**. The full-model training fit has R² = 0.686, adjusted R² = 0.676, and F-statistic = 70.90 (`Prob(F) = 2.16e-97`).
- **Backward Elimination drops 3 predictors** across successive refits - `bedrooms` (p = 0.3090), `furnishingstatus_semi-furnished` (p = 0.3101), and `guestroom` (p = 0.1057) - leaving **10 features** with **test R² = 0.6480**, **MAE = 981,869.03**, and **RMSE = 1,333,822.91**.
- All 10 retained predictors have **VIF between 1.038 and 1.326**, well below the usual threshold of 5, so multicollinearity is negligible after pruning.
- **RFE (5)** selects `area`, `bathrooms`, `stories`, `airconditioning`, and `prefarea`, but test performance falls to **R² = 0.5740**, **MAE = 1,086,993.50**, and **RMSE = 1,467,413.32**.
- Every RFE-selected feature is also retained by Backward Elimination; `area`, `bathrooms`, `stories`, `airconditioning`, and `prefarea` are common to all three feature sets.
- The **baseline records the best test metrics**, while Backward Elimination is effectively tied with it using three fewer features. No feature-selection method improves on the baseline's test R².
- The residual plot for the Backward Elimination model shows residuals centred near zero but with larger spread and a few pronounced positive outliers at higher predicted prices, matching the non-normal OLS diagnostics (skew 0.833, kurtosis 5.791, `Prob(JB) = 2.10e-42`).

# Detailed Model Findings

## Test-Set Model Comparison

| Model | Features | R² | MAE | RMSE |
| --- | ---: | ---: | ---: | ---: |
| Baseline MLR | 13 | 0.6529 | 970,043.40 | 1,324,506.96 |
| Backward Elimination | 10 | 0.6480 | 981,869.03 | 1,333,822.91 |
| RFE (5) | 5 | 0.5740 | 1,086,993.50 | 1,467,413.32 |

Backward Elimination trades 0.0049 of test R² and about 11,826 of MAE for a three-feature reduction, whereas RFE's five-feature cut costs roughly 0.079 of R² and about 117k of MAE.

## Backward Elimination Decisions

| Feature | p-value at removal | Interpretation |
| --- | ---: | --- |
| `bedrooms` | 0.3090 | Correlates with price (r = 0.37), but adds little independent signal once `area` and `bathrooms` are included. |
| `furnishingstatus_semi-furnished` | 0.3101 | Not distinguishable from the furnished reference level once other amenities are controlled for. |
| `guestroom` | 0.1057 | Weakest remaining predictor above the 0.05 threshold. |

**Retained 10 features:** `area`, `bathrooms`, `stories`, `mainroad`, `basement`, `hotwaterheating`, `airconditioning`, `parking`, `prefarea`, `furnishingstatus_unfurnished`.

## RFE Ranking

| Ranking | Feature | Selected in top 5 |
| ---: | --- | --- |
| 1 (tie) | `area`, `bathrooms`, `stories`, `airconditioning`, `prefarea` | Yes |
| 2 | `basement` | No |
| 3 | `parking` | No |
| 4 | `furnishingstatus_unfurnished` | No |
| 5 | `hotwaterheating` | No |
| 6 | `mainroad` | No |
| 7 | `guestroom` | No |
| 8 | `furnishingstatus_semi-furnished` | No |
| 9 | `bedrooms` | No |

RFE agrees with Backward Elimination on the three weakest features (`bedrooms`, `furnishingstatus_semi-furnished`, `guestroom`), but its aggressive five-feature cut discards `basement`, `parking`, unfurnished status, and `hotwaterheating` that the p-value approach keeps.

## Multicollinearity and Residual Diagnostics

- All retained VIF values are close to 1 (`hotwaterheating` 1.038, `furnishingstatus_unfurnished` 1.079, `prefarea` 1.136, `basement` 1.162, `mainroad` 1.166, `parking` 1.202, `bathrooms` 1.214, `airconditioning` 1.253, `area` 1.276, `stories` 1.326), confirming that the retained predictors are not redundant with one another.
- The full-model OLS summary reports an Omnibus test p-value of 0.000, Jarque-Bera = 191.938, skew = 0.833, and kurtosis = 5.791. Together with the right-skewed target and the residual plot, this indicates non-normal errors and larger absolute errors on expensive homes.
- The large condition number in the full OLS summary (3.48e+04) reflects differing feature scales (for example, `area` in the thousands versus 0/1 indicators) rather than severe collinearity among the retained predictors.

## Validation Note

This is a supervised regression task with a held-out test set, so R², MAE, and RMSE directly measure generalization. All comparisons use the same 80/20 split (`random_state=42`), and scaling is fitted on training data only to avoid leakage. The training R² of 0.686 in the statsmodels summary is an in-sample figure and is not directly comparable to the test-set R² values. Because results come from a single split, k-fold cross-validation would give a more stable estimate; coefficients and feature rankings represent associations in this dataset, not causal effects.

# Repository Contents

- `Housing_Price_Prediction.ipynb` - complete notebook with EDA, preprocessing, baseline MLR, Backward Elimination, VIF check, RFE, model comparison, residual analysis, and report. Run with `jupyter notebook Housing_Price_Prediction.ipynb`.
- `Housing.csv` - original dataset used for the analysis (545 rows, 13 columns).
- `README.md` - project overview and summary of findings.

# Conclusion

This project demonstrates how supervised linear regression and feature selection can be used together to estimate house prices and identify which property attributes carry predictive signal.

The full 13-feature baseline explains about 65% of test-set price variance. Backward Elimination removes three predictors that fail the 0.05 significance threshold, producing a 10-feature model with essentially unchanged accuracy and negligible multicollinearity (all VIF values below 1.33). RFE shows that five attributes - `area`, `bathrooms`, `stories`, `airconditioning`, and `prefarea` - capture much of the signal, but reducing to only five features lowers test R² noticeably.

Overall, the project favours the simpler 10-feature model as the most balanced linear baseline, while the skewed price distribution and residual diagnostics point to log-transforming the target or exploring nonlinear models as sensible next steps for improving accuracy on high-value homes.
