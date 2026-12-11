# Which variables does the lasso keep, and would it keep them again?

I fit lasso regression to a classic diabetes data set and ask two things: does the sparse model predict worse than least squares or ridge, and how often would the lasso choose the same variables on a fresh sample of patients?

## Data

Diabetes data from Efron, Hastie, Johnstone and Tibshirani (2004), "Least Angle Regression", Annals of Statistics 32(2). File `diabetes.tab.txt` from https://www4.stat.ncsu.edu/~boos/var.select/diabetes.tab.txt. 442 patients, no missing values. Ten baseline variables: age, sex, body mass index (BMI), mean blood pressure (BP) and six serum measurements, S1 to S6 (in the original paper: total cholesterol, LDL, HDL, total cholesterol/HDL, log triglycerides, glucose). The outcome Y is a measure of disease progression one year after baseline (mean 152, SD 77). The notebook downloads the file if `data/` is empty.

## Method

Variables are standardised. The lasso solves

min over (b0, b) of (1/2n) sum_i (y_i - b0 - x_i'b)^2 + lambda sum_j |b_j|

which sets some coefficients exactly to zero. Lambda is chosen by 10-fold cross-validation at the minimum error (lambda_min) or by the one-standard-error rule (lambda_1se, the largest lambda within one SE of the minimum). Comparisons: ordinary least squares, ridge (CV lambda) and a mean-only null model.

Prediction is scored by repeated nested CV: 5 outer folds x 10 repeats, with the scaler and lambda refitted inside each training fold. Selection stability: 500 bootstrap resamples, each with its own CV choice of lambda; the selection frequency of variable j is the share of resamples with a nonzero coefficient.

## Results

Full data: lambda_min = 1.015 keeps 7 variables; lambda_1se = 5.893 keeps 5 (BMI, S5, BP, S3, sex).

| Model | Out-of-sample R2 (mean of 50 folds) | SD | RMSE | Variables used (mean) |
|---|---|---|---|---|
| Null (training mean) | 0.000 | 0.000 | 77.0 | 0 |
| OLS | 0.489 | 0.081 | 54.9 | 10 |
| Ridge, CV lambda | 0.487 | 0.078 | 55.0 | 10 |
| Lasso, lambda_min | 0.486 | 0.078 | 55.0 | 8.1 |
| Lasso, lambda_1se | 0.457 | 0.062 | 56.6 | 4.4 |

Bootstrap selection frequency (lambda_min / lambda_1se): BMI 1.00 / 1.00, S5 1.00 / 1.00, BP 1.00 / 0.996, S3 0.816 / 0.962, sex 1.00 / 0.610, S6 0.888 / 0.388, S4 0.710 / 0.126, S2 0.592 / 0.100, S1 0.874 / 0.096, age 0.830 / 0.036.

Each rule produced 35 distinct variable sets in 500 resamples. The five-variable lambda_1se set from the full data reappeared in 21.2% of resamples; the seven-variable lambda_min set in 3.2%.

So the predictions are stable and the variable list is not. Four variables (BMI, S5, BP, S3) are kept almost every time under lambda_1se; the rest come and go.

## Caveats

- A dropped variable is not shown to be irrelevant. S1 and S2 correlate at 0.897 and S3 and S4 at -0.738, so the lasso keeps one of a pair and can switch between them.
- Bootstrap duplicates fall in both the training and validation parts of the inner CV, which pushes CV towards a smaller lambda. This likely inflates the lambda_min frequencies (all ten variables were kept in 33.6% of those resamples). Read the frequencies as a ranking, not as probabilities.
- One cross-sectional sample of 442 patients; the source documents the outcome scale only briefly. Nothing here is causal.
- All models explain about half the variance at best.

## Files

- `diabetes_lasso.ipynb`: the analysis with outputs
- `build.py` (with `concl.py`): builds the notebook; `cards.py`: draws the four summary cards
- `results_coefficients.csv`, `results_cv.csv`, `results_cv_folds.csv`, `results_stability.csv`
- `figures/`, `cards/`

Python 3.10, pandas, numpy, scikit-learn, matplotlib.
