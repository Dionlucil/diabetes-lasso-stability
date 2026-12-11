CONCL = [r"""
## What the numbers say

On the full data, 10-fold CV gives $\lambda_{\min} = 1.015$, which keeps 7 of 10 variables, and $\lambda_{1\text{SE}} = 5.893$, which keeps 5: BMI, S5, BP, S3 and (barely, coefficient $-0.54$) sex.

Prediction barely depends on the choice. In repeated nested CV, OLS with all ten variables has out-of-sample $R^2$ 0.489, ridge 0.487 and the lasso at $\lambda_{\min}$ 0.486 (8.1 variables on average). The lasso at $\lambda_{1\text{SE}}$ uses 4.4 variables on average and gives up about 0.03 of $R^2$ (0.457), beating OLS in 11 of 50 test folds. Every model leaves roughly half the variance unexplained.

The selected set is much less stable than the predictions. Across 500 bootstrap resamples, BMI, S5 and BP are kept almost every time under both rules, and S3 in 96% under $\lambda_{1\text{SE}}$. Beyond those four, the answer moves: sex is kept in 61% of resamples under $\lambda_{1\text{SE}}$, S6 in 39%, and the remaining four in 13% or less. Each rule produced 35 different variable sets. The exact five-variable set chosen on the full data came back in only 21.2% of resamples, and the seven-variable $\lambda_{\min}$ set in 3.2%.
""", r"""
## Reading the results

A variable that drops out is not shown to be unrelated to progression. S1 (total cholesterol) and S2 (LDL) are correlated at 0.897, and S3 and S4 at $-0.738$, so the lasso tends to keep one of a correlated pair and the choice between them can flip from sample to sample. The S3 (HDL) coefficient is $+4.8$ in OLS but $-10.6$ at $\lambda_{\min}$, and S1 is $-37.7$ in OLS but $-4.8$ in the lasso: large swings like these come from the collinearity, not from biology.

The bootstrap overstates how many variables $\lambda_{\min}$ keeps: duplicated patients land in both training and validation folds of the inner CV, which pushes CV toward a smaller penalty. That is likely why all ten variables were kept in a third of the $\lambda_{\min}$ resamples. Treat the frequencies as a relative ranking, not as probabilities. The data are one cross-sectional sample of 442 patients, the outcome scale is not documented in detail by the source, and nothing here is causal.
"""]
