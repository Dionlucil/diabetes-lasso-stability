import nbformat as nbf, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Which variables does the lasso keep, and would it keep them again?

Data: the diabetes data of Efron, Hastie, Johnstone and Tibshirani (2004), "Least Angle Regression", Annals of Statistics 32(2). 442 diabetes patients, ten baseline variables (age, sex, body mass index, mean blood pressure and six blood serum measurements S1 to S6) and a quantitative measure of disease progression one year after baseline. File `diabetes.tab.txt` from Professor Dennis Boos's page at NC State, `www4.stat.ncsu.edu/~boos/var.select/diabetes.tab.txt`. The same data ship, already scaled, with scikit-learn.

The question: when the lasso picks a subset of the ten variables, how much of that choice survives a fresh sample of patients? And does the sparse model predict any worse than least squares or ridge?
""")
code(r"""
import os, warnings, numpy as np, pandas as pd, matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
from sklearn.linear_model import LinearRegression, LassoCV, RidgeCV, Lasso, lasso_path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, RepeatedKFold
pd.set_option("display.width", 140)
os.makedirs("data", exist_ok=True); os.makedirs("figures", exist_ok=True)
if not os.path.exists("data/diabetes.tab.txt"):
    import urllib.request
    urllib.request.urlretrieve("https://www4.stat.ncsu.edu/~boos/var.select/diabetes.tab.txt", "data/diabetes.tab.txt")
d = pd.read_csv("data/diabetes.tab.txt", sep="\t")
print("rows:", len(d), "| missing values:", int(d.isna().sum().sum()))
F = [c for c in d.columns if c != "Y"]
print(d.describe().T[["mean", "std", "min", "max"]].round(2))
X = d[F].values.astype(float); y = d.Y.values.astype(float); n, p = X.shape
print("\ncorrelation of each variable with Y:"); print(d.corr()["Y"].drop("Y").round(3).sort_values(ascending=False).to_string())
print("\nlargest correlation between predictors: S1 and S2 =", round(d.S1.corr(d.S2), 3), "| S3 and S4 =", round(d.S3.corr(d.S4), 3))
""")
md(r"""
## Method

All variables are standardised. Ordinary least squares minimises $\sum_i (y_i - \beta_0 - x_i^\top\beta)^2$. The lasso adds an $\ell_1$ penalty,

$$\hat\beta^{\text{lasso}} = \arg\min_{\beta_0,\beta}\ \frac{1}{2n}\sum_{i=1}^n (y_i-\beta_0-x_i^\top\beta)^2 + \lambda\sum_{j=1}^p |\beta_j|,$$

which sets some coefficients exactly to zero. Ridge uses $\lambda\sum_j \beta_j^2$ instead and shrinks without zeroing. $\lambda$ is chosen by 10-fold cross-validation, either at the minimum CV error ($\lambda_{\min}$) or by the one-standard-error rule: the largest $\lambda$ whose CV error is within one standard error of the minimum,

$$\lambda_{1\text{SE}} = \max\{\lambda : \mathrm{CV}(\lambda) \le \mathrm{CV}(\lambda_{\min}) + \mathrm{SE}(\lambda_{\min})\}.$$

Prediction error is measured with repeated nested cross-validation (5 outer folds, 10 repeats), so $\lambda$ is tuned only on training folds. Out-of-sample $R^2 = 1 - \sum (y_i-\hat y_i)^2 / \sum (y_i-\bar y_{\text{train}})^2$.

Selection stability: on $B = 500$ bootstrap resamples I refit the lasso with its own CV choice of $\lambda$ and record which variables have $\hat\beta_j \neq 0$. The selection frequency is $\hat\Pi_j = \frac{1}{B}\sum_b \mathbf 1[\hat\beta_j^{(b)} \ne 0]$.
""")
code(r"""
sc = StandardScaler().fit(X); Z = sc.transform(X)
alphas, coefs, _ = lasso_path(Z, y - y.mean(), n_alphas=200, eps=1e-4)
cv = LassoCV(alphas=alphas, cv=KFold(10, shuffle=True, random_state=0)).fit(Z, y)
mse = cv.mse_path_.mean(1); se = cv.mse_path_.std(1, ddof=1) / np.sqrt(cv.mse_path_.shape[1])
i_min = int(np.argmin(mse)); a_min = cv.alphas_[i_min]
a_1se = cv.alphas_[np.where(mse <= mse[i_min] + se[i_min])[0]].max()
b_min = Lasso(alpha=a_min).fit(Z, y).coef_; b_1se = Lasso(alpha=a_1se).fit(Z, y).coef_
b_ols = LinearRegression().fit(Z, y).coef_
T = pd.DataFrame({"OLS": b_ols, "lasso lambda_min": b_min, "lasso lambda_1se": b_1se}, index=F).round(2)
print("lambda_min = %.3f | lambda_1se = %.3f" % (a_min, a_1se))
print("variables kept at lambda_min:", int((b_min != 0).sum()), "| at lambda_1se:", int((b_1se != 0).sum()))
print("\nstandardised coefficients (change in Y per 1 SD of the variable):"); print(T)
T.to_csv("results_coefficients.csv")
""")
code(r"""
NAVY="#111b2e"; OR_="#e2552f"; BL="#2c6fbb"; GR="#7a8aa6"; TL="#2a9d8f"; GD="#c9a227"
pal = [OR_, BL, TL, GD, NAVY, "#8e44ad", "#16a085", "#d35400", "#7f8c8d", "#c0392b"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for j in range(p): ax[0].plot(np.log10(alphas), coefs[j], color=pal[j], lw=1.6, label=F[j])
for a_, ls in [(a_min, "--"), (a_1se, ":")]: ax[0].axvline(np.log10(a_), color=GR, ls=ls)
ax[0].invert_xaxis(); ax[0].set_xlabel("log10 lambda (penalty weakens to the right)"); ax[0].set_ylabel("standardised coefficient")
ax[0].set_title("Lasso path"); ax[0].legend(frameon=False, fontsize=8, ncol=2)
ax[1].errorbar(np.log10(cv.alphas_), mse, yerr=se, color=NAVY, ecolor="#c8cfdc", lw=1.4)
for a_, ls, lab in [(a_min, "--", "lambda_min"), (a_1se, ":", "lambda_1se")]: ax[1].axvline(np.log10(a_), color=OR_, ls=ls, label=lab)
ax[1].invert_xaxis(); ax[1].set_xlabel("log10 lambda"); ax[1].set_ylabel("10-fold CV mean squared error"); ax[1].set_title("Cross-validation curve"); ax[1].legend(frameon=False)
for a_ in ax: a_.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figures/lasso_path_cv.png", dpi=140); plt.show()
""")
md(r"""
## Does the sparse model predict worse?

Repeated nested cross-validation: 5 outer folds repeated 10 times (50 test folds). Inside each training fold, the scaler and $\lambda$ are fitted again with 10-fold CV. The null model predicts the training mean.
""")
code(r"""
def lasso_fit(Xtr, ytr, rule, seed):
    s = StandardScaler().fit(Xtr); Zt = s.transform(Xtr)
    m = LassoCV(n_alphas=100, cv=KFold(10, shuffle=True, random_state=seed)).fit(Zt, ytr)
    mm = m.mse_path_.mean(1); ss = m.mse_path_.std(1, ddof=1) / np.sqrt(m.mse_path_.shape[1]); i = int(np.argmin(mm))
    a = m.alphas_[i] if rule == "min" else m.alphas_[np.where(mm <= mm[i] + ss[i])[0]].max()
    return s, Lasso(alpha=a).fit(Zt, ytr)
rows = []
for r, (tr, te) in enumerate(RepeatedKFold(n_splits=5, n_repeats=10, random_state=0).split(X)):
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]; den = ((yte - ytr.mean())**2).sum()
    s = StandardScaler().fit(Xtr); Zt, Ze = s.transform(Xtr), s.transform(Xte)
    preds = {"null (mean)": np.full(len(te), ytr.mean()),
             "OLS, 10 variables": LinearRegression().fit(Zt, ytr).predict(Ze),
             "ridge, CV lambda": RidgeCV(alphas=np.logspace(-3, 3, 60)).fit(Zt, ytr).predict(Ze)}
    nz = {}
    for rule in ["min", "1se"]:
        s2, m = lasso_fit(Xtr, ytr, rule, r); preds["lasso, lambda_" + rule] = m.predict(s2.transform(Xte)); nz[rule] = int((m.coef_ != 0).sum())
    for k, v in preds.items():
        rows.append(dict(fold=r, model=k, R2=1 - ((yte - v)**2).sum() / den, RMSE=np.sqrt(((yte - v)**2).mean()),
                         n_vars={"null (mean)": 0, "OLS, 10 variables": 10, "ridge, CV lambda": 10}.get(k, nz.get(k.split("_")[-1]))))
E = pd.DataFrame(rows)
S = E.groupby("model", sort=False).agg(R2_mean=("R2", "mean"), R2_sd=("R2", "std"), RMSE_mean=("RMSE", "mean"), vars_mean=("n_vars", "mean")).round(3)
print(S); S.to_csv("results_cv.csv"); E.to_csv("results_cv_folds.csv", index=False)
w = E.pivot(index="fold", columns="model", values="R2")
dd = w["lasso, lambda_1se"] - w["OLS, 10 variables"]
print("\nlasso_1se minus OLS, R2 per test fold: mean %.4f, folds where lasso_1se is better: %d of %d" % (dd.mean(), (dd > 0).sum(), len(dd)))
dm = w["lasso, lambda_min"] - w["OLS, 10 variables"]
print("lasso_min minus OLS, R2 per test fold: mean %.4f, folds where lasso_min is better: %d of %d" % (dm.mean(), (dm > 0).sum(), len(dm)))
""")
md(r"""
## Would the lasso pick the same variables again?

500 bootstrap resamples of the 442 patients. Each resample gets its own 10-fold CV choice of $\lambda$ (both rules), and I record which variables are nonzero.
""")
code(r"""
rng = np.random.default_rng(1); B = 500; sel = {"min": np.zeros((B, p), bool), "1se": np.zeros((B, p), bool)}
for b in range(B):
    idx = rng.integers(0, n, n)
    for rule in ["min", "1se"]:
        _, m = lasso_fit(X[idx], y[idx], rule, b); sel[rule][b] = m.coef_ != 0
P = pd.DataFrame({"selected, lambda_min": sel["min"].mean(0), "selected, lambda_1se": sel["1se"].mean(0),
                  "kept on full data, lambda_min": b_min != 0, "kept on full data, lambda_1se": b_1se != 0}, index=F)
print(P.sort_values("selected, lambda_1se", ascending=False).round(3)); P.to_csv("results_stability.csv")
for rule in ["min", "1se"]:
    sets = pd.Series(["+".join(np.array(F)[r]) for r in sel[rule]]).value_counts()
    full = "+".join(np.array(F)[(b_min if rule == "min" else b_1se) != 0])
    print("\nlambda_%s: %d distinct variable sets in %d resamples; the full-data set appears in %.1f%%; most common set: %s (%.1f%%)"
          % (rule, len(sets), B, 100 * sets.get(full, 0) / B, sets.index[0], 100 * sets.iloc[0] / B))
    print("   number of variables kept: median %d, range %d to %d" % (np.median(sel[rule].sum(1)), sel[rule].sum(1).min(), sel[rule].sum(1).max()))
""")
code(r"""
o = P.sort_values("selected, lambda_1se").index
fig, ax = plt.subplots(figsize=(8, 5))
yy = np.arange(p)
ax.barh(yy + .2, P.loc[o, "selected, lambda_min"], .4, color=BL, label="lambda_min")
ax.barh(yy - .2, P.loc[o, "selected, lambda_1se"], .4, color=OR_, label="lambda_1se")
ax.set_yticks(yy); ax.set_yticklabels(o); ax.set_xlim(0, 1.05); ax.set_xlabel("share of 500 bootstrap resamples where the variable is kept")
ax.axvline(.5, color=GR, ls="--", lw=.8); ax.legend(frameon=False, loc="lower right"); ax.spines[["top","right"]].set_visible(False)
ax.set_title("Lasso selection frequency")
plt.tight_layout(); plt.savefig("figures/selection_frequency.png", dpi=140); plt.show()
""")
exec(open("concl.py", encoding="utf-8").read())
for s in CONCL: md(s)
nb.cells = C
nbf.write(nb, "diabetes_lasso.ipynb")
