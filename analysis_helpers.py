"""Small helpers shared by the notebook's regression examples."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def preprocess(numeric, categorical, scale=False):
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()) if scale else SimpleImputer(strategy="median")
    return ColumnTransformer([
        ("num", num, numeric),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), categorical),
    ], verbose_feature_names_out=False)


def ols_summary(y, predictors, hac_lags=0):
    """Fit OLS and return coefficient, 95% CI and p-value; optional Bartlett HAC."""
    predictors = predictors.astype(float)
    X = np.column_stack([np.ones(len(predictors)), predictors.to_numpy()])
    beta = np.linalg.lstsq(X, np.asarray(y, dtype=float), rcond=None)[0]
    residual = np.asarray(y) - X @ beta
    n, k = X.shape
    bread = np.linalg.pinv(X.T @ X)
    if hac_lags:
        scores = X * residual[:, None]
        meat = scores.T @ scores
        for lag in range(1, min(hac_lags, n-1) + 1):
            cross = scores[lag:].T @ scores[:-lag]
            meat += (1 - lag / (hac_lags + 1)) * (cross + cross.T)
        cov = n / (n-k) * bread @ meat @ bread
    else:
        cov = (residual @ residual / (n-k)) * bread
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    crit = stats.t.ppf(.975, n-k)
    return pd.DataFrame({"estimate": beta, "low_95": beta-crit*se, "high_95": beta+crit*se,
                         "p_value": 2*stats.t.sf(np.abs(beta/se), n-k)},
                         index=["intercept", *predictors.columns])
