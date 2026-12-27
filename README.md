# Spotify Listener Analytics

**Does a recommendation change increase listening time or Premium sign-ups?** This portfolio case study walks through how to answer that question with an A/B test, then builds models and explores daily listening trends. All shared results come from **fictional, reproducible data**. This is independent coursework, not an official Spotify analysis or an affiliation with Spotify.

[Open the notebook](spotify_listener_analytics.ipynb)

## Interactive dashboard

[Open the live Listener Experiment Lab](https://yojakdev.github.io/dashboards/spotify.html). Explore the synthetic A/B cohort by starting subscription, device and city tier, compare eligible Free-starter upgrades, switch model-evaluation metrics, and browse a separate simulated daily timeline.

The dashboard uses 48 precomputed cohort comparisons, 120 daily aggregates and full-sample model-evaluation summaries; it does not export individual listener rows or IDs. It uses the original generator and notebook methods, including Welch confidence intervals, an eligible Free-starter conversion denominator, the original regression holdout and nested KNN cross-validation. Filtered subgroup intervals are exploratory and not multiple-testing adjusted.

To reproduce the dashboard data (in the project environment below):

```bash
python dashboard_aggregates.py > dashboard_data.json
```

The key results were independently reproduced from the existing generator and model helpers. The dashboard is AI-assisted; no claim about actual Spotify listeners or deployed models.

## What the demo found

| Question | Result on the synthetic data |
| --- | --- |
| Did the test change listening time? | Test listeners averaged **73.1 more minutes** than control (95% CI: **62.4 to 83.8**). |
| Did more Free listeners upgrade? | **19.31%** in Test vs **13.82%** in Control, a difference of **5.49 percentage points**. Premium starters were excluded from this comparison. |
| Did the regression beat a simple baseline? | Holdout RMSE was **96.9 minutes** for linear regression versus **163.1 minutes** for predicting the training mean. |

The balanced logistic model reached about **0.65 ROC-AUC** for Free-user conversion in cross-validation. The tuned KNN reached about **83% accuracy** but missed every observed upgrade at its default cutoff, close to simply predicting no one upgrades.

The generator deliberately creates patterns for the notebook to detect. The results show how the analysis works, not what happened on Spotify.

## What the notebook covers

- **Exploratory analysis:** distributions, percentiles, correlations, and why biased samples can give misleading answers.
- **A/B testing:** Welch’s test, an effect size and confidence interval, and a separate conversion analysis for Free starters.
- **Machine learning:** linear, Ridge, and Lasso regression; logistic regression, KNN, and decision trees. Imputation and encoding are fitted inside the training pipeline; KNN and tree tuning use nested cross-validation.
- **Time series:** weekday versus weekend listening and a segmented trend around a simulated rollout. The trend alone does not establish causation.

The models use same-period demo features. A production model would need a prediction date, features available before that date, and an out-of-time test.

## Run it locally

Tested on Python 3.12. No CSV downloads, Spotify account, or API keys needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt jupyterlab
jupyter lab spotify_listener_analytics.ipynb
```

Select the project environment and run all cells to regenerate the figures. The notebook includes saved text results from the demo. The original course notebook and data are not included.

## Files

| File | Purpose |
| --- | --- |
| [`spotify_listener_analytics.ipynb`](spotify_listener_analytics.ipynb) | Thirteen analysis questions with code, interpretations, and demo results |
| [`demo_data.py`](demo_data.py) | Seeded generator for fictional listeners and daily totals |
| [`analysis_helpers.py`](analysis_helpers.py) | Fold-safe preprocessing and regression summaries |
