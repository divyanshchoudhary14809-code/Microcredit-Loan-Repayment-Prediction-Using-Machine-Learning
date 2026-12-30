# Microcredit Loan Repayment Prediction Using Machine Learning

A classification project that estimates whether a mobile microcredit customer will repay a loan within five days. It uses historical customer tenure, recharge, loan, balance and payback behaviour to study repayment patterns and build a repayment-probability model.

## Project objective

The target column is label:

- 1 — the customer repaid the loan within 5 days.
- 0 — the customer did not repay the loan within 5 days.

The source file contains 209,593 records. After removing the exported row index and duplicate records, the cleaned dataset contains 209,592 records. The observed repayment classes are imbalanced, so the project reviews class-specific recall, balanced accuracy and the confusion matrix in addition to overall metrics.

## Streamlit dashboard

The dashboard presents five sections:

1. Overview — project objective, dataset size, observed target distribution and selected classifier.
2. Customer Behaviour — repayment patterns by recharge activity, loan activity, customer tenure and transaction month.
3. Model Performance — comparison of five classifiers, Hist Gradient Boosting tuning, threshold analysis, ROC and precision–recall curves, confusion matrix, and Extra Trees feature importance.
4. Repayment Simulator — enter a customer behaviour profile and obtain an estimated probability of repayment within five days.
5. Data Quality — cleaning decisions, target imbalance, training sample and methodological caveats.

### Run locally

1. Clone or download this repository.
2. Install dependencies with: pip install -r requirements.txt
3. Start the dashboard from the repository root with: streamlit run app.py

The app reads Micro-credit-Data-file.csv from the same folder as app.py. It trains the classifiers when the dashboard is first opened and caches the fitted models for the session.

### Deploy with Streamlit Community Cloud

1. Open https://share.streamlit.io/ and connect GitHub.
2. Select this repository and the main branch.
3. Set the app file path to app.py.
4. Deploy. Keep Micro-credit-Data-file.csv, app.py, model_utils.py and requirements.txt in the repository root.

## Modeling approach

- Data cleaning removes the exported index column, the constant pcircle field and duplicate rows.
- msisdn is excluded from model inputs because it is a customer identifier. The raw date string is converted into calendar features.
- Feature engineering creates recharge-to-loan ratios, average recharge and loan amounts, activity ratios, payback differences, tenure/activity groups and transaction-date indicators.
- The 90-day activity count already includes the most recent 30 days. Total-frequency features therefore use the 90-day count directly instead of adding overlapping 30-day and 90-day windows.
- Five classifiers are compared: Logistic Regression, Decision Tree, Random Forest, Extra Trees and Hist Gradient Boosting.
- Hist Gradient Boosting is tuned using Log Loss. The notebook and dashboard fit imputers and encoders inside model pipelines, after the train/validation split.

## Evaluation and limitations

- The dashboard uses a deterministic, stratified 25,000-row sample for interactive model fitting (20,000 training rows and 5,000 validation rows). Full-data descriptive summaries still use the cleaned dataset.
- On the current sample run, the tuned model achieved validation ROC-AUC of approximately 0.921 and PR-AUC of approximately 0.987. At the default 0.50 threshold, recall for the not-repaid class was approximately 52.6%. Review this class-specific recall rather than relying on overall accuracy.
- Model comparison and hyperparameter selection reuse the same validation split, so the winning validation score may be optimistic. Use nested cross-validation or an untouched, time-separated test set for a final performance estimate.
- Since most rows are label 1, accuracy and majority-class recall alone can be misleading. Review recall for label 0 (not repaid), balanced accuracy and the confusion matrix when choosing a classification threshold.
- feature_importance.csv is the Extra Trees comparator's impurity-based importance, calculated using the dashboard's stratified modelling sample. It is not the selected Hist Gradient Boosting model's feature importance.
- The data covers June–August 2016. It is historical and does not represent current customer activity. The simulator is a demonstration, not an automatic credit approval/decline system or a guarantee of repayment.

## Repository contents

- Micro-credit-Data-file.csv — source transaction and customer-behaviour dataset.
- Micro-credit-card-Data-Description.xlsx — source field definitions.
- code.ipynb — step-by-step analysis, feature engineering, model comparison, tuning and evaluation.
- microcredit_feature_engineered.csv — feature-engineered export from the earlier notebook run. Rerun Step 5 in the updated notebook to refresh this export with corrected overlapping-window frequency features.
- feature_importance.csv — updated Extra Trees feature-importance output.
- model_comparison.csv — model comparison metrics from the reproducible 25,000-row dashboard sample.
- hist_gradient_boosting_tuning.csv — six Hist Gradient Boosting parameter combinations and their validation metrics.
- project 2 report.docx and Microcredit_Loan_Repayment_Prediction.pptx — supporting report and presentation.
- app.py and model_utils.py — Streamlit interface and reusable preprocessing/model pipeline.
- requirements.txt — dashboard and notebook dependencies.

## Technologies

Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Plotly and Streamlit.
