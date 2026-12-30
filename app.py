from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model_utils import (
    DEFAULT_SAMPLE_SIZE,
    calculate_threshold_metrics,
    make_customer_row,
    train_project,
)

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "Micro-credit-Data-file.csv"

st.set_page_config(
    page_title="Microcredit Repayment Prediction",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {max-width: 1450px; padding-top: 1.35rem; padding-bottom: 2.5rem;}
      .hero {padding: 1.45rem 1.65rem; border: 1px solid rgba(128,128,128,.25);
             border-radius: 16px; margin-bottom: 1.25rem;}
      .hero-kicker {font-size: .76rem; letter-spacing: .14em; text-transform: uppercase;
                    opacity: .72; font-weight: 700;}
      .hero h1 {font-size: 2rem; margin: .35rem 0 .3rem 0;}
      .hero p {margin: 0; opacity: .82;}
      div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.2);
        border-radius: 12px; padding: .8rem 1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


@st.cache_resource(show_spinner=False)
def get_assets(data_path: str):
    return train_project(data_path, sample_size=DEFAULT_SAMPLE_SIZE)


with st.spinner("Loading the microcredit dataset and training the project models…"):
    try:
        assets = get_assets(str(DATA_FILE))
    except Exception as exc:
        st.error("The dashboard could not prepare the project data or train its models.")
        st.exception(exc)
        st.info("Confirm that Micro-credit-Data-file.csv is beside app.py and requirements.txt is installed.")
        st.stop()

info = assets["data_info"]
counts = assets["full_target_counts"]
total_records = int(sum(counts.values()))
repayment_rate = counts.get(1, 0) / max(total_records, 1)
default_rate = counts.get(0, 0) / max(total_records, 1)
metrics = assets["validation_metrics"]

with st.sidebar:
    st.title("📱 Microcredit Analytics")
    st.caption("Customer behaviour · Repayment prediction")
    page = st.radio(
        "Navigation",
        ["Overview", "Customer Behaviour", "Model Performance", "Repayment Simulator", "Data Quality"],
    )
    st.divider()
    st.caption("Target: repayment within 5 days")
    st.caption(f"Model fit sample: {assets['sample_size']:,} stratified records")

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Machine learning · Credit risk analytics</div>
      <h1>Microcredit Loan Repayment Prediction</h1>
      <p>Understand customer recharge and loan behaviour, compare classification models, and estimate the likelihood of repayment within five days.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == "Overview":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customer records", f"{total_records:,}")
    c2.metric("Repaid within 5 days", pct(repayment_rate))
    c3.metric("Not repaid within 5 days", pct(default_rate))
    c4.metric("Validation ROC-AUC", f"{assets['validation_roc_auc']:.3f}")

    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Project objective")
        st.write(
            "A telecom provider working with a Microfinance Institution offers small mobile-based loans. "
            "The repayment label records whether the customer repaid within five days of issuing the loan. "
            "The project uses past recharge, loan, balance and payback behaviour to estimate repayment probability."
        )
        st.markdown(
            "**Target labels**\n\n"
            "- 1 — repaid within 5 days\n"
            "- 0 — did not repay within 5 days"
        )
        st.caption("Dataset dates: {} to {}".format(info["date_min"].date(), info["date_max"].date()))
    with right:
        st.subheader("Workflow")
        st.markdown(
            "1. Inspect and clean customer transaction records.\n"
            "2. Explore repayment patterns across recharge, loan activity and tenure.\n"
            "3. Create behavioural ratios, averages and activity groups.\n"
            "4. Compare five classifiers and tune Hist Gradient Boosting.\n"
            "5. Evaluate repayment probabilities and key model features."
        )

    st.subheader("Repayment label distribution")
    target = assets["target_counts"].copy()
    fig = px.pie(
        target, names="Repayment outcome", values="Customers", hole=.48,
        title="Observed outcomes in the full cleaned dataset",
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Selected model")
    selected = assets["best_params"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Model", "Hist Gradient Boosting")
    m2.metric("Log Loss", f"{assets['validation_log_loss']:.3f}")
    m3.metric("PR-AUC", f"{assets['validation_pr_auc']:.3f}")
    m4.metric("F1 — repaid class", f"{metrics['f1_repaid']:.3f}")
    st.caption(
        f"Selected tuning values: max_iter={selected['max_iter']}, learning_rate={selected['learning_rate']}, "
        f"max_leaf_nodes={selected['max_leaf_nodes']}, l2_regularization={selected['l2_regularization']}. "
        "Validation results are based on a 20% holdout from a stratified 25,000-row sample."
    )
    st.info(
        f"Class imbalance matters: {pct(default_rate)} of all records are non-repayments. "
        f"At the default 0.50 threshold, validation recall for the non-repayment class is {pct(metrics['recall_default'])}. "
        "Accuracy alone would hide some missed defaults."
    )

elif page == "Customer Behaviour":
    st.subheader("Repayment behaviour patterns")
    st.caption("Exploratory rates below use all cleaned rows, not only the model training sample.")
    left, right = st.columns(2)

    recharge = assets["repayment_by_recharge"].copy()
    recharge["recharge_activity_category"] = recharge["recharge_activity_category"].astype(str)
    recharge["Repayment rate (%)"] = recharge["repayment_rate"] * 100
    with left:
        fig = px.bar(
            recharge, x="recharge_activity_category", y="Repayment rate (%)",
            hover_data=["customers"], text=recharge["Repayment rate (%)"].map(lambda v: f"{v:.1f}%"),
            title="Repayment rate by recharge activity",
            labels={"recharge_activity_category": "Recharge activity in last 30 days"},
        )
        fig.update_yaxes(range=[0, 100])
        st.plotly_chart(fig, use_container_width=True)

    tenure = assets["repayment_by_tenure"].copy()
    tenure["aon_category"] = tenure["aon_category"].astype(str)
    tenure["Repayment rate (%)"] = tenure["repayment_rate"] * 100
    with right:
        fig = px.bar(
            tenure, x="aon_category", y="Repayment rate (%)", hover_data=["customers"],
            title="Repayment rate by customer tenure",
            labels={"aon_category": "Age on cellular network"},
        )
        fig.update_yaxes(range=[0, 100])
        st.plotly_chart(fig, use_container_width=True)

    loans = assets["repayment_by_loan_activity"].copy()
    loans["loan_activity_category"] = loans["loan_activity_category"].astype(str)
    loans["Repayment rate (%)"] = loans["repayment_rate"] * 100
    fig = px.bar(
        loans, x="loan_activity_category", y="Repayment rate (%)", hover_data=["customers"],
        title="Repayment rate by loan activity",
        labels={"loan_activity_category": "Loan activity in last 30 days"},
    )
    fig.update_yaxes(range=[0, 100])
    st.plotly_chart(fig, use_container_width=True)

    months = assets["month_summary"].dropna().copy()
    months["Month"] = months["transaction_month"].astype(int).astype(str)
    months["Repayment rate (%)"] = months["repayment_rate"] * 100
    fig = px.line(
        months, x="Month", y="Repayment rate (%)", markers=True,
        title="Repayment rate by transaction month",
    )
    fig.update_yaxes(range=[0, 100])
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Average behaviour by observed repayment outcome")
    avg = assets["class_averages"].copy()
    avg["Outcome"] = avg["label"].map({0: "Not repaid within 5 days", 1: "Repaid within 5 days"})
    feature = st.selectbox(
        "Choose a behaviour metric",
        ["cnt_ma_rech30", "cnt_ma_rech90", "cnt_loans30", "cnt_loans90", "daily_decr30", "daily_decr90", "payback30", "payback90", "aon"],
        format_func=lambda x: x.replace("_", " ").title(),
    )
    fig = px.bar(avg, x="Outcome", y=feature, color="Outcome", title=f"Average {feature.replace('_', ' ')} by outcome")
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Explore a sample of the cleaned records"):
        st.dataframe(assets["eda_sample"].head(250), use_container_width=True, hide_index=True)

elif page == "Model Performance":
    st.subheader("Classifier comparison")
    st.caption("All classifiers are evaluated on the same stratified validation split from the 25,000-row modelling sample.")
    comparison = assets["comparison"].copy()
    st.dataframe(
        comparison.style.format({
            "Log Loss": "{:.4f}", "ROC-AUC": "{:.4f}", "PR-AUC": "{:.4f}",
            "Precision (repaid)": "{:.3f}", "Recall (repaid)": "{:.3f}",
            "Recall (default)": "{:.3f}", "F1 (repaid)": "{:.3f}", "Balanced Accuracy": "{:.3f}",
        }),
        use_container_width=True, hide_index=True,
    )
    fig = px.bar(
        comparison.sort_values("Log Loss", ascending=False), x="Log Loss", y="Model", orientation="h",
        title="Model comparison by Log Loss (lower is better)",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Hist Gradient Boosting tuning")
    st.dataframe(
        assets["tuning"].style.format({
            "learning_rate": "{:.2f}", "l2_regularization": "{:.1f}", "Log Loss": "{:.4f}",
            "ROC-AUC": "{:.4f}", "PR-AUC": "{:.4f}", "Precision (repaid)": "{:.3f}",
            "Recall (repaid)": "{:.3f}", "Recall (default)": "{:.3f}",
            "F1 (repaid)": "{:.3f}", "Balanced Accuracy": "{:.3f}",
        }),
        use_container_width=True, hide_index=True,
    )

    st.subheader("Threshold and classification trade-off")
    threshold = st.slider("Classify as repaid when predicted probability is at least", 0.10, 0.90, 0.50, 0.05)
    validation = assets["validation"]
    tm = calculate_threshold_metrics(validation["Actual label"], validation["Probability repaid"].to_numpy(), threshold)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Recall — repaid", pct(tm["recall_repaid"]))
    k2.metric("Recall — default", pct(tm["recall_default"]))
    k3.metric("Precision — repaid", pct(tm["precision_repaid"]))
    k4.metric("Balanced accuracy", pct(tm["balanced_accuracy"]))

    cm = np.array([[tm["tn"], tm["fp"]], [tm["fn"], tm["tp"]]])
    fig = go.Figure(data=go.Heatmap(
        z=cm, x=["Predicted not repaid", "Predicted repaid"],
        y=["Actual not repaid", "Actual repaid"],
        text=cm, texttemplate="%{text}", colorscale="Blues", showscale=False,
    ))
    fig.update_layout(title="Validation confusion matrix", xaxis_title="Predicted class", yaxis_title="Actual class")
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            px.line(assets["roc_curve"], x="False Positive Rate", y="True Positive Rate", title="ROC curve"),
            use_container_width=True,
        )
    with right:
        st.plotly_chart(
            px.line(assets["pr_curve"], x="Recall", y="Precision", title="Precision–recall curve"),
            use_container_width=True,
        )

    st.subheader("Feature importance from the Extra Trees comparator")
    st.caption("This is the Extra Trees model's impurity-based importance, not importance extracted from the selected Hist Gradient Boosting model.")
    top = assets["extra_trees_importance"].head(18).sort_values("Importance")
    fig = px.bar(top, x="Importance", y="Feature", orientation="h", title="Top 18 Extra Trees features")
    st.plotly_chart(fig, use_container_width=True)

    st.warning(
        "The same holdout split is reused for model comparison and hyperparameter selection. "
        "The winning score may therefore be optimistic. A final assessment should use nested cross-validation "
        "or a separate untouched time-based test set."
    )

elif page == "Repayment Simulator":
    st.subheader("Estimate repayment probability for a customer profile")
    st.write(
        "Enter the customer's recent transaction behaviour. Fields not exposed below are filled with typical values "
        "from the dataset, so this is a demonstration input rather than a complete underwriting assessment."
    )
    defaults = assets["default_raw_row"].iloc[0]
    with st.form("repayment_simulator"):
        left, middle, right = st.columns(3)
        overrides = {}
        number_fields = [
            ("aon", "Customer tenure on network (days)", "int"),
            ("daily_decr30", "Average daily spend — last 30 days", "float"),
            ("daily_decr90", "Average daily spend — last 90 days", "float"),
            ("rental30", "Average main-account balance — 30 days", "float"),
            ("rental90", "Average main-account balance — 90 days", "float"),
            ("last_rech_date_ma", "Days since last main-account recharge", "float"),
            ("last_rech_amt_ma", "Last main-account recharge amount", "float"),
            ("cnt_ma_rech30", "Main-account recharges — 30 days", "int"),
            ("cnt_ma_rech90", "Main-account recharges — 90 days", "int"),
            ("sumamnt_ma_rech30", "Total main-account recharge — 30 days", "float"),
            ("sumamnt_ma_rech90", "Total main-account recharge — 90 days", "float"),
            ("cnt_loans30", "Loans taken — 30 days", "int"),
            ("amnt_loans30", "Total loan amount — 30 days", "float"),
            ("cnt_loans90", "Loans taken — 90 days", "int"),
            ("amnt_loans90", "Total loan amount — 90 days", "float"),
            ("payback30", "Average payback time — 30 days", "float"),
            ("payback90", "Average payback time — 90 days", "float"),
        ]
        col_groups = [number_fields[:6], number_fields[6:12], number_fields[12:]]
        for container, group in zip([left, middle, right], col_groups):
            with container:
                for key, label, kind in group:
                    default = defaults.get(key, 0)
                    if pd.isna(default):
                        default = 0
                    value = float(default)
                    if kind == "int":
                        overrides[key] = st.number_input(label, min_value=0, value=max(0, int(round(value))), step=1, key=f"sim_{key}")
                    else:
                        overrides[key] = st.number_input(label, min_value=0.0, value=max(0.0, value), step=1.0, format="%.2f", key=f"sim_{key}")
        base_date = pd.to_datetime(defaults.get("pdate"), errors="coerce")
        default_date = base_date.date() if not pd.isna(base_date) else date(2016, 7, 1)
        transaction_date = st.date_input("Transaction date", value=default_date, key="sim_transaction_date")
        threshold = st.slider("Repayment classification threshold", 0.10, 0.90, 0.50, 0.05, key="sim_threshold")
        submitted = st.form_submit_button("Estimate repayment probability", type="primary")

    if submitted:
        overrides["pdate"] = pd.Timestamp(transaction_date)
        customer = make_customer_row(defaults.to_frame().T, overrides, assets["model_feature_columns"])
        probability = float(assets["best_model"].predict_proba(customer)[0, 1])
        predicted_repaid = probability >= threshold
        st.divider()
        c1, c2 = st.columns([1, 1.25])
        with c1:
            st.metric("Estimated probability of repayment within 5 days", pct(probability))
            st.progress(min(max(probability, 0.0), 1.0))
        with c2:
            if predicted_repaid:
                st.success("Model prediction at this threshold: likely to repay within 5 days.")
            else:
                st.warning("Model prediction at this threshold: likely not to repay within 5 days.")
            st.caption(f"Classification threshold: {threshold:.2f}. Changing the threshold can change the class prediction.")
        st.info("This output is a model estimate based on historical data. It is not a lending decision or a guarantee of repayment.")

elif page == "Data Quality":
    st.subheader("Dataset and preprocessing checks")
    a, b, c, d = st.columns(4)
    a.metric("Rows in source file", f"{info['initial_rows']:,}")
    b.metric("Rows after duplicate cleanup", f"{info['clean_rows']:,}")
    c.metric("Columns after structural cleanup", f"{info['clean_columns']:,}")
    d.metric("Missing cells after load", f"{info['missing_after']:,}")

    dup_a, dup_b = st.columns(2)
    dup_a.metric("Duplicates in raw export", f"{info['duplicates_in_source']:,}")
    dup_b.metric("Duplicates after dropping export index", f"{info['duplicates_after_structural_cleanup']:,}")

    st.write("**Structural handling**")
    st.markdown(
        "- Removed the exported row-index column (Unnamed: 0).\n"
        "- Dropped msisdn from model inputs because it is a customer identifier.\n"
        "- Removed pcircle because it contains a single value in this dataset.\n"
        "- Converted pdate into month, day, weekday and weekend indicators.\n"
        "- Removed duplicate rows after dropping the exported index column."
    )

    st.write("**Missing values**")
    if len(assets["missing_counts"]):
        missing = assets["missing_counts"].rename("Missing cells").reset_index().rename(columns={"index": "Column"})
        st.dataframe(missing, use_container_width=True, hide_index=True)
    else:
        st.success("No missing values were found in the raw CSV during this run.")
    st.caption("Any missing values that occur in another copy of the source data are imputed inside the model pipeline after the train/validation split.")

    st.write("**Target balance**")
    st.dataframe(assets["target_counts"], use_container_width=True, hide_index=True)
    st.write("**Modeling scope**")
    st.markdown(
        f"- Full cleaned dataset used for descriptive summaries: **{info['clean_rows']:,}** rows.\n"
        f"- Deterministic stratified sample used for model fitting: **{assets['sample_size']:,}** rows.\n"
        f"- Model training split: **{assets['train_size']:,}** rows; validation split: **{assets['validation_size']:,}** rows.\n"
        "- The 30-day window is contained within the 90-day window. The derived total-frequency features now use the 90-day counts directly instead of adding overlapping windows."
    )
    st.warning(
        "The data covers June–August 2016 and is not current customer activity. Model results should be independently "
        "validated on newer, time-separated records before operational use. The current tuning and model comparison "
        "reuse one validation split, so the reported winning score may be optimistic."
    )

st.divider()
st.caption("Microcredit repayment prediction · Historical telecom transaction data · Decision-support demonstration only")
