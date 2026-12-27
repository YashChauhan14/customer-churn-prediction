import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

st.set_page_config(page_title="Customer Churn Predictor", layout="wide")


@st.cache_data
def generate_churn_data(n_samples=1500, seed=42):
    """Generates realistic subscription customer data with clear churn drivers."""
    rng = np.random.default_rng(seed)

    tenure = rng.integers(1, 72, size=n_samples)
    monthly_charges = rng.uniform(25, 115, size=n_samples).round(2)
    contract = rng.choice(
        ["Month-to-Month", "One Year", "Two Year"],
        size=n_samples, p=[0.55, 0.25, 0.20]
    )
    tech_support = rng.choice(["Yes", "No"], size=n_samples, p=[0.35, 0.65])
    internet = rng.choice(["Fiber Optic", "DSL", "None"], size=n_samples, p=[0.45, 0.35, 0.20])
    payment = rng.choice(
        ["Electronic Check", "Credit Card", "Bank Auto-Pay"],
        size=n_samples, p=[0.40, 0.30, 0.30]
    )
    support_tickets = rng.poisson(lam=1.8, size=n_samples)

    # Realistic log-odds formula for churn
    logit = (
        -1.2
        - 0.035 * tenure
        + 0.022 * monthly_charges
        + 1.15 * (contract == "Month-to-Month")
        - 0.90 * (contract == "Two Year")
        + 0.65 * (tech_support == "No")
        + 0.55 * (internet == "Fiber Optic")
        + 0.45 * (payment == "Electronic Check")
        + 0.32 * support_tickets
        + rng.normal(0, 0.5, size=n_samples)
    )
    prob = 1 / (1 + np.exp(-logit))
    churn = (rng.random(n_samples) < prob).astype(int)

    return pd.DataFrame({
        "TenureMonths": tenure,
        "MonthlyCharges": monthly_charges,
        "ContractType": contract,
        "TechSupport": tech_support,
        "InternetService": internet,
        "PaymentMethod": payment,
        "SupportTickets": support_tickets,
        "Churn": churn
    })


@st.cache_resource
def train_and_evaluate(df):
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    num_cols = ["TenureMonths", "MonthlyCharges", "SupportTickets"]
    cat_cols = ["ContractType", "TechSupport", "InternetService", "PaymentMethod"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=120, random_state=42)
    }

    trained_pipelines = {}
    metrics_list = []

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", clf)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        trained_pipelines[name] = {
            "pipeline": pipe,
            "cm": confusion_matrix(y_test, y_pred)
        }
        metrics_list.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 3),
            "Precision": round(precision_score(y_test, y_pred), 3),
            "Recall": round(recall_score(y_test, y_pred), 3),
            "F1-Score": round(f1_score(y_test, y_pred), 3),
            "ROC-AUC": round(roc_auc_score(y_test, y_prob), 3)
        })

    metrics_df = pd.DataFrame(metrics_list).sort_values(by="ROC-AUC", ascending=False)
    best_model_name = metrics_df.iloc[0]["Model"]
    return trained_pipelines, metrics_df, best_model_name


# --- App Layout ---
st.title("Customer Churn Prediction System")
st.caption("End-to-End Supervised ML Pipeline | Model Benchmarking & Real-Time Risk Scoring")

df = generate_churn_data()
trained_pipelines, metrics_df, best_model_name = train_and_evaluate(df)

# Top KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Customers", f"{len(df):,}")
k2.metric("Overall Churn Rate", f"{df['Churn'].mean() * 100:.1f}%")
k3.metric("Top Model", best_model_name)
k4.metric("Best ROC-AUC", f"{metrics_df.iloc[0]['ROC-AUC']:.3f}")

tab1, tab2, tab3 = st.tabs([
    "Live Churn Predictor",
    "Model Benchmarking",
    "Feature Importance & Data"
])

# --- TAB 1: LIVE PREDICTOR ---
with tab1:
    st.subheader("Predict Individual Customer Churn Risk")
    selected_model = st.selectbox(
        "Choose Model for Prediction",
        list(trained_pipelines.keys()),
        index=list(trained_pipelines.keys()).index(best_model_name)
    )

    with st.form("churn_form"):
        c1, c2, c3 = st.columns(3)
        tenure = c1.slider("Tenure (Months)", 1, 72, 12)
        monthly = c2.slider("Monthly Charges ($)", 25.0, 115.0, 75.0, 1.0)
        tickets = c3.slider("Support Tickets (Last 6 Months)", 0, 8, 2)

        c4, c5, c6, c7 = st.columns(4)
        contract = c4.selectbox("Contract Type", ["Month-to-Month", "One Year", "Two Year"])
        tech = c5.selectbox("Tech Support", ["No", "Yes"])
        internet = c6.selectbox("Internet Service", ["Fiber Optic", "DSL", "None"])
        payment = c7.selectbox("Payment Method", ["Electronic Check", "Credit Card", "Bank Auto-Pay"])

        submitted = st.form_submit_button("Predict Churn Risk", type="primary")

    if submitted:
        input_df = pd.DataFrame([{
            "TenureMonths": tenure,
            "MonthlyCharges": monthly,
            "ContractType": contract,
            "TechSupport": tech,
            "InternetService": internet,
            "PaymentMethod": payment,
            "SupportTickets": tickets
        }])

        pipe = trained_pipelines[selected_model]["pipeline"]
        churn_prob = pipe.predict_proba(input_df)[0][1]

        st.divider()
        r1, r2 = st.columns([1, 2])
        r1.metric("Churn Probability", f"{churn_prob * 100:.1f}%")

        if churn_prob >= 0.60:
            r2.error("**High Churn Risk:** Prioritize retention outreach (e.g., offer annual contract discount or free tech support).")
        elif churn_prob >= 0.35:
            r2.warning("**Medium Churn Risk:** Monitor engagement and resolve open support tickets proactively.")
        else:
            r2.success("**Low Churn Risk:** Customer shows strong retention signals.")

# --- TAB 2: MODEL BENCHMARKING ---
with tab2:
    st.subheader("Classifier Comparison (80/20 Stratified Split)")
    st.dataframe(metrics_df, width="stretch", hide_index=True)

    st.subheader("Confusion Matrix")
    cm_model = st.selectbox("Inspect Confusion Matrix for:", list(trained_pipelines.keys()))
    cm = trained_pipelines[cm_model]["cm"]

    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Stay", "Predicted Churn"])
    ax.set_yticklabels(["Actual Stay", "Actual Churn"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=12)
    ax.set_title(f"{cm_model} — Confusion Matrix")
    st.pyplot(fig)

# --- TAB 3: FEATURE IMPORTANCE & DATA ---
with tab3:
    st.subheader("Top Churn Drivers (Random Forest Feature Importance)")
    rf_pipe = trained_pipelines["Random Forest"]["pipeline"]
    feature_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    importances = rf_pipe.named_steps["model"].feature_importances_

    imp_df = pd.DataFrame({
        "Feature": [f.replace("num__", "").replace("cat__", "") for f in feature_names],
        "Importance": importances
    }).sort_values(by="Importance", ascending=True).tail(10)

    fig2, ax2 = plt.subplots(figsize=(7, 4))
    ax2.barh(imp_df["Feature"], imp_df["Importance"], color="#2E86AB")
    ax2.set_xlabel("Importance Score")
    st.pyplot(fig2)

    st.subheader("Dataset Preview")
    st.dataframe(df.head(50), width="stretch", hide_index=True)
