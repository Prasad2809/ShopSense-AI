
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    MODEL_PATH,
    METADATA_PATH,
    FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)
from src.data import load_data


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="ShopSense AI | Intelligence Centre",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ---------------------------------------------------------
# CUSTOM DESIGN SYSTEM
# ---------------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, rgba(99, 60, 190, 0.16), transparent 35%),
        radial-gradient(ellipse at 90% 10%, rgba(26, 133, 190, 0.12), transparent 30%),
        #080d19;
    color: #edf2ff;
}

[data-testid="stHeader"] {
    background: rgba(8, 13, 25, 0.8);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #10182b, #0b1120);
    border-right: 1px solid rgba(255,255,255,0.08);
}

[data-testid="stSidebar"] * {
    color: #e5eaff;
}

h1, h2, h3 {
    color: #f5f7ff !important;
    letter-spacing: -0.6px;
}

p, label, .stMarkdown {
    color: #c2cce0;
}

.hero {
    padding: 28px 30px;
    border-radius: 22px;
    background: linear-gradient(115deg, #171d3b 0%, #29215a 52%, #153b60 100%);
    border: 1px solid rgba(255,255,255,0.12);
    margin-bottom: 22px;
    box-shadow: 0 14px 45px rgba(0,0,0,0.25);
}

.hero h1 {
    font-size: 36px;
    font-weight: 800;
    margin: 0;
}

.hero p {
    color: #d1d9f5;
    margin-top: 8px;
    font-size: 15px;
}

.eyebrow {
    color: #a99aff;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.kpi {
    padding: 19px;
    min-height: 126px;
    border-radius: 17px;
    background: linear-gradient(145deg, #17233b, #111a2c);
    border: 1px solid rgba(155,170,220,0.16);
    box-shadow: 0 8px 25px rgba(0,0,0,0.16);
}

.kpi-label {
    color: #aab8d4;
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.kpi-value {
    color: #ffffff;
    font-size: 29px;
    font-weight: 800;
    margin-top: 12px;
}

.kpi-note {
    color: #91a4c7;
    font-size: 11px;
    margin-top: 5px;
}

.section-label {
    color: #a99aff;
    font-size: 11px;
    letter-spacing: 1.7px;
    font-weight: 800;
    text-transform: uppercase;
    margin-bottom: 4px;
}

div[data-testid="stMetric"] {
    background: #141f33;
    border: 1px solid rgba(155,170,220,0.14);
    padding: 15px;
    border-radius: 14px;
}

div[data-testid="stMetricValue"] {
    color: #ffffff;
}

.stButton button, .stFormSubmitButton button {
    border-radius: 10px;
    font-weight: 700;
}

div[data-testid="stTabs"] button {
    font-weight: 700;
}

div[data-testid="stDataFrame"] {
    border: 1px solid rgba(155,170,220,0.14);
    border-radius: 12px;
}

div[data-testid="stPlotlyChart"] {
    background: rgba(17,26,44,0.45);
    padding: 8px;
    border: 1px solid rgba(155,170,220,0.10);
    border-radius: 15px;
}

.small-muted {
    color: #8fa0bd;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# DATA AND MODEL LOADING
# ---------------------------------------------------------

@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_data():
    return load_data()


def load_metrics():
    if METADATA_PATH.exists():
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return {}


def style_chart(fig, height=370):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color="#dce5f7"),
        title_font=dict(size=17, color="#ffffff"),
        margin=dict(l=15, r=15, t=55, b=15),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            y=-0.2,
        ),
    )
    fig.update_xaxes(gridcolor="rgba(180,195,225,0.10)")
    fig.update_yaxes(gridcolor="rgba(180,195,225,0.10)")
    return fig


def kpi_card(label, value, note):
    st.markdown(
        f"""
        <div class="kpi">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def safe_rate(frame):
    if len(frame) == 0:
        return 0
    return float(frame["Converted"].mean())


# ---------------------------------------------------------
# CHECK REQUIRED FILES
# ---------------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="eyebrow">AI POWERED COMMERCE INTELLIGENCE</div>
    <h1>🛍️ ShopSense AI</h1>
    <p>Understand customer behaviour. Predict purchase intent.
    Turn browsing data into actionable business insights.</p>
</div>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run `python -m src.train` first.")
    st.stop()

try:
    artifact = load_artifact()
    pipeline = artifact["pipeline"]
    threshold = float(artifact["threshold"])
    df = get_data().copy()
    metrics = load_metrics()
except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.stop()

if "Converted" not in df.columns:
    st.error("Dataset must contain a Converted target column.")
    st.stop()

# Ensure target is numeric for analytics
df["Converted"] = pd.to_numeric(df["Converted"], errors="coerce")
df = df.dropna(subset=["Converted"])
df["Converted"] = df["Converted"].astype(int)


# ---------------------------------------------------------
# SIDEBAR FILTERS
# ---------------------------------------------------------

st.sidebar.markdown("## 🎛️ Control Centre")
st.sidebar.caption("Filter the analytics dashboard")

filtered_df = df.copy()

if "Month" in df.columns:
    month_options = sorted(df["Month"].dropna().unique().tolist(), key=str)
    selected_months = st.sidebar.multiselect(
        "📅 Select months",
        month_options,
        default=month_options,
    )
    filtered_df = filtered_df[filtered_df["Month"].isin(selected_months)]

if "VisitorType" in df.columns:
    visitor_options = sorted(df["VisitorType"].dropna().unique().tolist(), key=str)
    selected_visitors = st.sidebar.multiselect(
        "👥 Visitor type",
        visitor_options,
        default=visitor_options,
    )
    filtered_df = filtered_df[filtered_df["VisitorType"].isin(selected_visitors)]

if "Weekend" in df.columns:
    weekend_options = df["Weekend"].dropna().unique().tolist()
    selected_weekend = st.sidebar.multiselect(
        "🗓️ Visit timing",
        weekend_options,
        default=weekend_options,
        format_func=lambda x: "Weekend" if bool(x) else "Weekday",
    )
    filtered_df = filtered_df[filtered_df["Weekend"].isin(selected_weekend)]

st.sidebar.divider()
st.sidebar.markdown("### 📌 Project status")
st.sidebar.success("Dataset loaded")
st.sidebar.success("Model loaded")
st.sidebar.caption(f"Decision threshold: {threshold:.3f}")
st.sidebar.caption("ShopSense AI · ML Analytics Platform")


# ---------------------------------------------------------
# TOP LEVEL NAVIGATION
# ---------------------------------------------------------

tabs = st.tabs([
    "🏠 Overview",
    "🔮 Live Prediction",
    "👥 Customer Insights",
    "📊 Model Performance",
    "🧠 Explainable AI",
    "📁 Data Explorer",
    "ℹ️ Project Info",
])


# =========================================================
# 1. OVERVIEW
# =========================================================

with tabs[0]:

    st.markdown('<div class="section-label">BUSINESS INTELLIGENCE</div>', unsafe_allow_html=True)
    st.subheader("Your commerce performance at a glance")

    total_sessions = len(filtered_df)
    purchase_sessions = int(filtered_df["Converted"].sum())
    conversion_rate = safe_rate(filtered_df)

    avg_page_value = (
        float(filtered_df["PageValues"].mean())
        if "PageValues" in filtered_df.columns and total_sessions
        else 0
    )

    returning_share = (
        float((filtered_df["VisitorType"] == "Returning_Visitor").mean() * 100)
        if "VisitorType" in filtered_df.columns and total_sessions
        else 0
    )

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        kpi_card("Total sessions", f"{total_sessions:,}", "Sessions in selected filters")

    with k2:
        kpi_card("Purchase sessions", f"{purchase_sessions:,}", "Sessions ending in a purchase")

    with k3:
        kpi_card("Conversion rate", f"{conversion_rate:.1%}", "Purchase sessions / total sessions")

    with k4:
        kpi_card("Avg. page value", f"{avg_page_value:.2f}", "Average PageValues")

    st.write("")

    left, right = st.columns([1.6, 1])

    with left:
        if "Month" in filtered_df.columns:
            monthly = (
                filtered_df.groupby("Month", observed=True)["Converted"]
                .agg(["mean", "count"])
                .reset_index()
            )
            monthly["Conversion rate"] = monthly["mean"] * 100

            fig = px.line(
                monthly,
                x="Month",
                y="Conversion rate",
                markers=True,
                title="📈 Monthly purchase conversion trend",
                hover_data={"count": True, "Conversion rate": ":.2f"},
            )
            fig.update_traces(
                line=dict(width=3, color="#9b8cff"),
                marker=dict(size=9, color="#48d6d2"),
                fill="tozeroy",
                fillcolor="rgba(155,140,255,0.10)",
            )
            st.plotly_chart(style_chart(fig), use_container_width=True)

    with right:
        outcome_counts = (
            filtered_df["Converted"]
            .map({0: "No purchase", 1: "Purchase"})
            .value_counts()
            .reset_index()
        )
        outcome_counts.columns = ["Outcome", "Sessions"]

        fig = px.pie(
            outcome_counts,
            names="Outcome",
            values="Sessions",
            hole=0.68,
            title="🎯 Purchase distribution",
            color="Outcome",
            color_discrete_map={
                "Purchase": "#45d6bd",
                "No purchase": "#7869dc",
            },
        )
        fig.update_traces(textinfo="percent+label")
        st.plotly_chart(style_chart(fig), use_container_width=True)

    left, right = st.columns(2)

    with left:
        if "VisitorType" in filtered_df.columns:
            visitor_data = (
                filtered_df.groupby("VisitorType", observed=True)["Converted"]
                .mean()
                .mul(100)
                .reset_index(name="Conversion rate")
                .sort_values("Conversion rate", ascending=False)
            )

            fig = px.bar(
                visitor_data,
                x="VisitorType",
                y="Conversion rate",
                color="Conversion rate",
                color_continuous_scale="Purples",
                title="👥 Conversion by visitor segment",
                text_auto=".1f",
            )
            st.plotly_chart(style_chart(fig), use_container_width=True)

    with right:
        if "Weekend" in filtered_df.columns:
            weekend_data = (
                filtered_df.groupby("Weekend", observed=True)["Converted"]
                .mean()
                .mul(100)
                .reset_index(name="Conversion rate")
            )
            weekend_data["Visit day"] = weekend_data["Weekend"].map(
                {True: "Weekend", False: "Weekday"}
            )

            fig = px.bar(
                weekend_data,
                x="Visit day",
                y="Conversion rate",
                color="Visit day",
                color_discrete_sequence=["#43c7c1", "#9b8cff"],
                title="🗓️ Weekday vs weekend conversion",
                text_auto=".1f",
            )
            st.plotly_chart(style_chart(fig), use_container_width=True)

    st.caption(
        "All overview charts respond to the sidebar filters. "
        "Conversion rate is calculated from the selected dataset."
    )


# =========================================================
# 2. LIVE PREDICTION
# =========================================================

with tabs[1]:

    st.markdown('<div class="section-label">PREDICTIVE INTELLIGENCE</div>', unsafe_allow_html=True)
    st.subheader("Purchase intent simulator")
    st.write("Enter browsing-session characteristics to estimate purchase likelihood.")

    with st.form("prediction_form"):

        values = {}

        st.markdown("#### 🧭 Session behaviour")

        cols = st.columns(2)

        for i, feature in enumerate(FEATURES):
            with cols[i % 2]:

                if feature in CATEGORICAL_FEATURES:
                    options = sorted(
                        df[feature].dropna().unique().tolist(),
                        key=str,
                    )

                    values[feature] = st.selectbox(
                        feature,
                        options,
                        key=f"prediction_{feature}",
                    )

                else:
                    lo = float(df[feature].min())
                    hi = float(df[feature].max())
                    default = float(df[feature].median())

                    if lo == hi:
                        values[feature] = st.number_input(
                            feature,
                            value=default,
                            key=f"prediction_{feature}",
                        )
                    else:
                        values[feature] = st.number_input(
                            feature,
                            min_value=lo,
                            max_value=hi,
                            value=default,
                            key=f"prediction_{feature}",
                        )

        submitted = st.form_submit_button(
            "✨ Analyse purchase intent",
            type="primary",
            use_container_width=True,
        )

    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []

    if submitted:

        row = pd.DataFrame([values], columns=FEATURES)

        try:
            probability = float(pipeline.predict_proba(row)[0, 1])
            label = int(probability >= threshold)

            st.session_state.prediction_history.insert(
                0,
                {
                    "Purchase probability": probability,
                    "Prediction": "Purchase" if label else "No purchase",
                    "Threshold": threshold,
                },
            )

            st.session_state.prediction_history = (
                st.session_state.prediction_history[:20]
            )

            st.divider()
            st.markdown("### 🎯 Prediction result")

            result_left, result_right = st.columns([1, 1])

            with result_left:

                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=probability * 100,
                        number={"suffix": "%", "font": {"size": 38}},
                        title={"text": "Estimated purchase probability"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#9b8cff"},
                            "bgcolor": "#18243a",
                            "borderwidth": 0,
                            "steps": [
                                {"range": [0, 40], "color": "#25334c"},
                                {"range": [40, 70], "color": "#443b72"},
                                {"range": [70, 100], "color": "#245b65"},
                            ],
                            "threshold": {
                                "line": {"color": "#ffffff", "width": 4},
                                "thickness": 0.8,
                                "value": threshold * 100,
                            },
                        },
                    )
                )

                st.plotly_chart(
                    style_chart(gauge, height=300),
                    use_container_width=True,
                )

            with result_right:

                if label:
                    st.success("🟢 Model predicts a purchase")
                else:
                    st.warning("🟠 Model predicts no purchase")

                st.metric("Purchase probability", f"{probability:.1%}")
                st.metric("Decision threshold", f"{threshold:.1%}")
                st.progress(probability)

                st.caption(
                    "The gauge displays estimated probability. "
                    "The threshold determines the predicted class."
                )

            with st.expander("🔍 View submitted session details"):
                st.dataframe(row, use_container_width=True)

        except Exception as error:
            st.error(f"Prediction failed: {error}")

    if st.session_state.get("prediction_history"):

        st.divider()
        st.markdown("### 🕘 Recent prediction history")

        history = pd.DataFrame(st.session_state.prediction_history)
        st.dataframe(history, use_container_width=True)

        if st.button("Clear prediction history"):
            st.session_state.prediction_history = []
            st.rerun()


# =========================================================
# 3. CUSTOMER INSIGHTS
# =========================================================

with tabs[2]:

    st.markdown('<div class="section-label">CUSTOMER BEHAVIOUR ANALYTICS</div>', unsafe_allow_html=True)
    st.subheader("Discover what influences purchase behaviour")

    if len(filtered_df) == 0:
        st.warning("No sessions match the selected filters.")
    else:

        numeric_chart_options = [
            c for c in [
                "ProductRelated_Duration",
                "Administrative_Duration",
                "Informational_Duration",
                "BounceRates",
                "ExitRates",
                "PageValues",
                "ProductRelated",
            ]
            if c in filtered_df.columns
        ]

        c1, c2 = st.columns(2)

        with c1:
            if "VisitorType" in filtered_df.columns:
                fig = px.histogram(
                    filtered_df,
                    x="VisitorType",
                    color="Converted",
                    barmode="group",
                    title="Visitor type vs purchase outcome",
                    color_discrete_sequence=["#8374e8", "#44cfbd"],
                )
                st.plotly_chart(style_chart(fig), use_container_width=True)

        with c2:
            if "Month" in filtered_df.columns:
                fig = px.box(
                    filtered_df,
                    x="Month",
                    y="ProductRelated_Duration",
                    color="Month",
                    title="Product browsing duration by month",
                ) if "ProductRelated_Duration" in filtered_df.columns else None

                if fig:
                    st.plotly_chart(style_chart(fig), use_container_width=True)

        st.markdown("### 🔬 Explore relationships")

        if len(numeric_chart_options) >= 2:

            x_feature = st.selectbox(
                "Horizontal axis",
                numeric_chart_options,
                index=0,
            )

            y_feature = st.selectbox(
                "Vertical axis",
                numeric_chart_options,
                index=min(1, len(numeric_chart_options) - 1),
            )

            sample_size = min(2500, len(filtered_df))
            scatter_data = filtered_df.sample(
                sample_size,
                random_state=42,
            )

            fig = px.scatter(
                scatter_data,
                x=x_feature,
                y=y_feature,
                color="Converted",
                size="PageValues" if "PageValues" in scatter_data.columns else None,
                hover_data=[
                    c for c in ["VisitorType", "Month", "Weekend"]
                    if c in scatter_data.columns
                ],
                opacity=0.7,
                title=f"{x_feature} vs {y_feature}",
                color_discrete_sequence=["#8b7bf0", "#42d6c4"],
            )

            st.plotly_chart(style_chart(fig, height=460), use_container_width=True)

        if numeric_chart_options:

            heatmap_features = st.multiselect(
                "Choose features for correlation heatmap",
                numeric_chart_options,
                default=numeric_chart_options[:min(6, len(numeric_chart_options))],
            )

            if len(heatmap_features) >= 2:
                corr = filtered_df[heatmap_features].corr()

                fig = px.imshow(
                    corr,
                    text_auto=".2f",
                    color_continuous_scale="Purples",
                    zmin=-1,
                    zmax=1,
                    title="🔥 Feature correlation heatmap",
                )

                st.plotly_chart(style_chart(fig), use_container_width=True)


# =========================================================
# 4. MODEL PERFORMANCE
# =========================================================

with tabs[3]:

    st.markdown('<div class="section-label">MODEL EVALUATION CENTRE</div>', unsafe_allow_html=True)
    st.subheader("How well does the model perform?")

    if metrics:

        metric_names = ["pr_auc", "roc_auc", "precision", "recall", "f1", "accuracy"]
        available_metrics = [
            key for key in metric_names
            if metrics.get(key) is not None
        ]

        cols = st.columns(min(4, max(1, len(available_metrics))))

        for i, key in enumerate(available_metrics):
            with cols[i % len(cols)]:
                st.metric(
                    key.replace("_", " ").upper(),
                    f"{float(metrics[key]):.3f}",
                )

        st.caption(
            "Metrics are taken from the saved held-out test evaluation, "
            "not recalculated from the dashboard filters."
        )

        st.divider()

        confusion = metrics.get("confusion_matrix")

        if confusion is not None:

            cm = pd.DataFrame(
                confusion,
                index=["Actual: No purchase", "Actual: Purchase"],
                columns=["Predicted: No purchase", "Predicted: Purchase"],
            )

            fig = px.imshow(
                cm,
                text_auto=True,
                color_continuous_scale="Purples",
                title="Confusion matrix",
                aspect="auto",
            )

            st.plotly_chart(style_chart(fig, height=380), use_container_width=True)

        else:
            st.info("Confusion matrix is not available in the saved metrics.")

    else:
        st.warning("Model metrics file not found. Run training first.")

    st.divider()
    st.markdown("### 🏆 Compare candidate models")

    comparison_path = REPORTS_DIR / "model_comparison.csv"

    if comparison_path.exists():

        comparison = pd.read_csv(comparison_path)

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True,
        )

        numeric_columns = comparison.select_dtypes(include="number").columns.tolist()

        if numeric_columns:

            score_column = st.selectbox(
                "Choose evaluation metric",
                numeric_columns,
            )

            name_candidates = [
                c for c in comparison.columns
                if c.lower() in ["model", "model_name", "name", "estimator"]
            ]

            name_column = name_candidates[0] if name_candidates else comparison.columns[0]

            fig = px.bar(
                comparison,
                x=name_column,
                y=score_column,
                color=score_column,
                color_continuous_scale="Purples",
                title=f"Model comparison · {score_column}",
                text_auto=".3f",
            )

            st.plotly_chart(style_chart(fig), use_container_width=True)

    else:
        st.info("Model comparison file is not available yet.")


# =========================================================
# 5. EXPLAINABLE AI
# =========================================================

with tabs[4]:

    st.markdown('<div class="section-label">TRANSPARENT MACHINE LEARNING</div>', unsafe_allow_html=True)
    st.subheader("Understand why the model makes predictions")

    shap_path = FIGURES_DIR / "shap_summary.png"
    importance_path = REPORTS_DIR / "shap_importance.csv"

    if shap_path.exists():
        st.markdown("### 🌍 Global SHAP summary")
        st.image(
            str(shap_path),
            caption="Global SHAP feature impact",
            use_container_width=True,
        )
    else:
        st.info(
            "SHAP summary image is not available. "
            "Run `python -m src.explain` after successful training."
        )

    if importance_path.exists():

        importance = pd.read_csv(importance_path)

        st.markdown("### 🧩 Most influential features")

        st.dataframe(
            importance.head(15),
            use_container_width=True,
            hide_index=True,
        )

        numeric_cols = importance.select_dtypes(include="number").columns.tolist()

        if numeric_cols:

            value_column = numeric_cols[-1]
            feature_column = importance.columns[0]

            fig = px.bar(
                importance.head(15).sort_values(value_column),
                x=value_column,
                y=feature_column,
                orientation="h",
                color=value_column,
                color_continuous_scale="Purples",
                title="Top 15 feature importance",
            )

            st.plotly_chart(style_chart(fig, height=520), use_container_width=True)

    else:
        st.info("SHAP importance CSV is not available yet.")

    st.caption(
        "Global explanations describe overall feature influence. "
        "They do not prove that a feature causes a purchase."
    )


# =========================================================
# 6. DATA EXPLORER
# =========================================================

with tabs[5]:

    st.markdown('<div class="section-label">DATA INTELLIGENCE</div>', unsafe_allow_html=True)
    st.subheader("Explore the underlying shopping sessions")

    st.write("Search, filter and inspect the session-level dataset.")

    search_text = st.text_input(
        "🔎 Search within the dataset",
        placeholder="Enter a value to search...",
    )

    display_df = filtered_df.copy()

    if search_text:
        mask = display_df.astype(str).apply(
            lambda col: col.str.contains(search_text, case=False, na=False)
        ).any(axis=1)

        display_df = display_df[mask]

    st.caption(f"Showing {len(display_df):,} of {len(df):,} sessions")

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        height=430,
    )

    csv = display_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download filtered dataset",
        data=csv,
        file_name="shopsense_filtered_sessions.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.divider()

    missing = (
        filtered_df.isnull()
        .sum()
        .reset_index()
    )
    missing.columns = ["Feature", "Missing values"]

    missing = missing[missing["Missing values"] > 0]

    if not missing.empty:
        st.markdown("### Missing-value report")
        st.dataframe(missing, use_container_width=True)
    else:
        st.success("No missing values detected in the selected dataset.")


# =========================================================
# 7. PROJECT INFORMATION
# =========================================================

with tabs[6]:

    st.markdown('<div class="section-label">ABOUT THE PROJECT</div>', unsafe_allow_html=True)
    st.subheader("ShopSense AI · E-Commerce Purchase Intent Prediction")

    st.markdown("""
    ### 🎯 Project objective

    ShopSense AI uses browsing-session information to estimate whether
    an e-commerce visitor is likely to complete a purchase.

    ### ⚙️ Technology stack

    - Python and Pandas for data analysis
    - Scikit-learn for machine learning
    - Plotly for interactive visualizations
    - Streamlit for the dashboard
    - SHAP for model explainability

    ### 🧠 Core capabilities

    - Customer behaviour analysis
    - Purchase-intent prediction
    - Model evaluation and comparison
    - Explainable machine learning
    - Interactive session exploration

    ### ⚖️ Responsible AI

    Predictions are estimates, not certainties. Model performance can
    change when customer behaviour or the data collection environment
    changes. Use aggregated or anonymised session data and avoid making
    decisions about individuals based solely on a model score.
    """)

    st.divider()

    st.markdown("**ShopSense AI** · Turning shopping behaviour into insights.")
