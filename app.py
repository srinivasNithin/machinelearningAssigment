import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report

# Import evaluator from root directory
from evaluator import evaluate_model, get_all_models_defaults

# Import modularized controls from models folder
from model import (
    render_logistic_regression_controls,
    render_decision_tree_controls,
    render_knn_controls,
    render_knn_elbow,
    render_naive_bayes_controls,
    render_random_forest_controls
)

# --- Page Config ---
st.set_page_config(page_title="Accessible ML Evaluation & Tuning Dashboard", layout="wide", page_icon="⚡")

# --- Custom Theme: High-Contrast & Deployment-Safe Styling ---
st.markdown("""
    <style>
    /* 1. Force Application & Sidebar Backgrounds */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }
    [data-testid="stSidebar"] {
        background-color: #F8FAFC !important;
        border-right: 2px solid #E2E8F0 !important;
    }
    
    /* 2. Global Typography & Text Colors */
    h1, h2, h3, h4, h5, h6, label, p, span, div, caption {
        color: #0F172A !important;
    }
    
    /* 3. BaseWeb Selectbox & Dropdown Portals Fix */
    div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 2px solid #2563EB !important;
        border-radius: 8px !important;
    }
    div[data-baseweb="select"] * {
        color: #0F172A !important;
        font-weight: 600 !important;
    }
    div[data-baseweb="popover"], 
    div[data-baseweb="popover"] *, 
    ul[role="listbox"], 
    ul[role="listbox"] * {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }
    li[role="option"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        font-weight: 600 !important;
    }
    li[role="option"]:hover, li[role="option"][aria-selected="true"] {
        background-color: #EFF6FF !important;
        color: #2563EB !important;
    }

    /* 4. Streamlit Buttons & File Uploader Fix */
    button, .stButton > button, [data-testid="baseButton-secondary"] {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        border: none !important;
    }
    button:hover, .stButton > button:hover {
        background-color: #1D4ED8 !important;
        color: #FFFFFF !important;
    }
    [data-testid="stFileUploader"] section {
        background-color: #EFF6FF !important;
        border: 2px dashed #2563EB !important;
        border-radius: 10px !important;
    }
    [data-testid="stFileUploader"] section * {
        color: #0F172A !important;
    }

    /* 5. Dashboard Header & Metrics Styling */
    div[data-testid="stMetricValue"] {
        color: #2563EB !important;
        font-weight: 800 !important;
        font-size: 1.8rem !important;
    }
    div[data-testid="stMetricLabel"] {
        color: #334155 !important;
        font-weight: 700 !important;
    }
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #0F172A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #334155;
        margin-bottom: 1.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# Global Matplotlib styling
plt.rcParams['figure.facecolor'] = '#FFFFFF'
plt.rcParams['axes.facecolor'] = '#FFFFFF'
plt.rcParams['text.color'] = '#0F172A'
plt.rcParams['axes.labelcolor'] = '#0F172A'
plt.rcParams['xtick.color'] = '#0F172A'
plt.rcParams['ytick.color'] = '#0F172A'
plt.rcParams['axes.edgecolor'] = '#0F172A'
plt.rcParams['font.weight'] = 'bold'

st.markdown('<div class="main-header">⚡ Machine Learning Model Evaluation & Tuning Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Upload dataset, explore feature correlations, select multiple models for comparison, or tune individual algorithms.</div>', unsafe_allow_html=True)

# --- Sidebar: Data Loading ---
st.sidebar.header("📁 1. Dataset Input")
uploaded_file = st.sidebar.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx", "xls"])

if uploaded_file is not None:
    file_name = uploaded_file.name.lower()
    
    try:
        if file_name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
            if df.shape[1] == 1:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, sep=None, engine='python')
        elif file_name.endswith(('.xlsx', '.xls')):
            excel_file = pd.ExcelFile(uploaded_file)
            sheet_names = excel_file.sheet_names
            if len(sheet_names) > 1:
                selected_sheet = st.sidebar.selectbox("Select Worksheet", sheet_names)
                df = pd.read_excel(uploaded_file, sheet_name=selected_sheet)
            else:
                df = pd.read_excel(uploaded_file)
    except Exception as e:
        st.error(f"Error reading dataset file: {e}")
        st.stop()

    if df.shape[1] < 2:
        st.error("⚠️ Dataset must contain at least 2 columns (1 independent feature + 1 target variable).")
        st.stop()

    # Sidebar Target Selection
    st.sidebar.header("🎯 2. Target Variable")
    all_columns = df.columns.tolist()
    target_col = st.sidebar.selectbox("Select Target Column", all_columns, index=len(all_columns) - 1)

    # --- Section: Dataset Preview & EDA ---
    st.subheader("📊 Dataset Preview & Exploratory Data Analysis")
    preview_tab, class_tab, corr_tab = st.tabs(["👀 Data Preview", "🎯 Target Distribution", "🔥 Feature Correlation Matrix"])

    with preview_tab:
        st.dataframe(df.head(8), use_container_width=True)
        st.info(f"**Dataset Dimensions:** {df.shape[0]} Rows (Instances) | {df.shape[1]} Columns")

    with class_tab:
        st.markdown("#### Target Class Breakdown")
        col_c1, col_c2 = st.columns([1, 1])
        class_counts = df[target_col].value_counts().reset_index()
        class_counts.columns = ["Class Label", "Instance Count"]
        class_counts["Percentage (%)"] = (class_counts["Instance Count"] / len(df) * 100).round(2)
        
        with col_c1:
            st.dataframe(class_counts, use_container_width=True)
        with col_c2:
            fig_cls, ax_cls = plt.subplots(figsize=(5, 3))
            sns.barplot(data=class_counts, x="Class Label", y="Instance Count", palette="mako", ax=ax_cls, edgecolor="#0F172A", linewidth=1.5)
            ax_cls.set_title("Target Class Breakdown", fontsize=11, fontweight='bold', color="#0F172A")
            ax_cls.set_xlabel("Class Label", fontweight='bold', color="#0F172A")
            ax_cls.set_ylabel("Count", fontweight='bold', color="#0F172A")
            ax_cls.grid(axis='y', linestyle='--', alpha=0.5)
            plt.tight_layout()
            st.pyplot(fig_cls)

    with corr_tab:
        st.markdown("#### Feature Set Correlation Matrix (Heatmap)")
        numeric_df = df.select_dtypes(include=[np.number])
        num_cols = numeric_df.columns.tolist()
        
        if len(num_cols) > 1:
            n_features = len(num_cols)
            fig_w = max(9.0, n_features * 0.75)
            fig_h = max(6.0, n_features * 0.55)
            fig_corr, ax_corr = plt.subplots(figsize=(fig_w, fig_h))
            corr = numeric_df.corr()
            font_sz = 7 if n_features > 10 else 9
            
            sns.heatmap(
                corr, annot=True, fmt=".2f", cmap="Blues", cbar=True, ax=ax_corr, 
                linewidths=0.6, linecolor="#CBD5E1", annot_kws={"size": font_sz, "weight": "bold"}
            )
            ax_corr.set_title("Pairwise Feature Correlation Matrix", fontsize=12, fontweight='bold', color="#0F172A", pad=12)
            plt.xticks(rotation=45, ha='right', fontsize=9, fontweight='bold')
            plt.yticks(rotation=0, fontsize=9, fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig_corr)
        else:
            st.warning("⚠️ Insufficient numeric features to generate a correlation matrix.")

    st.write("---")

    # Preprocessing
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X = pd.get_dummies(X, drop_first=True)
    if y.dtype == 'object' or y.dtype.name == 'category':
        le = LabelEncoder()
        y = le.fit_transform(y)

    test_size_percent = st.sidebar.slider(
        label="Test Set Split Ratio (%)", min_value=10, max_value=50, value=20, step=5, key="test_split_ratio_v2"
    ) / 100.0

    train_size_percent = 1.0 - test_size_percent

    st.sidebar.info(
        f"📊 **Current Data Split:**\n\n"
        f"• **Train:** {int(train_size_percent * 100)}%\n"
        f"• **Test:** {int(test_size_percent * 100)}%"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size_percent, random_state=42, stratify=y if len(np.unique(y)) > 1 else None
    )

    st.success(
        f"⚡ **Active Train-Test Split:** "
        f"Training on **{len(X_train)}** samples ({int(train_size_percent * 100)}%) | "
        f"Testing on **{len(X_test)}** samples ({int(test_size_percent * 100)}%)"
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # --- Sidebar Multi-Select Model Options ---
    st.sidebar.header("⚙️ 3. Model Selection")
    
    available_individual_models = [
        "Logistic Regression",
        "Decision Tree",
        "kNN (Nearest Neighbors)",
        "Naive Bayes",
        "Random Forest (Ensemble)"
    ]
    
    multiselect_options = ["All"] + available_individual_models

    # Default to "All"
    raw_selected = st.sidebar.multiselect(
        "Select Model(s) to Evaluate / Compare",
        options=multiselect_options,
        default=["All"],
        help="Select 'All' to compare all models, or choose specific individual models."
    )

    # Logic: If 'All' is selected, auto-select all 5 individual models
    if "All" in raw_selected:
        selected_models = available_individual_models
        st.sidebar.caption("✅ **'All' is selected** (evaluating all 5 models below).")
    else:
        selected_models = raw_selected

    if not selected_models:
        st.warning("👈 Please select at least one classification model from the sidebar.")
        st.stop()

    # -------------------------------------------------------------
    # MULTI-MODEL COMPARISON VIEW (When 'All' or > 1 Model Selected)
    # -------------------------------------------------------------
    if len(selected_models) > 1:
        st.subheader(f"📊 Performance Comparison ({len(selected_models)} Selected Models)")
        st.write("Comparing evaluation metrics on the unseen **Test Set** across all selected algorithms:")
        
        default_model_dict = get_all_models_defaults()
        comparison_summary = []
        predictions_dict = {}
        
        for model_key in selected_models:
            if model_key in default_model_dict:
                model_obj, use_scaling = default_model_dict[model_key]
                X_tr = X_train_scaled if use_scaling else X_train
                X_te = X_test_scaled if use_scaling else X_test
                
                _, te_m, _, y_pred = evaluate_model(model_obj, X_tr, X_te, y_train, y_test)
                predictions_dict[model_key] = y_pred
                
                comparison_summary.append({
                    "ML Model Name": model_key,
                    "Accuracy": te_m["Accuracy"],
                    "AUC": te_m["AUC"],
                    "Precision": te_m["Precision"],
                    "Recall": te_m["Recall"],
                    "F1 Score": te_m["F1"],
                    "MCC Score": te_m["MCC"]
                })
                
        summary_df = pd.DataFrame(comparison_summary)
        cols_order = ["ML Model Name", "Accuracy", "AUC", "Precision", "Recall", "F1 Score", "MCC Score"]
        summary_df = summary_df[cols_order]
        
        # Highlight best scores per metric column
        st.dataframe(
            summary_df.style.highlight_max(
                axis=0, 
                subset=cols_order[1:], 
                props='background-color: #BFDBFE; color: #0F172A; font-weight: bold;'
            ).format({col: "{:.4f}" for col in cols_order if col != "ML Model Name"}),
            use_container_width=True
        )
        
        st.write("---")
        st.subheader("🧩 Side-by-Side Confusion Matrices")
        cm_cols = st.columns(min(len(selected_models), 5))
        for idx, (name, y_pred) in enumerate(predictions_dict.items()):
            col_target = cm_cols[idx % len(cm_cols)]
            with col_target:
                st.markdown(f"**{name}**")
                fig, ax = plt.subplots(figsize=(3, 2.5))
                cm = confusion_matrix(y_test, y_pred)
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax, linewidths=1, linecolor='#0F172A')
                plt.xlabel("Pred", fontsize=8, fontweight='bold')
                plt.ylabel("Actual", fontsize=8, fontweight='bold')
                plt.tight_layout()
                st.pyplot(fig)

    # -------------------------------------------------------------
    # SINGLE MODEL VIEW (With Interactive Tuning Controls)
    # -------------------------------------------------------------
    else:
        single_model_name = selected_models[0]
        st.subheader(f"📌 Single Model Analysis & Tuning: {single_model_name}")
        
        with st.expander("🛠️ Interactive Hyperparameter Controls", expanded=True):
            col_t1, col_t2 = st.columns([1, 1])
            reg_type = None
            
            with col_t1:
                if single_model_name == "Logistic Regression":
                    model, use_scaled, param_name, param_range, get_model, reg_type = render_logistic_regression_controls()
                elif single_model_name == "Decision Tree":
                    model, use_scaled, param_name, param_range, get_model = render_decision_tree_controls()
                elif single_model_name == "kNN (Nearest Neighbors)":
                    model, use_scaled, param_name, param_range, get_model, weights_val, metric_val = render_knn_controls()
                elif single_model_name == "Naive Bayes":
                    model, use_scaled, param_name, param_range, get_model = render_naive_bayes_controls()
                elif single_model_name == "Random Forest (Ensemble)":
                    model, use_scaled, param_name, param_range, get_model = render_random_forest_controls()

            with col_t2:
                if single_model_name == "kNN (Nearest Neighbors)":
                    render_knn_elbow(X_train_scaled, y_train, X_test_scaled, y_test, weights_val, metric_val)
                else:
                    st.info("⚙️ Hyperparameters selected above update all evaluation breakdown tabs and sensitivity curves in real-time.")

        # Train and evaluate active tuned model
        X_tr = X_train_scaled if use_scaled else X_train
        X_te = X_test_scaled if use_scaled else X_test
        train_m, test_m, overall_m, y_pred = evaluate_model(model, X_tr, X_te, y_train, y_test)

        # Three detailed tabs
        tab1, tab2, tab3 = st.tabs([
            "📊 Performance Breakdown (Train vs Test vs Overall)",
            "🧩 Diagnostic Charts",
            "🛠️ Hyperparameter Sensitivity Curve"
        ])

        with tab1:
            st.markdown("### 🎯 Detailed Split Performance Evaluation")
            perf_df = pd.DataFrame([
                {"Dataset Split": "Train Performance", **train_m},
                {"Dataset Split": "Test Performance", **test_m},
                {"Dataset Split": "Overall Performance (Combined)", **overall_m}
            ])
            cols = ["Dataset Split", "Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]
            st.dataframe(perf_df[cols].style.format({c: "{:.4f}" for c in cols if c != "Dataset Split"}), use_container_width=True)

            st.markdown("#### Key Metric Summary")
            c1, c2, c3 = st.columns(3)
            c1.metric("Train Accuracy", f"{train_m['Accuracy']:.4f}")
            c2.metric("Test Accuracy", f"{test_m['Accuracy']:.4f}")
            c3.metric("Overall Accuracy", f"{overall_m['Accuracy']:.4f}")

        with tab2:
            col_left, col_right = st.columns(2)
            with col_left:
                st.markdown("#### Test Set Confusion Matrix")
                fig_cm, ax_cm = plt.subplots(figsize=(4, 3))
                cm = confusion_matrix(y_test, y_pred)
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm, linewidths=1, linecolor='#0F172A')
                plt.xlabel("Predicted Label", fontweight='bold')
                plt.ylabel("Actual Label", fontweight='bold')
                plt.tight_layout()
                st.pyplot(fig_cm)
                
            with col_right:
                st.markdown("#### Detailed Classification Report")
                report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
                report_df = pd.DataFrame(report_dict).transpose()
                st.dataframe(report_df.style.highlight_max(axis=0), use_container_width=True)

        with tab3:
            st.markdown(f"#### 📈 Hyperparameter Sensitivity Curve ({param_name})")
            tuning_data = []
            for p in param_range:
                m_test = get_model(p)
                _, te_res, _, _ = evaluate_model(m_test, X_tr, X_te, y_train, y_test)
                te_res["param_val"] = p
                tuning_data.append(te_res)
                
            tuning_df = pd.DataFrame(tuning_data)

            fig_sens, ax_sens = plt.subplots(figsize=(8.5, 3.8))
            metric_cols = ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]
            colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
            
            for metric, color in zip(metric_cols, colors):
                ax_sens.plot(tuning_df["param_val"], tuning_df[metric], marker='o', label=metric, color=color, linewidth=2, markersize=4)
                
            if single_model_name == "Logistic Regression" and reg_type != "None":
                ax_sens.set_xscale('log')
                ax_sens.set_xlabel("Inverse Regularization Strength C (Log Scale: $10^{-5}$ to $10^{2}$)", fontweight='bold', color='#0F172A')
            elif single_model_name == "Naive Bayes":
                ax_sens.set_xscale('log')
                ax_sens.set_xlabel("Variance Smoothing (Log Scale)", fontweight='bold', color='#0F172A')
            elif single_model_name == "Logistic Regression" and reg_type == "None":
                ax_sens.set_xlabel("C Parameter (Ignored - Regularization Disabled)", fontweight='bold', color='#0F172A')
            else:
                ax_sens.set_xlabel(param_name, fontweight='bold', color='#0F172A')

            ax_sens.set_ylabel("Evaluation Metric Score", fontweight='bold', color='#0F172A')
            ax_sens.grid(True, which="both", linestyle="--", alpha=0.5)
            ax_sens.legend(loc="best", bbox_to_anchor=(1.01, 1))
            plt.tight_layout()
            st.pyplot(fig_sens)

else:
    st.warning("👈 Please upload a CSV or Excel dataset from the sidebar to begin.")