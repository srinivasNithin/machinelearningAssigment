import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef,
    confusion_matrix, classification_report
)

# Machine Learning Classifiers
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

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

# Global Matplotlib styling for high contrast
plt.rcParams['figure.facecolor'] = '#FFFFFF'
plt.rcParams['axes.facecolor'] = '#FFFFFF'
plt.rcParams['text.color'] = '#0F172A'
plt.rcParams['axes.labelcolor'] = '#0F172A'
plt.rcParams['xtick.color'] = '#0F172A'
plt.rcParams['ytick.color'] = '#0F172A'
plt.rcParams['axes.edgecolor'] = '#0F172A'
plt.rcParams['font.weight'] = 'bold'

st.markdown('<div class="main-header">⚡ Machine Learning Model Evaluation & Tuning Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Upload dataset, explore feature correlations, tune hyperparameters, and analyze model performance with clean contrast layout.</div>', unsafe_allow_html=True)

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

    # --- Section: Comprehensive Dataset Preview & EDA ---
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

    # --- Dynamically Sized Heatmap ---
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
                corr, 
                annot=True, 
                fmt=".2f", 
                cmap="Blues", 
                cbar=True, 
                ax=ax_corr, 
                linewidths=0.6, 
                linecolor="#CBD5E1",
                annot_kws={"size": font_sz, "weight": "bold"}
            )
            ax_corr.set_title("Pairwise Feature Correlation Matrix", fontsize=12, fontweight='bold', color="#0F172A", pad=12)
            plt.xticks(rotation=45, ha='right', fontsize=9, fontweight='bold')
            plt.yticks(rotation=0, fontsize=9, fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig_corr)
        else:
            st.warning("⚠️ Insufficient numeric features to generate a correlation matrix.")

    st.write("---")

    # Data Preprocessing & Split Setup
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X = pd.get_dummies(X, drop_first=True)
    if y.dtype == 'object' or y.dtype.name == 'category':
        le = LabelEncoder()
        y = le.fit_transform(y)

    # Sidebar Test Size Slider (Default 20%)
    test_size_percent = st.sidebar.slider(
        label="Test Set Split Ratio (%)", 
        min_value=10, 
        max_value=50, 
        value=20,
        step=5,
        key="test_split_ratio_v2"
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

    n_train = len(X_train)
    n_test = len(X_test)
    st.success(
        f"⚡ **Active Train-Test Split:** "
        f"Training on **{n_train}** samples ({int(train_size_percent * 100)}%) | "
        f"Testing on **{n_test}** samples ({int(test_size_percent * 100)}%)"
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Metric Evaluation Helper Function
    def evaluate_model(model, X_tr, X_te, y_tr, y_te):
        model.fit(X_tr, y_tr)
        
        y_train_pred = model.predict(X_tr)
        y_test_pred = model.predict(X_te)
        
        is_multiclass = len(np.unique(y_te)) > 2
        avg = 'weighted' if is_multiclass else 'binary'
        
        def calc(y_true, y_pred, X_data):
            acc = accuracy_score(y_true, y_pred)
            prec = precision_score(y_true, y_pred, average=avg, zero_division=0)
            rec = recall_score(y_true, y_pred, average=avg, zero_division=0)
            f1 = f1_score(y_true, y_pred, average=avg, zero_division=0)
            mcc = matthews_corrcoef(y_true, y_pred)
            
            try:
                if hasattr(model, "predict_proba"):
                    y_proba = model.predict_proba(X_data)
                    if is_multiclass:
                        auc = roc_auc_score(y_true, y_proba, multi_class='ovr', average='weighted')
                    else:
                        auc = roc_auc_score(y_true, y_proba[:, 1])
                else:
                    auc = np.nan
            except Exception:
                auc = np.nan
            return {"Accuracy": acc, "AUC": auc, "Precision": prec, "Recall": rec, "F1": f1, "MCC": mcc}

        train_metrics = calc(y_tr, y_train_pred, X_tr)
        test_metrics = calc(y_te, y_test_pred, X_te)
        
        overall_metrics = {}
        for k in test_metrics.keys():
            if not np.isnan(test_metrics[k]):
                overall_metrics[k] = (train_metrics[k] + test_metrics[k]) / 2.0
            else:
                overall_metrics[k] = np.nan
        
        return train_metrics, test_metrics, overall_metrics, y_test_pred

    # Sidebar Model Selection
    st.sidebar.header("⚙️ 3. Model Selection")
    dropdown_options = [
        "ALL Models (Comparison)", 
        "Logistic Regression", 
        "Decision Tree", 
        "kNN (Nearest Neighbors)", 
        "Naive Bayes", 
        "Random Forest (Ensemble)"
    ]
    selected_option = st.sidebar.selectbox("Select Classification Model", dropdown_options, index=0)

    # -------------------------------------------------------------
    # MODE A: ALL MODELS PERFORMANCE COMPARISON
    # -------------------------------------------------------------
    if selected_option == "ALL Models (Comparison)":
        st.subheader("📊 Performance Comparison Across ALL Models")
        st.write("Evaluating all 5 algorithms on the evaluation **Test Set**:")
        
        best_models = {
            "Logistic Regression (Ridge L2)": (LogisticRegression(C=1.0, penalty='l2', solver='lbfgs', max_iter=2000), True),
            "Decision Tree (Pruned)": (DecisionTreeClassifier(max_depth=5, min_samples_split=5, random_state=42), False),
            "kNN Classifier (k=5)": (KNeighborsClassifier(n_neighbors=5, weights='distance'), True),
            "Naive Bayes (Gaussian)": (GaussianNB(var_smoothing=1e-9), False),
            "Random Forest (Ensemble)": (RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42), False)
        }
        
        all_summary = []
        predictions_dict = {}
        
        for name, (model_obj, use_scaling) in best_models.items():
            X_tr = X_train_scaled if use_scaling else X_train
            X_te = X_test_scaled if use_scaling else X_test
            
            _, te_m, _, y_pred = evaluate_model(model_obj, X_tr, X_te, y_train, y_test)
            predictions_dict[name] = y_pred
            
            all_summary.append({
                "ML Model Name": name,
                "Accuracy": te_m["Accuracy"],
                "AUC": te_m["AUC"],
                "Precision": te_m["Precision"],
                "Recall": te_m["Recall"],
                "F1 Score": te_m["F1"],
                "MCC Score": te_m["MCC"]
            })
            
        summary_df = pd.DataFrame(all_summary)
        cols_order = ["ML Model Name", "Accuracy", "AUC", "Precision", "Recall", "F1 Score", "MCC Score"]
        summary_df = summary_df[cols_order]
        
        st.dataframe(
            summary_df.style.highlight_max(
                axis=0, 
                subset=cols_order[1:], 
                props='background-color: #BFDBFE; color: #0F172A; font-weight: bold;'
            ).format({col: "{:.4f}" for col in cols_order if col != "ML Model Name"}),
            use_container_width=True
        )
        
        st.write("---")
        st.subheader("🧩 Test Set Confusion Matrices Side-by-Side")
        cm_cols = st.columns(len(best_models))
        for idx, (name, y_pred) in enumerate(predictions_dict.items()):
            with cm_cols[idx]:
                st.markdown(f"**{name.split(' ')[0]}**")
                fig, ax = plt.subplots(figsize=(3, 2.5))
                cm = confusion_matrix(y_test, y_pred)
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax, linewidths=1, linecolor='#0F172A')
                plt.xlabel("Pred", fontsize=8, fontweight='bold')
                plt.ylabel("Actual", fontsize=8, fontweight='bold')
                plt.tight_layout()
                st.pyplot(fig)

    # -------------------------------------------------------------
    # MODE B: INDIVIDUAL MODEL VIEW WITH TUNING CONTROLS
    # -------------------------------------------------------------
    else:
        st.subheader(f"📌 Model Analysis & Interactive Tuning: {selected_option}")
        
        # --- TOP CONTROL BLOCK: HYPERPARAMETER SETUP ---
        with st.expander("🛠️ Interactive Hyperparameter Controls (Adjust parameters to update all tabs)", expanded=True):
            col_t1, col_t2 = st.columns([1, 1])
            
            with col_t1:
                if "Logistic Regression" in selected_option:
                    reg_type = st.selectbox(
                        "Regularization Penalty Type", 
                        ["Ridge (L2 Penalty)", "Lasso (L1 Penalty)", "ElasticNet (L1 + L2)", "None"],
                        key="reg_type_select"
                    )
                    use_scaled = True
                    
                    if reg_type == "None":
                        st.info("ℹ️ Regularization is disabled (`penalty=None`). Model uses unpenalized MLE. Metrics remain constant across all strength levels.")
                        model = LogisticRegression(penalty=None, solver='lbfgs', max_iter=2000)
                        param_name = "Regularization Disabled (Unpenalized)"
                        param_range = np.logspace(-5, 2, 25)
                        def get_model(p): return LogisticRegression(penalty=None, solver='lbfgs', max_iter=2000)
                        
                    else:
                        c_val = st.slider(
                            "Model Regularization Strength (C) — [Inverse of Penalty]", 
                            min_value=0.0001, max_value=10.0, value=1.0, step=0.01,
                            help="Smaller C = Stronger Regularization | Larger C = Weaker Regularization",
                            key="c_val_slider"
                        )
                        
                        param_range = np.logspace(-5, 2, 25) # Log scale from 0.00001 to 100
                        
                        if "Ridge" in reg_type:
                            param_name = "C Strength (Ridge L2)"
                            model = LogisticRegression(C=c_val, penalty='l2', solver='lbfgs', max_iter=2000)
                            def get_model(p): return LogisticRegression(C=p, penalty='l2', solver='lbfgs', max_iter=2000)
                            
                        elif "Lasso" in reg_type:
                            param_name = "C Strength (Lasso L1)"
                            model = LogisticRegression(C=c_val, penalty='l1', solver='saga', max_iter=2000)
                            def get_model(p): return LogisticRegression(C=p, penalty='l1', solver='saga', max_iter=2000)
                            
                        elif "ElasticNet" in reg_type:
                            l1_ratio = st.slider("L1 Ratio (Lasso vs Ridge Balance)", 0.0, 1.0, 0.5, key="l1_ratio_slider")
                            param_name = f"C Strength (ElasticNet L1-Ratio={l1_ratio})"
                            model = LogisticRegression(C=c_val, penalty='elasticnet', l1_ratio=l1_ratio, solver='saga', max_iter=2000)
                            def get_model(p): return LogisticRegression(C=p, penalty='elasticnet', l1_ratio=l1_ratio, solver='saga', max_iter=2000)

                elif "Decision Tree" in selected_option:
                    max_depth_val = st.slider("Maximum Tree Depth", 1, 25, 5, key="dt_depth")
                    min_samples_split_val = st.slider("Minimum Samples to Split Node", 2, 20, 2, key="dt_split")
                    criterion_val = st.selectbox("Splitting Criterion", ["gini", "entropy"], key="dt_crit")
                    
                    model = DecisionTreeClassifier(max_depth=max_depth_val, min_samples_split=min_samples_split_val, criterion=criterion_val, random_state=42)
                    use_scaled = False
                    param_name = "Maximum Tree Depth"
                    param_range = list(range(1, 21))
                    def get_model(p): return DecisionTreeClassifier(max_depth=p, min_samples_split=min_samples_split_val, criterion=criterion_val, random_state=42)

                elif "kNN" in selected_option:
                    k_val = st.slider("Number of Neighbors (k)", 1, 30, 5, key="knn_k")
                    weights_val = st.selectbox("Neighbor Weighting Scheme", ["uniform", "distance"], key="knn_w")
                    metric_val = st.selectbox("Distance Metric", ["minkowski", "euclidean", "manhattan"], key="knn_m")
                    
                    model = KNeighborsClassifier(n_neighbors=k_val, weights=weights_val, metric=metric_val)
                    use_scaled = True
                    param_name = "Number of Neighbors (k)"
                    param_range = list(range(1, 31))
                    def get_model(p): return KNeighborsClassifier(n_neighbors=p, weights=weights_val, metric=metric_val)

                elif "Naive Bayes" in selected_option:
                    var_smoothing_val = st.select_slider(
                        "Smoothing Factor (Variance Smoothing)", 
                        options=[1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
                        value=1e-9,
                        key="nb_smooth"
                    )
                    model = GaussianNB(var_smoothing=var_smoothing_val)
                    use_scaled = False
                    param_name = "Smoothing Factor"
                    param_range = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
                    def get_model(p): return GaussianNB(var_smoothing=p)

                elif "Random Forest" in selected_option:
                    n_est_val = st.slider("Number of Trees in Forest", 10, 200, 100, step=10, key="rf_nest")
                    max_depth_rf = st.slider("Maximum Tree Depth", 1, 25, 8, key="rf_depth")
                    min_samples_rf = st.slider("Minimum Samples to Split", 2, 20, 2, key="rf_split")
                    
                    model = RandomForestClassifier(n_estimators=n_est_val, max_depth=max_depth_rf, min_samples_split=min_samples_rf, random_state=42)
                    use_scaled = False
                    param_name = "Number of Trees in Forest"
                    param_range = list(range(10, 201, 10))
                    def get_model(p): return RandomForestClassifier(n_estimators=p, max_depth=max_depth_rf, min_samples_split=min_samples_rf, random_state=42)

            with col_t2:
                if "kNN" in selected_option:
                    st.markdown("#### 📉 kNN Elbow Curve (Optimal K Finder)")
                    error_rates = []
                    k_list = list(range(1, 31))
                    for k in k_list:
                        knn_test = KNeighborsClassifier(n_neighbors=k, weights=weights_val, metric=metric_val)
                        knn_test.fit(X_train_scaled, y_train)
                        pred_k = knn_test.predict(X_test_scaled)
                        error_rates.append(np.mean(pred_k != y_test))
                    
                    fig_elbow, ax_el = plt.subplots(figsize=(5, 2.5))
                    ax_el.plot(k_list, error_rates, color='#DC2626', linestyle='--', marker='o', markerfacecolor='#2563EB', markersize=4)
                    ax_el.set_title("kNN Test Error Rate vs. K Value", fontsize=10, fontweight='bold', color='#0F172A')
                    ax_el.set_xlabel("Number of Neighbors (k)", fontweight='bold', color='#0F172A', fontsize=8)
                    ax_el.set_ylabel("Error Rate", fontweight='bold', color='#0F172A', fontsize=8)
                    ax_el.grid(True, linestyle="--", alpha=0.5)
                    plt.tight_layout()
                    st.pyplot(fig_elbow)
                else:
                    st.info("⚙️ Hyperparameters selected above are immediately active in the metric tables, diagnostic charts, and sensitivity curves below.")

        # Train and evaluate active tuned model
        X_tr = X_train_scaled if use_scaled else X_train
        X_te = X_test_scaled if use_scaled else X_test
        train_m, test_m, overall_m, y_pred = evaluate_model(model, X_tr, X_te, y_train, y_test)

        # --- THREE DASHBOARD TABS ---
        tab1, tab2, tab3 = st.tabs([
            "📊 Performance Breakdown (Train vs Test vs Overall)",
            "🧩 Diagnostic Charts",
            "🛠️ Hyperparameter Sensitivity Curve"
        ])

        # TAB 1: PERFORMANCE BREAKDOWN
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

        # TAB 2: DIAGNOSTICS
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

        # TAB 3: SENSITIVITY ANALYSIS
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
                
            if "Logistic Regression" in selected_option and reg_type != "None":
                ax_sens.set_xscale('log')
                ax_sens.set_xlabel("Inverse Regularization Strength C (Log Scale: $10^{-5}$ to $10^{2}$)", fontweight='bold', color='#0F172A')
            elif "Naive Bayes" in selected_option:
                ax_sens.set_xscale('log')
                ax_sens.set_xlabel("Variance Smoothing (Log Scale)", fontweight='bold', color='#0F172A')
            elif "Logistic Regression" in selected_option and reg_type == "None":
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