import streamlit as st
import numpy as np
from sklearn.linear_model import LogisticRegression

def render_logistic_regression_controls():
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

    return model, use_scaled, param_name, param_range, get_model, reg_type