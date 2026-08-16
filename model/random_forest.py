import streamlit as st
from sklearn.ensemble import RandomForestClassifier

def render_random_forest_controls():
    n_est_val = st.slider("Number of Trees in Forest", 10, 200, 100, step=10, key="rf_nest")
    max_depth_rf = st.slider("Maximum Tree Depth", 1, 25, 8, key="rf_depth")
    min_samples_rf = st.slider("Minimum Samples to Split", 2, 20, 2, key="rf_split")
    
    model = RandomForestClassifier(
        n_estimators=n_est_val, 
        max_depth=max_depth_rf, 
        min_samples_split=min_samples_rf, 
        random_state=42
    )
    use_scaled = False
    param_name = "Number of Trees in Forest"
    param_range = list(range(10, 201, 10))
    
    def get_model(p): 
        return RandomForestClassifier(
            n_estimators=p, 
            max_depth=max_depth_rf, 
            min_samples_split=min_samples_rf, 
            random_state=42
        )
    
    return model, use_scaled, param_name, param_range, get_model