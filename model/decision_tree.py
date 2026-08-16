import streamlit as st
from sklearn.tree import DecisionTreeClassifier

def render_decision_tree_controls():
    max_depth_val = st.slider("Maximum Tree Depth", 1, 25, 5, key="dt_depth")
    min_samples_split_val = st.slider("Minimum Samples to Split Node", 2, 20, 2, key="dt_split")
    criterion_val = st.selectbox("Splitting Criterion", ["gini", "entropy"], key="dt_crit")
    
    model = DecisionTreeClassifier(
        max_depth=max_depth_val, 
        min_samples_split=min_samples_split_val, 
        criterion=criterion_val, 
        random_state=42
    )
    use_scaled = False
    param_name = "Maximum Tree Depth"
    param_range = list(range(1, 21))
    
    def get_model(p):
        return DecisionTreeClassifier(
            max_depth=p, 
            min_samples_split=min_samples_split_val, 
            criterion=criterion_val, 
            random_state=42
        )
    
    return model, use_scaled, param_name, param_range, get_model