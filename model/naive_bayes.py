import streamlit as st
from sklearn.naive_bayes import GaussianNB

def render_naive_bayes_controls():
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
    
    def get_model(p): 
        return GaussianNB(var_smoothing=p)
    
    return model, use_scaled, param_name, param_range, get_model