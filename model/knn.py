import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier

def render_knn_controls():
    k_val = st.slider("Number of Neighbors (k)", 1, 30, 5, key="knn_k")
    weights_val = st.selectbox("Neighbor Weighting Scheme", ["uniform", "distance"], key="knn_w")
    metric_val = st.selectbox("Distance Metric", ["minkowski", "euclidean", "manhattan"], key="knn_m")
    
    model = KNeighborsClassifier(n_neighbors=k_val, weights=weights_val, metric=metric_val)
    use_scaled = True
    param_name = "Number of Neighbors (k)"
    param_range = list(range(1, 31))
    
    def get_model(p):
        return KNeighborsClassifier(n_neighbors=p, weights=weights_val, metric=metric_val)
    
    return model, use_scaled, param_name, param_range, get_model, weights_val, metric_val


def render_knn_elbow(X_train_scaled, y_train, X_test_scaled, y_test, weights_val, metric_val):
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