import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

def evaluate_model(model, X_tr, X_te, y_tr, y_te):
    """
    Fits model on training data and computes Accuracy, AUC, Precision,
    Recall, F1, and MCC for Train, Test, and Combined Overall splits.
    """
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


def get_all_models_defaults():
    """
    Returns baseline model configurations for model comparison.
    """
    return {
        "Logistic Regression": (LogisticRegression(C=1.0, penalty='l2', solver='lbfgs', max_iter=2000), True),
        "Decision Tree": (DecisionTreeClassifier(max_depth=5, min_samples_split=5, random_state=42), False),
        "kNN (Nearest Neighbors)": (KNeighborsClassifier(n_neighbors=5, weights='distance'), True),
        "Naive Bayes": (GaussianNB(var_smoothing=1e-9), False),
        "Random Forest (Ensemble)": (RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42), False)
    }