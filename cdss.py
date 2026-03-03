# ================================
# EXPLAINABLE AI - CLINICAL CDSS
# ================================

import numpy as np
import pandas as pd
import shap
import lime
import lime.lime_tabular
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.datasets import load_breast_cancer
import matplotlib.pyplot as plt

# --------------------------------
# 1. Load Clinical Dataset
# --------------------------------
# Using breast cancer dataset as clinical risk example
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# --------------------------------
# 2. Train-Test Split
# --------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------
# 3. Train Clinical ML Model
# --------------------------------
model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
model.fit(X_train, y_train)

# --------------------------------
# 4. Evaluate Performance
# --------------------------------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)

print("Model Accuracy:", accuracy)
print("Model AUC:", auc)

# --------------------------------
# 5. SHAP Explanation
# --------------------------------
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

print("\nGenerating SHAP summary plot...")
shap.summary_plot(shap_values, X_test)

# --------------------------------
# 6. LIME Explanation (Single Case)
# --------------------------------
explainer_lime = lime.lime_tabular.LimeTabularExplainer(
    training_data=np.array(X_train),
    feature_names=X.columns,
    class_names=["Malignant", "Benign"],
    mode="classification"
)

i = 5  # sample patient
exp = explainer_lime.explain_instance(
    X_test.iloc[i].values,
    model.predict_proba,
    num_features=10
)

print("\nLIME Explanation for Patient", i)
print(exp.as_list())

exp.show_in_notebook(show_table=True)

# --------------------------------
# 7. Explanation Fidelity (Approximation)
# --------------------------------
# Compare SHAP sum with model prediction
base_value = explainer.expected_value
shap_sum = shap_values[i].sum() + base_value
model_output = model.predict_proba(X_test.iloc[i:i+1])[:,1][0]

print("\nModel Prediction:", model_output)
print("SHAP Reconstructed Output:", shap_sum)
print("Fidelity Difference:", abs(model_output - shap_sum))