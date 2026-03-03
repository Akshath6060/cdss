import streamlit as st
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

# Page configuration
st.set_page_config(page_title="Clinical CDSS", layout="wide")
st.title("🏥 Clinical Decision Support System (CDSS)")
st.markdown("Explainable AI for Cancer Risk Assessment")

# Load and train model (cached for performance)
@st.cache_resource
def load_model():
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    model.fit(X_train, y_train)
    
    return model, X_train, X_test, y_train, y_test, X

model, X_train, X_test, y_train, y_test, X = load_model()

# Calculate metrics
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)

# Sidebar
st.sidebar.header("⚙️ Settings")
patient_index = st.sidebar.slider("Select Patient", 0, len(X_test)-1, 5)

# Main layout
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model Accuracy", f"{accuracy:.3f}")
with col2:
    st.metric("Model AUC", f"{auc:.3f}")
with col3:
    pred_prob = y_prob[patient_index]
    st.metric("Patient Risk Score", f"{pred_prob:.3f}")

st.divider()

# Tabs for different explanations
tab1, tab2, tab3, tab4 = st.tabs(["Patient Analysis", "SHAP Explanation", "LIME Explanation", "Model Performance"])

# Tab 1: Patient Analysis
with tab1:
    st.subheader(f"Patient #{patient_index} Analysis")
    
    patient_data = X_test.iloc[patient_index]
    prediction = model.predict(X_test.iloc[patient_index:patient_index+1])[0]
    prediction_prob = y_prob[patient_index]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Prediction Result:**")
        if prediction == 1:
            st.success(f"Benign (Confidence: {1-prediction_prob:.2%})")
        else:
            st.error(f"Malignant (Confidence: {prediction_prob:.2%})")
    
    with col2:
        st.write("**Risk Score:**")
        st.progress(float(prediction_prob), text=f"{float(prediction_prob):.1%}")
    
    st.write("**Patient Features:**")
    feature_df = pd.DataFrame({
        "Feature": X_test.columns,
        "Value": patient_data.values
    }).sort_values("Value", ascending=False).head(10)
    
    st.dataframe(feature_df, use_container_width=True)

# Tab 2: SHAP Explanation
with tab2:
    st.subheader("SHAP Feature Importance")
    st.write("Shows how each feature contributes to the model prediction for this patient.")
    
    with st.spinner("Calculating SHAP values..."):
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test.iloc[patient_index:patient_index+1])
        base_value = explainer.expected_value
        
        # Create SHAP force plot
        fig, ax = plt.subplots(figsize=(12, 2))
        
        # Get feature importance for this patient
        feature_importance = pd.DataFrame({
            "Feature": X_test.columns,
            "Impact": np.abs(shap_values[0])
        }).sort_values("Impact", ascending=True).tail(10)
        
        ax.barh(feature_importance["Feature"], feature_importance["Impact"], color="steelblue")
        ax.set_xlabel("SHAP Impact (Absolute Value)")
        ax.set_title("Top 10 Features Contributing to Prediction")
        plt.tight_layout()
        st.pyplot(fig)
        
        # Fidelity check
        shap_sum = shap_values[0].sum() + base_value
        model_output = y_prob[patient_index]
        
        st.write("**Explanation Fidelity:**")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Model Prediction", f"{model_output:.4f}")
        with col2:
            st.metric("SHAP Reconstructed", f"{shap_sum:.4f}")
        with col3:
            st.metric("Difference", f"{abs(model_output - shap_sum):.4f}")

# Tab 3: LIME Explanation
with tab3:
    st.subheader("LIME Local Explanation")
    st.write("Explains the prediction for this specific patient using local surrogate model.")
    
    with st.spinner("Calculating LIME explanation..."):
        explainer_lime = lime.lime_tabular.LimeTabularExplainer(
            training_data=np.array(X_train),
            feature_names=X.columns,
            class_names=["Malignant", "Benign"],
            mode="classification"
        )
        
        exp = explainer_lime.explain_instance(
            X_test.iloc[patient_index].values,
            model.predict_proba,
            num_features=10
        )
        
        # Extract LIME explanations
        exp_list = exp.as_list()
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        features = [item[0] for item in exp_list]
        weights = [item[1] for item in exp_list]
        
        colors = ["red" if w < 0 else "green" for w in weights]
        ax.barh(features, weights, color=colors)
        ax.set_xlabel("Weight")
        ax.set_title("LIME Feature Contributions")
        plt.tight_layout()
        st.pyplot(fig)
        
        st.write("**Explanation Details:**")
        for feature, weight in exp_list:
            st.write(f"• {feature}: {weight:.4f}")

# Tab 4: Model Performance
with tab4:
    st.subheader("Model Performance Metrics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Classification Metrics:**")
        from sklearn.metrics import confusion_matrix, classification_report
        
        cm = confusion_matrix(y_test, y_pred)
        st.write(f"True Negatives: {cm[0,0]}")
        st.write(f"False Positives: {cm[0,1]}")
        st.write(f"False Negatives: {cm[1,0]}")
        st.write(f"True Positives: {cm[1,1]}")
    
    with col2:
        st.write("**Overall Metrics:**")
        report = classification_report(y_test, y_pred, output_dict=True)
        st.write(f"Precision: {report['1']['precision']:.3f}")
        st.write(f"Recall: {report['1']['recall']:.3f}")
        st.write(f"F1-Score: {report['1']['f1-score']:.3f}")

st.divider()
st.markdown("*This CDSS uses XGBoost with SHAP and LIME for explainability*")
