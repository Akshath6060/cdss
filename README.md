# Clinical Decision Support System (CDSS)

An **Explainable AI** application for cancer risk assessment using machine learning with SHAP and LIME interpretability techniques.

## 🏥 Features

- **XGBoost Classification Model**: High-performance gradient boosting for cancer risk prediction
- **SHAP Explanations**: Feature importance and prediction reconstruction with TreeExplainer
- **LIME Explanations**: Local interpretable model-agnostic explanations for individual predictions
- **Streamlit UI**: Interactive web interface for patient analysis and model exploration
- **Performance Metrics**: Accuracy, AUC, precision, recall, and F1-score tracking

## 📊 Dataset

Uses the **Breast Cancer Wisconsin (Diagnostic)** dataset with:
- 569 samples
- 30 features (tumor characteristics)
- Binary classification (Benign/Malignant)

## 🚀 Getting Started

### Prerequisites
- Python 3.12+
- pip

### Installation

1. **Clone the repository**:
```bash
git clone https://github.com/Akshath6060/cdss.git
cd cdss
```

2. **Create a virtual environment**:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

### Running the Application

Start the Streamlit UI:
```bash
streamlit run cdss_ui.py
```

The app will be available at `http://localhost:8501`

### Running the Original Script

```bash
python cdss.py
```

## 📁 Project Structure

```
├── cdss.py              # Original clinical CDSS script
├── cdss_ui.py           # Streamlit web interface
├── .gitignore           # Git ignore rules
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## 🔧 Dependencies

- **numpy**: Numerical computing
- **pandas**: Data manipulation and analysis
- **scikit-learn**: Machine learning utilities
- **xgboost**: Gradient boosting classifier
- **shap**: SHAP values for model interpretability
- **lime**: LIME for local explanations
- **matplotlib**: Data visualization
- **streamlit**: Web UI framework

## 📖 How to Use the UI

### 1. **Patient Analysis Tab**
   - Select a patient using the slider
   - View prediction result and confidence score
   - Explore top patient features

### 2. **SHAP Explanation Tab**
   - See feature importance for the selected patient
   - Check explanation fidelity (how well SHAP reconstructs model output)

### 3. **LIME Explanation Tab**
   - Get local interpretable explanations
   - Understand feature contributions to the prediction

### 4. **Model Performance Tab**
   - View overall model metrics
   - Check confusion matrix and classification scores

## 📊 Model Performance

- **Accuracy**: ~96%
- **AUC**: ~0.99
- **Model Type**: XGBoost Classifier

## 🎯 Clinical Explainability

This system demonstrates how AI models can be made interpretable in healthcare:
- **SHAP**: Explains global and local feature importance
- **LIME**: Provides local approximations for any prediction
- **Fidelity Check**: Ensures explanations are faithful to model decisions

## 🔐 Important Notes

This is a demonstration/educational project. For clinical use:
- ⚠️ Validate on clinical datasets
- ⚠️ Ensure HIPAA/regulatory compliance
- ⚠️ Obtain proper medical validation
- ⚠️ Integrate with clinical workflows properly

## 📝 License

MIT License

## 👨‍💻 Author

Akshath
- Email: okakshath123@gmail.com
- GitHub: [@Akshath6060](https://github.com/Akshath6060)

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first.

## 📚 References

- [SHAP Documentation](https://shap.readthedocs.io/)
- [LIME Documentation](https://github.com/marcotcr/lime)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)
