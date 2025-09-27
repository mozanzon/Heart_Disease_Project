import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import os
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Heart Disease Prediction System",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        color: #1f77b4;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .prediction-result {
        font-size: 1.5rem;
        font-weight: bold;
        text-align: center;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .high-risk {
        background-color: #ffebee;
        color: #c62828;
        border: 2px solid #ef5350;
    }
    .low-risk {
        background-color: #e8f5e8;
        color: #2e7d32;
        border: 2px solid #4caf50;
    }
    .info-box {
        background-color: #e3f2fd;
        padding: 1rem;
        border-left: 4px solid #2196f3;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load preprocessed data and model results"""
    try:
        # Load sample data for visualization
        X_train = pd.read_csv('data/processed/X_train_standard.csv')
        X_test = pd.read_csv('data/processed/X_test_standard.csv')
        y_train = pd.read_csv('data/processed/y_train.csv')['target']
        y_test = pd.read_csv('data/processed/y_test.csv')['target']
        
        # Load original data for feature analysis
        original_data = pd.read_csv('data/processed/heart_disease_processed.csv')
        
        return X_train, X_test, y_train, y_test, original_data
    except FileNotFoundError:
        st.error("Data files not found. Please ensure the data preprocessing has been completed.")
        return None, None, None, None, None

@st.cache_resource
def load_models():
    """Load trained models"""
    models = {}
    model_dir = 'models/optimized/'
    
    try:
        # Try to load the best model
        if os.path.exists('results/best_model.pkl'):
            models['Best Model'] = joblib.load('results/best_model.pkl')
        
        # Load other models if available
        model_files = {
            'Logistic Regression': 'logisticregression_optimized.pkl',
            'Random Forest': 'randomforest_optimized.pkl',
            'SVM': 'svm_optimized.pkl',
            'Decision Tree': 'decisiontree_optimized.pkl'
        }
        
        for name, filename in model_files.items():
            filepath = os.path.join(model_dir, filename)
            if os.path.exists(filepath):
                models[name] = joblib.load(filepath)
    
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
    
    return models

@st.cache_resource
def load_scalers():
    """Load preprocessing scalers"""
    try:
        standard_scaler = joblib.load('models/preprocessing/standard_scaler.pkl')
        minmax_scaler = joblib.load('models/preprocessing/minmax_scaler.pkl')
        return standard_scaler, minmax_scaler
    except FileNotFoundError:
        st.warning("Scalers not found. Using default scalers.")
        return StandardScaler(), MinMaxScaler()

@st.cache_data
def load_results():
    """Load model results and analysis"""
    try:
        # Load hyperparameter tuning results
        with open('results/hyperparameter_tuning_results.json', 'r') as f:
            hp_results = json.load(f)
        
        # Load model comparison
        comparison_df = pd.read_csv('results/final_model_comparison.csv', index_col=0)
        
        return hp_results, comparison_df
    except FileNotFoundError:
        st.warning("Results files not found. Some analysis features may be limited.")
        return None, None

def create_feature_input_form():
    """Create input form for heart disease prediction"""
    st.subheader("🔍 Patient Information Input")
    
    # Organize inputs in columns
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.write("**📊 Basic Information**")
        age = st.slider("Age", min_value=20, max_value=100, value=50, help="Patient's age in years")
        sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
        cp = st.selectbox("Chest Pain Type", 
                         options=[0, 1, 2, 3], 
                         format_func=lambda x: {0: "Typical Angina", 1: "Atypical Angina", 
                                               2: "Non-anginal Pain", 3: "Asymptomatic"}[x])
        
    with col2:
        st.write("**💉 Medical Measurements**")
        trestbps = st.slider("Resting Blood Pressure (mm Hg)", min_value=80, max_value=200, value=120)
        chol = st.slider("Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", 
                          options=[0, 1], 
                          format_func=lambda x: "No" if x == 0 else "Yes")
        restecg = st.selectbox("Resting ECG Results", 
                              options=[0, 1, 2], 
                              format_func=lambda x: {0: "Normal", 1: "ST-T Abnormality", 
                                                    2: "Left Ventricular Hypertrophy"}[x])
    
    with col3:
        st.write("**🏃 Exercise & Heart**")
        thalach = st.slider("Maximum Heart Rate Achieved", min_value=60, max_value=220, value=150)
        exang = st.selectbox("Exercise Induced Angina", 
                            options=[0, 1], 
                            format_func=lambda x: "No" if x == 0 else "Yes")
        oldpeak = st.slider("ST Depression Induced by Exercise", min_value=0.0, max_value=7.0, value=1.0, step=0.1)
        slope = st.selectbox("Slope of Peak Exercise ST Segment", 
                            options=[0, 1, 2], 
                            format_func=lambda x: {0: "Upsloping", 1: "Flat", 2: "Downsloping"}[x])
        ca = st.selectbox("Number of Major Vessels Colored by Fluoroscopy", options=[0, 1, 2, 3])
        thal = st.selectbox("Thalassemia", 
                           options=[0, 1, 2], 
                           format_func=lambda x: {0: "Normal", 1: "Fixed Defect", 2: "Reversible Defect"}[x])
    
    # Create feature vector
    features = np.array([age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal])
    
    return features

def make_prediction(features, models, scaler):
    """Make predictions using loaded models"""
    if not models:
        st.error("No models available for prediction.")
        return None
    
    # Scale features
    features_scaled = scaler.transform([features])
    
    predictions = {}
    probabilities = {}
    
    for name, model in models.items():
        try:
            pred = model.predict(features_scaled)[0]
            if hasattr(model, 'predict_proba'):
                prob = model.predict_proba(features_scaled)[0]
                probabilities[name] = {
                    'No Disease': prob[0],
                    'Heart Disease': prob[1]
                }
            else:
                probabilities[name] = {'No Disease': 1-pred, 'Heart Disease': pred}
            
            predictions[name] = pred
        except Exception as e:
            st.error(f"Error making prediction with {name}: {str(e)}")
    
    return predictions, probabilities

def display_prediction_results(predictions, probabilities):
    """Display prediction results with styling"""
    if not predictions:
        return
    
    st.subheader("🎯 Prediction Results")
    
    # Get the best model prediction (or first available)
    best_model_name = list(predictions.keys())[0]
    best_prediction = predictions[best_model_name]
    best_probability = probabilities[best_model_name]['Heart Disease']
    
    # Display main prediction
    if best_prediction == 1:
        st.markdown(f"""
        <div class="prediction-result high-risk">
            ⚠️ HIGH RISK: Heart Disease Detected<br>
            Probability: {best_probability:.1%}
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="info-box">
        <strong>⚕️ Recommendation:</strong> Please consult with a healthcare professional immediately 
        for further evaluation and appropriate medical care.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="prediction-result low-risk">
            ✅ LOW RISK: No Heart Disease Detected<br>
            Probability of No Disease: {1-best_probability:.1%}
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="info-box">
        <strong>💚 Recommendation:</strong> Continue maintaining a healthy lifestyle. 
        Regular check-ups with your healthcare provider are still recommended.
        </div>
        """, unsafe_allow_html=True)
    
    # Show all model predictions
    st.write("**📊 Detailed Model Predictions:**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Prediction comparison
        pred_df = pd.DataFrame([
            {'Model': name, 
             'Prediction': 'Heart Disease' if pred == 1 else 'No Disease',
             'Confidence': probabilities[name]['Heart Disease'] if pred == 1 else probabilities[name]['No Disease']}
            for name, pred in predictions.items()
        ])
        
        st.dataframe(pred_df, use_container_width=True)
    
    with col2:
        # Probability visualization
        fig = go.Figure()
        
        models = list(probabilities.keys())
        heart_disease_probs = [probabilities[model]['Heart Disease'] for model in models]
        
        fig.add_trace(go.Bar(
            x=models,
            y=heart_disease_probs,
            name='Heart Disease Probability',
            marker_color='red',
            opacity=0.7
        ))
        
        fig.update_layout(
            title="Heart Disease Probability by Model",
            xaxis_title="Model",
            yaxis_title="Probability",
            yaxis=dict(range=[0, 1]),
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)

def create_data_visualization(original_data):
    """Create data visualization dashboard"""
    st.header("📊 Heart Disease Data Analysis")
    
    if original_data is None:
        st.error("No data available for visualization.")
        return
    
    # Summary statistics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Patients", len(original_data))
    with col2:
        heart_disease_count = original_data['target'].sum()
        st.metric("Heart Disease Cases", heart_disease_count)
    with col3:
        prevalence = heart_disease_count / len(original_data) * 100
        st.metric("Disease Prevalence", f"{prevalence:.1f}%")
    with col4:
        avg_age = original_data['age'].mean()
        st.metric("Average Age", f"{avg_age:.1f} years")
    
    # Visualizations
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Distribution", "🔍 Correlations", "👥 Demographics", "📊 Risk Factors"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            # Age distribution
            fig = px.histogram(original_data, x='age', color='target', 
                             title="Age Distribution by Heart Disease Status",
                             labels={'target': 'Heart Disease'})
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Cholesterol distribution
            fig = px.box(original_data, x='target', y='chol', 
                        title="Cholesterol Levels by Heart Disease Status")
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        # Correlation heatmap
        numeric_cols = original_data.select_dtypes(include=[np.number]).columns
        corr_matrix = original_data[numeric_cols].corr()
        
        fig = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                       title="Feature Correlation Matrix")
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        col1, col2 = st.columns(2)
        
        with col1:
            # Sex distribution
            sex_counts = original_data.groupby(['sex', 'target']).size().reset_index(name='count')
            fig = px.bar(sex_counts, x='sex', y='count', color='target',
                        title="Heart Disease by Gender",
                        labels={'sex': 'Gender (0=Female, 1=Male)', 'target': 'Heart Disease'})
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Chest pain type distribution
            cp_counts = original_data.groupby(['cp', 'target']).size().reset_index(name='count')
            fig = px.bar(cp_counts, x='cp', y='count', color='target',
                        title="Heart Disease by Chest Pain Type",
                        labels={'cp': 'Chest Pain Type', 'target': 'Heart Disease'})
            st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        col1, col2 = st.columns(2)
        
        with col1:
            # Exercise induced angina
            exang_counts = original_data.groupby(['exang', 'target']).size().reset_index(name='count')
            fig = px.pie(exang_counts[exang_counts['exang']==1], values='count', names='target',
                        title="Heart Disease Distribution in Patients with Exercise Angina")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Blood pressure vs heart rate
            fig = px.scatter(original_data, x='trestbps', y='thalach', color='target',
                           title="Blood Pressure vs Maximum Heart Rate",
                           labels={'trestbps': 'Resting Blood Pressure', 
                                  'thalach': 'Max Heart Rate',
                                  'target': 'Heart Disease'})
            st.plotly_chart(fig, use_container_width=True)

def show_model_performance(hp_results, comparison_df):
    """Show model performance analysis"""
    st.header("🏆 Model Performance Analysis")
    
    if hp_results is None or comparison_df is None:
        st.warning("Performance data not available.")
        return
    
    # Best model info
    best_model = hp_results['optimization_summary']['best_model']
    best_score = hp_results['optimization_summary']['best_roc_auc']
    
    st.subheader(f"🥇 Best Performing Model: {best_model}")
    st.metric("Best ROC-AUC Score", f"{best_score:.4f}")
    
    # Model comparison
    st.subheader("📊 Model Comparison")
    
    # Performance metrics
    metrics_to_show = ['test_accuracy', 'test_precision', 'test_recall', 'test_f1', 'test_roc_auc']
    
    if all(col in comparison_df.columns for col in metrics_to_show):
        # Bar chart of performance metrics
        fig = go.Figure()
        
        for metric in metrics_to_show:
            fig.add_trace(go.Bar(
                name=metric.replace('test_', '').title(),
                x=comparison_df.index,
                y=comparison_df[metric],
                opacity=0.8
            ))
        
        fig.update_layout(
            title="Model Performance Comparison",
            xaxis_title="Models",
            yaxis_title="Score",
            barmode='group',
            yaxis=dict(range=[0, 1])
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Performance table
        st.subheader("📋 Detailed Performance Metrics")
        display_df = comparison_df[metrics_to_show].round(4)
        st.dataframe(display_df, use_container_width=True)

def main():
    """Main Streamlit application"""
    st.markdown('<h1 class="main-header">❤️ Heart Disease Prediction System</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    This application uses machine learning models to predict the likelihood of heart disease based on patient characteristics.
    Please note that this is for educational purposes only and should not replace professional medical advice.
    </div>
    """, unsafe_allow_html=True)
    
    # Load data and models
    with st.spinner("Loading data and models..."):
        X_train, X_test, y_train, y_test, original_data = load_data()
        models = load_models()
        standard_scaler, minmax_scaler = load_scalers()
        hp_results, comparison_df = load_results()
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Choose a section:", 
                           ["🔮 Prediction", "📊 Data Analysis", "🏆 Model Performance"])
    
    if page == "🔮 Prediction":
        # Prediction interface
        features = create_feature_input_form()
        
        if st.button("🎯 Predict Heart Disease Risk", type="primary"):
            if models:
                with st.spinner("Making prediction..."):
                    predictions, probabilities = make_prediction(features, models, standard_scaler)
                    display_prediction_results(predictions, probabilities)
            else:
                st.error("No models available. Please ensure models are trained and saved.")
        
        # Feature importance (if available)
        if models and 'Random Forest' in models:
            st.subheader("🔍 Feature Importance")
            rf_model = models['Random Forest']
            if hasattr(rf_model, 'feature_importances_'):
                feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                               'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
                importance_df = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': rf_model.feature_importances_
                }).sort_values('Importance', ascending=True)
                
                fig = px.bar(importance_df, x='Importance', y='Feature', orientation='h',
                           title="Feature Importance (Random Forest)")
                st.plotly_chart(fig, use_container_width=True)
    
    elif page == "📊 Data Analysis":
        create_data_visualization(original_data)
    
    elif page == "🏆 Model Performance":
        show_model_performance(hp_results, comparison_df)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
        <p>❤️ Heart Disease Prediction System | Built with Streamlit & Machine Learning</p>
        <p><em>For educational purposes only. Please consult healthcare professionals for medical advice.</em></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()