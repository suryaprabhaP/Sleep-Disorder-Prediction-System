import streamlit as st
import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
import os
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
try:
    from model import load_and_preprocess_data, train_and_select_model
except ImportError:
    pass

st.set_page_config(page_title="Sleep Disorder Predictor", page_icon="🌙", layout="wide")

# Inject Custom Modern CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif;
}

[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0a0f25 0%, #171d3d 100%);
    color: #edf2f7;
}

[data-testid="stSidebar"] {
    background: rgba(15, 23, 42, 0.6);
    backdrop-filter: blur(15px);
    border-right: 1px solid rgba(255, 255, 255, 0.05);
}

h1, h2, h3 {
    background: -webkit-linear-gradient(45deg, #8b5cf6, #3b82f6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
}

div[data-testid="stMetricValue"] {
    font-size: 2.2rem;
    color: #4ADE80;
    font-weight: 800;
}

div[data-testid="stMetricLabel"] {
    font-size: 1.1rem;
    color: #94A3B8;
}

.stButton>button {
    background: linear-gradient(90deg, #8b5cf6 0%, #3b82f6 100%);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 1.5rem;
    font-weight: 600;
    transition: all 0.3s ease;
    width: 100%;
}

.stButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 20px -10px rgba(139, 92, 246, 0.6);
    color: #fff;
    border: none;
}

/* Glassmorphism Card Style for containers */
.glass-card {
    background: rgba(255, 255, 255, 0.03);
    border-radius: 16px;
    border: 1px solid rgba(255, 255, 255, 0.05);
    padding: 24px;
    margin-bottom: 24px;
    box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
}

.result-card {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 100%);
    border-radius: 16px;
    padding: 30px;
    text-align: center;
    border: 1px solid rgba(139, 92, 246, 0.3);
    box-shadow: 0 10px 30px rgba(139, 92, 246, 0.2);
    animation: fadeIn 0.5s ease-out;
}

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

</style>
""", unsafe_allow_html=True)

# Load utilities
@st.cache_resource
def load_models():
    model_path = 'saved_models/best_model.pkl'
    if not os.path.exists(model_path):
        return None, None, None, None
    model = joblib.load(model_path)
    scaler = joblib.load('saved_models/scaler.pkl')
    encoders = joblib.load('saved_models/encoders.pkl')
    feature_names = joblib.load('saved_models/feature_names.pkl')
    return model, scaler, encoders, feature_names

@st.cache_data
def load_dataset():
    data_path = 'dataset/Sleep_health_and_lifestyle_dataset.csv'
    if os.path.exists(data_path):
        return pd.read_csv(data_path)
    return None

import matplotlib as mpl
mpl.rcParams.update({'text.color' : "white", 'axes.labelcolor' : "white", 'xtick.color': "white", 'ytick.color': "white"})

st.title("🌙 Advanced Sleep Disorder Prediction")
st.markdown("Leveraging Machine Learning to identify sleep anomalies and improve your lifestyle.")

app_mode = st.sidebar.radio("Navigation", ["Dashboard & EDA", "Prediciton System"])

model, scaler, encoders, feature_names = load_models()
df = load_dataset()

if app_mode == "Dashboard & EDA":
    st.markdown("### Exploratory Data Analysis & Model Metrics")
    
    if df is not None:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Records", len(df))
        col2.metric("Features", len(df.columns) - 1)
        
        disorders = df['Sleep Disorder'].value_counts()
        has_disorder = sum(disorders) - disorders.get('No Disorder', 0)
        col3.metric("Normal Sleepers", disorders.get('No Disorder', 0))
        col4.metric("Disorder Cases", has_disorder)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        tab1, tab2, tab3 = st.tabs(["Distributions", "Correlation", "Sleep Anomalies"])
        
        with tab1:
            st.markdown("#### Distribution of Sleep Duration and Stress Level")
            fig, ax = plt.subplots(1, 2, figsize=(14, 5))
            fig.patch.set_alpha(0)
            
            sns.histplot(data=df, x="Sleep Duration", hue="Sleep Disorder", kde=True, ax=ax[0], palette="magma")
            ax[0].set_facecolor('none')
            ax[0].set_title("Sleep Duration Distribution")
            
            sns.boxplot(data=df, x="Sleep Disorder", y="Stress Level", ax=ax[1], palette="viridis")
            ax[1].set_facecolor('none')
            ax[1].set_title("Stress Level vs Disorder")
            st.pyplot(fig)
            
        with tab2:
            st.markdown("#### Correlation Heatmap")
            fig2, ax2 = plt.subplots(figsize=(10, 6))
            fig2.patch.set_alpha(0)
            ax2.set_facecolor('none')
            # Select numeric columns
            numeric_df = df.select_dtypes(include=[np.number])
            sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax2)
            ax2.tick_params(axis='x', rotation=45)
            st.pyplot(fig2)
            
        with tab3:
            st.markdown("#### Sleep Disorder Frequencies")
            fig3, ax3 = plt.subplots(figsize=(8, 5))
            fig3.patch.set_alpha(0)
            ax3.set_facecolor('none')
            sns.countplot(data=df, x="Sleep Disorder", palette="rocket", ax=ax3)
            ax3.set_title("Count of Sleep Disorders")
            st.pyplot(fig3)
            
    else:
        st.warning("Dataset not found. Please run the model training pipeline first.")

elif app_mode == "Prediciton System":
    st.markdown("### Patient Profiling")
    
    if model is None or encoders is None:
        st.error("Model artifacts not found. Please run `python model.py` to train and save the model.")
    else:
        with st.form("prediction_form"):
            st.markdown("Fill out the patient details below:")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                age = st.number_input("Age", min_value=18, max_value=100, value=30)
                gender = st.selectbox("Gender", encoders['Gender'].classes_)
                occupation = st.selectbox("Occupation", encoders['Occupation'].classes_)
                bmi_cat = st.selectbox("BMI Category", ["Underweight", "Normal", "Overweight", "Obese"]) # encoders['BMI Category'].classes_
                
            with col2:
                sleep_dur = st.slider("Sleep Duration (hrs)", 4.0, 10.0, 7.0, 0.1)
                sleep_qual = st.slider("Quality of Sleep (1-10)", 1, 10, 6)
                stress = st.slider("Stress Level (1-10)", 1, 10, 5)
                activity = st.number_input("Physical Activity Level", 0, 100, 50)
                
            with col3:
                hr = st.number_input("Heart Rate (bpm)", 50, 120, 70)
                steps = st.number_input("Daily Steps", 1000, 20000, 5000)
                bp = st.text_input("Blood Pressure (Sys/Dia)", "120/80")
                
            submit = st.form_submit_button("Analyze & Predict")
            
        if submit:
            try:
                # Prepare single row dataframe
                input_dict = {
                    'Gender': gender,
                    'Age': age,
                    'Occupation': occupation,
                    'Sleep Duration': sleep_dur,
                    'Quality of Sleep': sleep_qual,
                    'Physical Activity Level': activity,
                    'Stress Level': stress,
                    'BMI Category': bmi_cat,
                    'Blood Pressure': bp,
                    'Heart Rate': hr,
                    'Daily Steps': steps
                }
                
                df_in = pd.DataFrame([input_dict])
                
                # Feat eng BP
                df_in[['Systolic_BP', 'Diastolic_BP']] = df_in['Blood Pressure'].str.split('/', n=1, expand=True).astype(int)
                df_in['BP_Difference'] = df_in['Systolic_BP'] - df_in['Diastolic_BP']
                df_in.drop('Blood Pressure', axis=1, inplace=True)
                
                # Encode Categoricals
                for col in ['Gender', 'Occupation', 'BMI Category']:
                    try:
                        df_in[col] = encoders[col].transform(df_in[col])
                    except ValueError:
                        df_in[col] = encoders[col].transform([encoders[col].classes_[0]])
                        
                df_in = df_in[feature_names]
                
                # Scale
                X_scaled = scaler.transform(df_in)
                
                # Predict
                pred_encoded = model.predict(X_scaled)
                pred_label = encoders['Sleep Disorder'].inverse_transform(pred_encoded)[0]
                
                prediction_color = "#4ADE80" if pred_label == 'No Disorder' else "#EF4444" if pred_label == 'Sleep Apnea' else "#F59E0B"
                disorder_text = "Healthy Sleep" if pred_label == "No Disorder" else pred_label
                
                st.markdown(f"""
                <div class="result-card">
                    <h2 style="color: white; margin-bottom:10px;">Diagnostic Result</h2>
                    <h1 style="color: {prediction_color}; font-size: 3.5rem; text-transform: uppercase;">{disorder_text}</h1>
                    <p style="color: #94A3B8;">Confidence model using Advanced {type(model).__name__}</p>
                </div>
                """, unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"Error processing prediction: {str(e)}")
