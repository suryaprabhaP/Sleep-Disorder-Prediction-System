import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

def load_and_preprocess_data():
    dataset_path = 'dataset/Sleep_health_and_lifestyle_dataset.csv'
    if not os.path.exists(dataset_path):
        raise Exception(f"Dataset not found at {dataset_path}")
        
    df = pd.read_csv(dataset_path)
    print("Dataset loaded natively.")
    print(df.info())
    print(df.head())
    
    # Missing values
    df.fillna(method='ffill', inplace=True)
    
    # 5. Feature Engineering: Blood pressure
    if 'Blood Pressure' in df.columns:
        df[['Systolic_BP', 'Diastolic_BP']] = df['Blood Pressure'].str.split('/', n=1, expand=True).astype(int)
        df['BP_Difference'] = df['Systolic_BP'] - df['Diastolic_BP']
        df.drop('Blood Pressure', axis=1, inplace=True)
        
    # Drop irrelevant
    if 'Person ID' in df.columns:
        df.drop('Person ID', axis=1, inplace=True)
        
    # Encoding categorical
    # Save encoders for later use
    encoders = {}
    categorical_cols = ['Gender', 'Occupation', 'BMI Category']
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
        
    # Encoding target
    target_encoder = LabelEncoder()
    df['Sleep Disorder'] = target_encoder.fit_transform(df['Sleep Disorder'])
    encoders['Sleep Disorder'] = target_encoder
    
    target_names = target_encoder.classes_
    print(f"Target classes: {target_names}")
    
    # Outlier detection (simple IQR approach for 'Heart Rate' as an example)
    Q1 = df['Heart Rate'].quantile(0.25)
    Q3 = df['Heart Rate'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df['Heart Rate'] = np.clip(df['Heart Rate'], lower_bound, upper_bound)
    
    X = df.drop('Sleep Disorder', axis=1)
    y = df['Sleep Disorder']
    
    # Save feature names
    feature_names = X.columns.tolist()
    
    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Handle Imbalanced dataset
    print(f"Original class distribution:\n{y.value_counts()}")
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_scaled, y)
    print(f"Resampled class distribution:\n{pd.Series(y_resampled).value_counts()}")
    
    return X_resampled, y_resampled, scaler, encoders, feature_names, df

def train_and_select_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
    }
    
    best_model = None
    best_accuracy = 0
    best_model_name = ""
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"--- {name} ---")
        print(f"Accuracy: {acc:.4f}")
        print(classification_report(y_test, y_pred))
        
        if acc > best_accuracy:
            best_accuracy = acc
            best_model = model
            best_model_name = name
            
    print(f"Selected Best Model: {best_model_name} with Accuracy: {best_accuracy:.4f}")
    return best_model

def save_artifacts(model, scaler, encoders, feature_names):
    os.makedirs('saved_models', exist_ok=True)
    joblib.dump(model, 'saved_models/best_model.pkl')
    joblib.dump(scaler, 'saved_models/scaler.pkl')
    joblib.dump(encoders, 'saved_models/encoders.pkl')
    joblib.dump(feature_names, 'saved_models/feature_names.pkl')
    print("Model and preprocessing objects saved in 'saved_models' directory.")

def predict(input_data):
    # Load artifacts
    model = joblib.load('saved_models/best_model.pkl')
    scaler = joblib.load('saved_models/scaler.pkl')
    encoders = joblib.load('saved_models/encoders.pkl')
    feature_names = joblib.load('saved_models/feature_names.pkl')
    
    # Process inputs match exactly with initial df
    df_input = pd.DataFrame([input_data])
    
    # Feature Engineering
    if 'Blood Pressure' in df_input.columns:
        df_input[['Systolic_BP', 'Diastolic_BP']] = df_input['Blood Pressure'].str.split('/', n=1, expand=True).astype(int)
        df_input['BP_Difference'] = df_input['Systolic_BP'] - df_input['Diastolic_BP']
        df_input.drop('Blood Pressure', axis=1, inplace=True)
        
    if 'Person ID' in df_input.columns:
        df_input.drop('Person ID', axis=1, inplace=True)
        
    for col in ['Gender', 'Occupation', 'BMI Category']:
        # Handle unrecognized labels during prediction
        try:
            df_input[col] = encoders[col].transform(df_input[col])
        except ValueError:
            # Simple fallback if a new occupation is provided
            df_input[col] = encoders[col].transform([encoders[col].classes_[0]])

    df_input = df_input[feature_names]
    
    # Scale
    X_scaled = scaler.transform(df_input)
    
    # Predict
    pred = model.predict(X_scaled)
    target_encoder = encoders['Sleep Disorder']
    return target_encoder.inverse_transform(pred)[0]

if __name__ == "__main__":
    X, y, scaler, encoders, feature_names, df = load_and_preprocess_data()
    model = train_and_select_model(X, y)
    save_artifacts(model, scaler, encoders, feature_names)
