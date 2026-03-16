import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_breast_cancer
import joblib

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, 'static')
os.makedirs(STATIC_DIR, exist_ok=True)

print("Starting model training with Hyperparameter Tuning...")

# Define the parameter grid for RandomForest
rf_param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

# ---------------------------------------------------------
# 1. Breast Cancer Detection Model
# ---------------------------------------------------------
print("\n--- Training Breast Cancer Model ---")
data_cancer = load_breast_cancer()
X_cancer = pd.DataFrame(data_cancer.data, columns=data_cancer.feature_names)
y_cancer = data_cancer.target

top_features_cancer = ['mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness']
X_cancer_subset = X_cancer[top_features_cancer]
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_cancer_subset, y_cancer, test_size=0.2, random_state=42)

rf_cancer_base = RandomForestClassifier(random_state=42)
grid_search_cancer = GridSearchCV(estimator=rf_cancer_base, param_grid=rf_param_grid, cv=5, n_jobs=-1, verbose=1)
grid_search_cancer.fit(X_train_c, y_train_c)

rf_cancer_best = grid_search_cancer.best_estimator_
preds_c = rf_cancer_best.predict(X_test_c)
print(f"Breast Cancer Best Parameters: {grid_search_cancer.best_params_}")
print(f"Breast Cancer Optimized Accuracy: {accuracy_score(y_test_c, preds_c) * 100:.2f}%")

joblib.dump(rf_cancer_best, os.path.join(STATIC_DIR, 'Cancer_Mod.joblib'))
print("Saved optimized Cancer_Mod.joblib")


# ---------------------------------------------------------
# 2. Heart Disease Model (Real Dataset)
# ---------------------------------------------------------
print("\n--- Training Heart Disease Model ---")
url_heart = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
try:
    cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
    heart_data = pd.read_csv(url_heart, header=None, names=cols, na_values='?')
    
    # Drop rows with missing values (there are only a few '?' in Cleveland data)
    heart_data = heart_data.dropna()
    
    # Target is 0 (absence) or 1-4 (presence). Convert to binary: 0 (absence), 1 (presence)
    heart_data['target'] = (heart_data['target'] > 0).astype(int)
    
    X_heart = heart_data.drop('target', axis=1)
    y_heart = heart_data['target']
    
    X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(X_heart, y_heart, test_size=0.2, random_state=42)
    
    rf_heart_base = RandomForestClassifier(random_state=42)
    grid_search_heart = GridSearchCV(estimator=rf_heart_base, param_grid=rf_param_grid, cv=5, n_jobs=-1, verbose=1)
    grid_search_heart.fit(X_train_h, y_train_h)
    
    rf_heart_best = grid_search_heart.best_estimator_
    preds_h = rf_heart_best.predict(X_test_h)
    print(f"Heart Disease Best Parameters: {grid_search_heart.best_params_}")
    print(f"Heart Disease Optimized Accuracy: {accuracy_score(y_test_h, preds_h) * 100:.2f}%")
    
    joblib.dump(rf_heart_best, os.path.join(STATIC_DIR, 'Heart_Mod.joblib'))
    print("Saved optimized Heart_Mod.joblib (Real Data)")
except Exception as e:
    print(f"Failed to fetch or train heart disease dataset. Error: {e}")
    print("Generating synthetic heart data as fallback...")
    np.random.seed(42)
    n_samples = 300
    X_dummy_h = pd.DataFrame({
        'age': np.random.randint(29, 77, n_samples),
        'sex': np.random.randint(0, 2, n_samples),
        'cp': np.random.randint(0, 4, n_samples),
        'trestbps': np.random.randint(94, 200, n_samples),
        'chol': np.random.randint(126, 564, n_samples),
        'fbs': np.random.randint(0, 2, n_samples),
        'restecg': np.random.randint(0, 3, n_samples),
        'thalach': np.random.randint(71, 202, n_samples),
        'exang': np.random.randint(0, 2, n_samples),
        'oldpeak': np.random.uniform(0.0, 6.2, n_samples),
        'slope': np.random.randint(0, 3, n_samples),
        'ca': np.random.randint(0, 4, n_samples),
        'thal': np.random.choice([0, 1, 2, 3], size=n_samples)
    })
    y_dummy_h = np.random.randint(0, 2, n_samples)
    rf_heart_base = RandomForestClassifier(random_state=42)
    grid_search_heart = GridSearchCV(estimator=rf_heart_base, param_grid=rf_param_grid, cv=3, n_jobs=-1)
    grid_search_heart.fit(X_dummy_h, y_dummy_h)
    joblib.dump(grid_search_heart.best_estimator_, os.path.join(STATIC_DIR, 'Heart_Mod.joblib'))
    print("Saved optimized Fallback Heart_Mod.joblib")


# ---------------------------------------------------------
# 3. Mental Health Model (Synthetic Data)
# ---------------------------------------------------------
print("\n--- Training Mental Health Model ---")
np.random.seed(42)
n_samples = 1000

age = np.random.randint(18, 65, n_samples)
sleep_hours = np.random.normal(7, 1.5, n_samples).clip(3, 12)
stress_level = np.random.randint(1, 11, n_samples)
physical_activity = np.random.randint(0, 8, n_samples)
social = np.random.randint(0, 15, n_samples)

risk_score = (10 - sleep_hours) * 1.5 + stress_level * 2 + (7 - physical_activity) * 1.5 + (15 - social) * 0.5
risk_threshold = np.percentile(risk_score, 75)
y_mental = (risk_score >= risk_threshold).astype(int)

X_mental = pd.DataFrame({
    'age': age,
    'sleep_hours': sleep_hours,
    'stress_level': stress_level,
    'physical_activity_days': physical_activity,
    'social_interactions_per_week': social
})

X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(X_mental, y_mental, test_size=0.2, random_state=42)

rf_mental_base = RandomForestClassifier(random_state=42)
grid_search_mental = GridSearchCV(estimator=rf_mental_base, param_grid=rf_param_grid, cv=5, n_jobs=-1, verbose=1)
grid_search_mental.fit(X_train_m, y_train_m)

rf_mental_best = grid_search_mental.best_estimator_
preds_m = rf_mental_best.predict(X_test_m)
print(f"Mental Health Best Parameters: {grid_search_mental.best_params_}")
print(f"Mental Health Optimized Accuracy: {accuracy_score(y_test_m, preds_m) * 100:.2f}%")

joblib.dump(rf_mental_best, os.path.join(STATIC_DIR, 'Mental_Mod.joblib'))
print("Saved optimized Mental_Mod.joblib")

print("\nAll models trained and optimized versions saved to static/")
