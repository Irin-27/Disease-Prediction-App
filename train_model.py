"""
train_model.py
==============
Run this script ONCE locally to:
  1. Load and explore the Pima Indians Diabetes dataset
  2. Clean and engineer features
  3. Train Logistic Regression AND Random Forest
  4. Compare both models
  5. Save the best model + scaler as .pkl files

After running this, you'll have:
  - model.pkl       (the trained ML model)
  - scaler.pkl      (the StandardScaler used during training)

These .pkl files are loaded by app.py (Streamlit UI).

INTERVIEW EXPLANATION:
  "I trained two models offline, serialized them with pickle,
   and the Streamlit app just loads them at startup — 
   so users get instant predictions without re-training every time."
"""

import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score
)

# ─────────────────────────────────────────────
# STEP 1 — LOAD DATA
# ─────────────────────────────────────────────
# Download from: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
# Save as diabetes.csv in the same folder as this script.

print("=" * 55)
print("  Diabetes Prediction — Model Training Pipeline")
print("=" * 55)

df = pd.read_csv("diabetes.csv")

print(f"\n[1] Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"    Columns: {list(df.columns)}")
print(f"\n    Class distribution:")
print(df["Outcome"].value_counts().to_string())
print(f"    → {df['Outcome'].mean()*100:.1f}% diabetic")

# ─────────────────────────────────────────────
# STEP 2 — EDA (Exploratory Data Analysis)
# ─────────────────────────────────────────────
# INTERVIEW: "EDA means understanding your data before modeling.
#  I check for missing values, outliers, class imbalance,
#  and correlations so I know what to clean."

print("\n[2] EDA — Basic statistics")
print(df.describe().round(2).to_string())

# The Pima dataset uses 0 as a placeholder for missing values
# in columns where 0 is biologically impossible.
zero_not_valid = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
print(f"\n    Zero-value counts (biologically impossible zeros = missing data):")
for col in zero_not_valid:
    n_zeros = (df[col] == 0).sum()
    print(f"    {col:20s}: {n_zeros} zeros ({n_zeros/len(df)*100:.1f}%)")

# ─────────────────────────────────────────────
# STEP 3 — FEATURE ENGINEERING / DATA CLEANING
# ─────────────────────────────────────────────
# INTERVIEW: "Feature engineering means improving the data
#  quality so the model can learn better patterns.
#  Here I replace impossible zero-values with the median
#  of that column — a simple but effective imputation strategy."

print("\n[3] Feature Engineering — replacing 0s with column medians")
for col in zero_not_valid:
    median_val = df[col].replace(0, np.nan).median()
    df[col] = df[col].replace(0, median_val)
    print(f"    {col:20s}: zeros → median {median_val:.1f}")

# Feature / target split
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

feature_names = list(X.columns)
print(f"\n    Features used: {feature_names}")

# Train / test split — 80% train, 20% test
# INTERVIEW: "I split data so the model never sees test data during training.
#  This gives an honest estimate of real-world performance."
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n    Train size: {len(X_train)} | Test size: {len(X_test)}")

# Scale features — Logistic Regression needs this
# INTERVIEW: "StandardScaler transforms features to mean=0, std=1.
#  Logistic Regression is sensitive to feature scale —
#  without scaling, a feature like Insulin (range 0–800)
#  would dominate over Age (range 21–81)."
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit ON train only!
X_test_scaled  = scaler.transform(X_test)         # apply same scale to test

# ─────────────────────────────────────────────
# STEP 4 — TRAIN & COMPARE MODELS
# ─────────────────────────────────────────────
print("\n[4] Training models...")
print("-" * 55)

# --- Model A: Logistic Regression ---
# INTERVIEW: "Logistic Regression applies a sigmoid function to a linear
#  combination of features to output a probability between 0 and 1.
#  It's fast, interpretable, and great as a baseline."
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)
lr_preds = lr.predict(X_test_scaled)
lr_proba = lr.predict_proba(X_test_scaled)[:, 1]

lr_acc  = accuracy_score(y_test, lr_preds)
lr_auc  = roc_auc_score(y_test, lr_proba)
lr_cv   = cross_val_score(lr, X_train_scaled, y_train, cv=5, scoring="accuracy").mean()

print(f"\n  Logistic Regression")
print(f"    Accuracy  : {lr_acc*100:.2f}%")
print(f"    ROC-AUC   : {lr_auc:.4f}")
print(f"    CV Acc (5-fold): {lr_cv*100:.2f}%")

# --- Model B: Random Forest ---
# INTERVIEW: "Random Forest builds many Decision Trees on random subsets
#  of the data and features, then votes on the final prediction.
#  It handles non-linear relationships and is usually more accurate
#  than Logistic Regression, but less interpretable."
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_scaled, y_train)    # RF doesn't need scaling but we do it for consistency
rf_preds = rf.predict(X_test_scaled)
rf_proba = rf.predict_proba(X_test_scaled)[:, 1]

rf_acc  = accuracy_score(y_test, rf_preds)
rf_auc  = roc_auc_score(y_test, rf_proba)
rf_cv   = cross_val_score(rf, X_train_scaled, y_train, cv=5, scoring="accuracy").mean()

print(f"\n  Random Forest")
print(f"    Accuracy  : {rf_acc*100:.2f}%")
print(f"    ROC-AUC   : {rf_auc:.4f}")
print(f"    CV Acc (5-fold): {rf_cv*100:.2f}%")

# --- Feature Importance (Random Forest gives this for free) ---
print(f"\n  Feature Importances (Random Forest):")
importances = pd.Series(rf.feature_importances_, index=feature_names)
importances = importances.sort_values(ascending=False)
for feat, imp in importances.items():
    bar = "█" * int(imp * 50)
    print(f"    {feat:25s} {imp:.3f}  {bar}")

# ─────────────────────────────────────────────
# STEP 5 — SELECT BEST MODEL AND SAVE
# ─────────────────────────────────────────────
print("\n[5] Model Comparison Summary")
print("-" * 55)
print(f"  {'Model':25s} {'Accuracy':>10} {'ROC-AUC':>10} {'CV Acc':>10}")
print(f"  {'Logistic Regression':25s} {lr_acc*100:>9.2f}% {lr_auc:>10.4f} {lr_cv*100:>9.2f}%")
print(f"  {'Random Forest':25s} {rf_acc*100:>9.2f}% {rf_auc:>10.4f} {rf_cv*100:>9.2f}%")

# Pick winner by ROC-AUC (better metric than accuracy for imbalanced data)
# INTERVIEW: "I use ROC-AUC instead of just accuracy because the dataset
#  is imbalanced (65% non-diabetic). A model that always predicts 'No'
#  would get 65% accuracy but ROC-AUC would reveal it's useless."
best_model_name = "Random Forest" if rf_auc >= lr_auc else "Logistic Regression"
best_model      = rf if rf_auc >= lr_auc else lr
best_acc        = rf_acc if rf_auc >= lr_auc else lr_acc

print(f"\n  Winner: {best_model_name} (ROC-AUC = {max(rf_auc, lr_auc):.4f})")

# Save the model and scaler
with open("model.pkl", "wb") as f:
    pickle.dump(best_model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Save metadata (used by Streamlit for display)
model_metadata = {
    "model_name"    : best_model_name,
    "accuracy"      : round(best_acc * 100, 2),
    "roc_auc"       : round(max(rf_auc, lr_auc), 4),
    "feature_names" : feature_names,
    "lr_accuracy"   : round(lr_acc * 100, 2),
    "rf_accuracy"   : round(rf_acc * 100, 2),
    "lr_auc"        : round(lr_auc, 4),
    "rf_auc"        : round(rf_auc, 4),
    "feature_importances": importances.round(3).to_dict()
}
with open("model_metadata.pkl", "wb") as f:
    pickle.dump(model_metadata, f)

print("\n  Files saved:")
print("    model.pkl          ← trained model")
print("    scaler.pkl         ← fitted StandardScaler")
print("    model_metadata.pkl ← stats for the UI")
print("\n  ✓ Training complete! Run: streamlit run app.py")
print("=" * 55)
