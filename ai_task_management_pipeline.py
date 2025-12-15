# ==========================================================
# Conversational & Predictive AI Task Management System
# EDA + Multi-Model Training (Single File)
# ==========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from scipy.sparse import hstack

# ==========================================================
# PART 1: LOAD DATA
# ==========================================================

df = pd.read_csv("ai_task_management_dataset_3000.csv")

print("\n--- DATA LOADED ---")
print(df.head())
print(df.info())

# ==========================================================
# PART 2: EDA (PURPOSE-DRIVEN)
# ==========================================================

print("\n--- EDA: BASIC CHECKS ---")
print("Missing values:\n", df.isnull().sum())

print("\n--- EDA: CATEGORY DISTRIBUTION ---")
print(df['category'].value_counts())

print("\n--- EDA: PRIORITY VS RISK ---")
print(df.groupby('priority')['risk_of_delay'].mean())

print("\n--- EDA: WORKLOAD VS RISK ---")
print(df.groupby(pd.cut(df['user_workload'], bins=[0,5,10,15]))['risk_of_delay'].mean())

df['text_length'] = df['task_description'].apply(len)
print("\n--- EDA: TEXT LENGTH STATS ---")
print(df['text_length'].describe())

# Optional visualization (minimal)
plt.figure(figsize=(8,5))
sns.countplot(y='category', data=df, order=df['category'].value_counts().index)
plt.title("Task Category Distribution")
plt.show()

# ==========================================================
# PART 3: FEATURE ENGINEERING
# ==========================================================

category_encoder = LabelEncoder()
priority_encoder = LabelEncoder()

df['category_enc'] = category_encoder.fit_transform(df['category'])
df['priority_enc'] = priority_encoder.fit_transform(df['priority'])

tfidf = TfidfVectorizer(
    max_features=1500,
    stop_words='english'
)

X_text = tfidf.fit_transform(df['task_description'])

X_priority_numeric = df[['user_workload', 'urgency_score']].values
X_risk_numeric = df[['user_workload', 'days_to_deadline', 'priority_enc']].values

# ==========================================================
# PART 4: MODEL 1 — TASK CATEGORY CLASSIFICATION (MULTI-MODEL)
# ==========================================================

Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X_text, df['category_enc'],
    test_size=0.25, random_state=42, stratify=df['category_enc']
)

models_category = {
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
    "XGBoost": XGBClassifier(eval_metric='mlogloss', random_state=42)
}

print("\n--- CATEGORY CLASSIFICATION RESULTS ---")
best_cat_model = None
best_cat_acc = 0

for name, model in models_category.items():
    model.fit(Xc_train, yc_train)
    preds = model.predict(Xc_test)
    acc = accuracy_score(yc_test, preds)

    print(f"\n{name} Accuracy: {acc:.4f}")
    print(classification_report(
        category_encoder.inverse_transform(yc_test),
        category_encoder.inverse_transform(preds)
    ))

    if acc > best_cat_acc:
        best_cat_acc = acc
        best_cat_model = model

print(f"\n✅ Selected Category Model: {type(best_cat_model).__name__}")

# ==========================================================
# PART 5: MODEL 2 — PRIORITY PREDICTION (MULTI-MODEL)
# ==========================================================

Xp = hstack([X_text, X_priority_numeric])

Xp_train, Xp_test, yp_train, yp_test = train_test_split(
    Xp, df['priority_enc'],
    test_size=0.25, random_state=42, stratify=df['priority_enc']
)

models_priority = {
    "RandomForest": RandomForestClassifier(n_estimators=250, max_depth=10, random_state=42),
    "XGBoost": XGBClassifier(eval_metric='mlogloss', random_state=42)
}

print("\n--- PRIORITY PREDICTION RESULTS ---")
best_priority_model = None
best_priority_acc = 0

for name, model in models_priority.items():
    model.fit(Xp_train, yp_train)
    preds = model.predict(Xp_test)
    acc = accuracy_score(yp_test, preds)

    print(f"\n{name} Accuracy: {acc:.4f}")
    print(classification_report(
        priority_encoder.inverse_transform(yp_test),
        priority_encoder.inverse_transform(preds)
    ))

    if acc > best_priority_acc:
        best_priority_acc = acc
        best_priority_model = model

print(f"\n✅ Selected Priority Model: {type(best_priority_model).__name__}")

# ==========================================================
# PART 6: MODEL 3 — DEADLINE RISK PREDICTION (MULTI-MODEL)
# ==========================================================

Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_risk_numeric, df['missed_deadline'],
    test_size=0.25, random_state=42, stratify=df['missed_deadline']
)

models_risk = {
    "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42),
    "XGBoost": XGBClassifier(eval_metric='logloss', random_state=42)
}

print("\n--- DEADLINE RISK MODEL RESULTS ---")
best_risk_model = None
best_auc = 0

for name, model in models_risk.items():
    model.fit(Xr_train, yr_train)
    preds = model.predict(Xr_test)
    probs = model.predict_proba(Xr_test)[:,1]
    auc = roc_auc_score(yr_test, probs)

    print(f"\n{name} ROC-AUC: {auc:.4f}")
    print(classification_report(yr_test, preds))

    if auc > best_auc:
        best_auc = auc
        best_risk_model = model

print(f"\n✅ Selected Risk Model: {type(best_risk_model).__name__}")

# ==========================================================
# PART 7: FINAL INFERENCE PIPELINE
# ==========================================================

def analyze_new_task(task_description, workload, urgency, days_left):
    text_vec = tfidf.transform([task_description])

    cat_pred = best_cat_model.predict(text_vec)[0]
    category = category_encoder.inverse_transform([cat_pred])[0]

    combined_vec = hstack([text_vec, [[workload, urgency]]])
    pr_pred = best_priority_model.predict(combined_vec)[0]
    priority = priority_encoder.inverse_transform([pr_pred])[0]

    risk = best_risk_model.predict_proba([[workload, days_left, pr_pred]])[0][1]

    return {
        "predicted_category": category,
        "predicted_priority": priority,
        "risk_of_delay": round(risk, 2)
    }

# ==========================================================
# PART 8: DEMO
# ==========================================================

print("\n--- FINAL SYSTEM OUTPUT ---")
output = analyze_new_task(
    "Critical security vulnerability detected in authentication service",
    workload=12,
    urgency=0.95,
    days_left=4
)

print(output)

print("\n✅ PIPELINE EXECUTED SUCCESSFULLY")
# ==========================================================
# Conversational & Predictive AI Task Management System
# EDA + Multi-Model Training (Single File)
# ==========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from scipy.sparse import hstack

# ==========================================================
# PART 1: LOAD DATA
# ==========================================================

df = pd.read_csv("ai_task_management_dataset_3000.csv")

print("\n--- DATA LOADED ---")
print(df.head())
print(df.info())

# ==========================================================
# PART 2: EDA (PURPOSE-DRIVEN)
# ==========================================================

print("\n--- EDA: BASIC CHECKS ---")
print("Missing values:\n", df.isnull().sum())

print("\n--- EDA: CATEGORY DISTRIBUTION ---")
print(df['category'].value_counts())

print("\n--- EDA: PRIORITY VS RISK ---")
print(df.groupby('priority')['risk_of_delay'].mean())

print("\n--- EDA: WORKLOAD VS RISK ---")
print(df.groupby(pd.cut(df['user_workload'], bins=[0,5,10,15]))['risk_of_delay'].mean())

df['text_length'] = df['task_description'].apply(len)
print("\n--- EDA: TEXT LENGTH STATS ---")
print(df['text_length'].describe())

# Optional visualization (minimal)
plt.figure(figsize=(8,5))
sns.countplot(y='category', data=df, order=df['category'].value_counts().index)
plt.title("Task Category Distribution")
plt.show()

# ==========================================================
# PART 3: FEATURE ENGINEERING
# ==========================================================

category_encoder = LabelEncoder()
priority_encoder = LabelEncoder()

df['category_enc'] = category_encoder.fit_transform(df['category'])
df['priority_enc'] = priority_encoder.fit_transform(df['priority'])

tfidf = TfidfVectorizer(
    max_features=1500,
    stop_words='english'
)

X_text = tfidf.fit_transform(df['task_description'])

X_priority_numeric = df[['user_workload', 'urgency_score']].values
X_risk_numeric = df[['user_workload', 'days_to_deadline', 'priority_enc']].values

# ==========================================================
# PART 4: MODEL 1 — TASK CATEGORY CLASSIFICATION (MULTI-MODEL)
# ==========================================================

Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X_text, df['category_enc'],
    test_size=0.25, random_state=42, stratify=df['category_enc']
)

models_category = {
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
    "XGBoost": XGBClassifier(eval_metric='mlogloss', random_state=42)
}

print("\n--- CATEGORY CLASSIFICATION RESULTS ---")
best_cat_model = None
best_cat_acc = 0

for name, model in models_category.items():
    model.fit(Xc_train, yc_train)
    preds = model.predict(Xc_test)
    acc = accuracy_score(yc_test, preds)

    print(f"\n{name} Accuracy: {acc:.4f}")
    print(classification_report(
        category_encoder.inverse_transform(yc_test),
        category_encoder.inverse_transform(preds)
    ))

    if acc > best_cat_acc:
        best_cat_acc = acc
        best_cat_model = model

print(f"\n✅ Selected Category Model: {type(best_cat_model).__name__}")

# ==========================================================
# PART 5: MODEL 2 — PRIORITY PREDICTION (MULTI-MODEL)
# ==========================================================

Xp = hstack([X_text, X_priority_numeric])

Xp_train, Xp_test, yp_train, yp_test = train_test_split(
    Xp, df['priority_enc'],
    test_size=0.25, random_state=42, stratify=df['priority_enc']
)

models_priority = {
    "RandomForest": RandomForestClassifier(n_estimators=250, max_depth=10, random_state=42),
    "XGBoost": XGBClassifier(eval_metric='mlogloss', random_state=42)
}

print("\n--- PRIORITY PREDICTION RESULTS ---")
best_priority_model = None
best_priority_acc = 0

for name, model in models_priority.items():
    model.fit(Xp_train, yp_train)
    preds = model.predict(Xp_test)
    acc = accuracy_score(yp_test, preds)

    print(f"\n{name} Accuracy: {acc:.4f}")
    print(classification_report(
        priority_encoder.inverse_transform(yp_test),
        priority_encoder.inverse_transform(preds)
    ))

    if acc > best_priority_acc:
        best_priority_acc = acc
        best_priority_model = model

print(f"\n✅ Selected Priority Model: {type(best_priority_model).__name__}")

# ==========================================================
# PART 6: MODEL 3 — DEADLINE RISK PREDICTION (MULTI-MODEL)
# ==========================================================

Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_risk_numeric, df['missed_deadline'],
    test_size=0.25, random_state=42, stratify=df['missed_deadline']
)

models_risk = {
    "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42),
    "XGBoost": XGBClassifier(eval_metric='logloss', random_state=42)
}

print("\n--- DEADLINE RISK MODEL RESULTS ---")
best_risk_model = None
best_auc = 0

for name, model in models_risk.items():
    model.fit(Xr_train, yr_train)
    preds = model.predict(Xr_test)
    probs = model.predict_proba(Xr_test)[:,1]
    auc = roc_auc_score(yr_test, probs)

    print(f"\n{name} ROC-AUC: {auc:.4f}")
    print(classification_report(yr_test, preds))

    if auc > best_auc:
        best_auc = auc
        best_risk_model = model

print(f"\n✅ Selected Risk Model: {type(best_risk_model).__name__}")

# ==========================================================
# PART 7: FINAL INFERENCE PIPELINE
# ==========================================================

def analyze_new_task(task_description, workload, urgency, days_left):
    text_vec = tfidf.transform([task_description])

    cat_pred = best_cat_model.predict(text_vec)[0]
    category = category_encoder.inverse_transform([cat_pred])[0]

    combined_vec = hstack([text_vec, [[workload, urgency]]])
    pr_pred = best_priority_model.predict(combined_vec)[0]
    priority = priority_encoder.inverse_transform([pr_pred])[0]

    risk = best_risk_model.predict_proba([[workload, days_left, pr_pred]])[0][1]

    return {
        "predicted_category": category,
        "predicted_priority": priority,
        "risk_of_delay": round(risk, 2)
    }

# ==========================================================
# PART 8: DEMO
# ==========================================================

print("\n--- FINAL SYSTEM OUTPUT ---")
output = analyze_new_task(
    "Critical security vulnerability detected in authentication service",
    workload=12,
    urgency=0.95,
    days_left=4
)

print(output)

print("\n✅ PIPELINE EXECUTED SUCCESSFULLY")
