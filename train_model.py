# ==========================================
# train_models.py
# Feature Engineering + Model Training
# ==========================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from scipy.sparse import hstack

# --------------------------
# Load data
# --------------------------
df = pd.read_csv("ai_task_management_dataset_3000.csv")

# --------------------------
# Encode labels
# --------------------------
category_encoder = LabelEncoder()
priority_encoder = LabelEncoder()

df['category_enc'] = category_encoder.fit_transform(df['category'])
df['priority_enc'] = priority_encoder.fit_transform(df['priority'])

# --------------------------
# Text features
# --------------------------
tfidf = TfidfVectorizer(
    max_features=1500,
    stop_words='english'
)
X_text = tfidf.fit_transform(df['task_description'])

# --------------------------
# Numeric features
# --------------------------
X_priority_num = df[['user_workload', 'urgency_score']].values
X_risk_num = df[['user_workload', 'days_to_deadline', 'priority_enc']].values

# ==================================================
# MODEL 1: TASK CATEGORY CLASSIFICATION
# ==================================================

Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
    X_text, df['category_enc'],
    test_size=0.25, stratify=df['category_enc'], random_state=42
)

category_models = {
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
    "XGBoost": XGBClassifier(eval_metric='mlogloss', random_state=42)
}

print("\n--- CATEGORY MODEL COMPARISON ---")
best_cat_model = None
best_cat_acc = 0

for name, model in category_models.items():
    model.fit(Xc_tr, yc_tr)
    preds = model.predict(Xc_te)
    acc = accuracy_score(yc_te, preds)
    print(f"{name} Accuracy: {acc:.4f}")

    if acc > best_cat_acc:
        best_cat_acc = acc
        best_cat_model = model

# ==================================================
# MODEL 2: PRIORITY PREDICTION
# ==================================================

Xp = hstack([X_text, X_priority_num])
Xp_tr, Xp_te, yp_tr, yp_te = train_test_split(
    Xp, df['priority_enc'],
    test_size=0.25, stratify=df['priority_enc'], random_state=42
)

priority_models = {
    "RandomForest": RandomForestClassifier(n_estimators=250, max_depth=10, random_state=42),
    "XGBoost": XGBClassifier(eval_metric='mlogloss', random_state=42)
}

print("\n--- PRIORITY MODEL COMPARISON ---")
best_pr_model = None
best_pr_acc = 0

for name, model in priority_models.items():
    model.fit(Xp_tr, yp_tr)
    preds = model.predict(Xp_te)
    acc = accuracy_score(yp_te, preds)
    print(f"{name} Accuracy: {acc:.4f}")

    if acc > best_pr_acc:
        best_pr_acc = acc
        best_pr_model = model

# ==================================================
# MODEL 3: DEADLINE RISK PREDICTION
# ==================================================

Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(
    X_risk_num, df['missed_deadline'],
    test_size=0.25, stratify=df['missed_deadline'], random_state=42
)

risk_models = {
    "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42),
    "XGBoost": XGBClassifier(eval_metric='logloss', random_state=42)
}

print("\n--- RISK MODEL COMPARISON ---")
best_risk_model = None
best_auc = 0

for name, model in risk_models.items():
    model.fit(Xr_tr, yr_tr)
    probs = model.predict_proba(Xr_te)[:,1]
    auc = roc_auc_score(yr_te, probs)
    print(f"{name} ROC-AUC: {auc:.4f}")

    if auc > best_auc:
        best_auc = auc
        best_risk_model = model



from model_utils import save_model

save_model(best_cat_model, "category_model")
save_model(best_pr_model, "priority_model")
save_model(best_risk_model, "risk_model")

save_model(tfidf, "tfidf_vectorizer")
save_model(category_encoder, "category_encoder")
save_model(priority_encoder, "priority_encoder")


print("\n✅ Model training and selection completed.")
