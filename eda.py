# ==========================
# eda.py
# Exploratory Data Analysis
# ==========================

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("ai_task_management_dataset_3000.csv")

print("\n--- BASIC INFO ---")
print(df.info())

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- CATEGORY DISTRIBUTION ---")
print(df['category'].value_counts())

print("\n--- PRIORITY DISTRIBUTION ---")
print(df['priority'].value_counts())

print("\n--- RISK VS PRIORITY ---")
print(df.groupby('priority')['risk_of_delay'].mean())

print("\n--- RISK VS WORKLOAD ---")
print(df.groupby(pd.cut(df['user_workload'], bins=[0,5,10,15]))['risk_of_delay'].mean())

# Text length analysis
df['text_length'] = df['task_description'].apply(len)
print("\n--- TEXT LENGTH STATS ---")
print(df['text_length'].describe())

# One simple plot (enough)
plt.figure(figsize=(8,5))
sns.countplot(y='category', data=df, order=df['category'].value_counts().index)
plt.title("Task Category Distribution")
plt.show()
