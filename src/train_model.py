"""Train churn prediction models and evaluate performance."""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import pickle
import warnings
warnings.filterwarnings('ignore')

# Load data
df = pd.read_csv('data/customer_churn.csv')
print(f"Dataset: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Churn rate: {df['churned'].mean():.2%}\n")

# Feature engineering
le = LabelEncoder()
df['contract_encoded'] = le.fit_transform(df['contract_type'])
df['payment_encoded'] = le.fit_transform(df['payment_method'])
df['gender_encoded'] = le.fit_transform(df['gender'])
df['charges_per_month_ratio'] = df['total_charges'] / (df['tenure_months'] + 1)
df['tickets_per_month'] = df['num_support_tickets'] / (df['tenure_months'] + 1)

features = ['tenure_months', 'monthly_charges', 'total_charges', 'contract_encoded',
            'payment_encoded', 'num_support_tickets', 'num_products', 'has_internet',
            'has_phone', 'is_senior', 'gender_encoded', 'partner', 'dependents',
            'charges_per_month_ratio', 'tickets_per_month']

X = df[features]
y = df['churned']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
}

print("=" * 60)
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    print(f"\n{name} | AUC: {auc:.4f}")
    print(classification_report(y_test, y_pred))

# Save best model
best_model = models['Random Forest']
pickle.dump(best_model, open('models/churn_model.pkl', 'wb'))
pickle.dump(scaler, open('models/scaler.pkl', 'wb'))
print("✅ Model saved to models/churn_model.pkl")

# Feature importance
importances = pd.DataFrame({
    'feature': features,
    'importance': best_model.feature_importances_
}).sort_values('importance', ascending=False)
print("\nTop 5 Features:")
print(importances.head().to_string(index=False))
