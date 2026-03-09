"""Generate synthetic customer churn dataset."""
import pandas as pd
import numpy as np

np.random.seed(42)
n = 5000

data = {
    'customer_id': [f'C{str(i).zfill(5)}' for i in range(n)],
    'tenure_months': np.random.randint(1, 72, n),
    'monthly_charges': np.round(np.random.uniform(20, 120, n), 2),
    'total_charges': None,
    'contract_type': np.random.choice(['Month-to-month', 'One year', 'Two year'], n, p=[0.5, 0.3, 0.2]),
    'payment_method': np.random.choice(['Credit card', 'Bank transfer', 'Electronic check', 'Mailed check'], n),
    'num_support_tickets': np.random.poisson(2, n),
    'num_products': np.random.randint(1, 5, n),
    'has_internet': np.random.choice([0, 1], n, p=[0.2, 0.8]),
    'has_phone': np.random.choice([0, 1], n, p=[0.3, 0.7]),
    'is_senior': np.random.choice([0, 1], n, p=[0.85, 0.15]),
    'gender': np.random.choice(['Male', 'Female'], n),
    'partner': np.random.choice([0, 1], n),
    'dependents': np.random.choice([0, 1], n, p=[0.7, 0.3]),
}

df = pd.DataFrame(data)
df['total_charges'] = np.round(df['tenure_months'] * df['monthly_charges'] * np.random.uniform(0.9, 1.1, n), 2)

# Churn logic: higher churn for month-to-month, high charges, many tickets
churn_prob = 0.1
churn_prob += (df['contract_type'] == 'Month-to-month').astype(float) * 0.2
churn_prob += (df['num_support_tickets'] > 3).astype(float) * 0.15
churn_prob += (df['monthly_charges'] > 80).astype(float) * 0.1
churn_prob += (df['tenure_months'] < 12).astype(float) * 0.1
churn_prob -= (df['num_products'] > 2).astype(float) * 0.1
churn_prob = churn_prob.clip(0.05, 0.85)
df['churned'] = (np.random.random(n) < churn_prob).astype(int)

df.to_csv('data/customer_churn.csv', index=False)
print(f"Generated {n} records. Churn rate: {df['churned'].mean():.2%}")
