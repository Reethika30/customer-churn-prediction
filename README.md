# 🔄 Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit--learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)

## 🎯 Problem
Identify customers at risk of churning before they leave, enabling proactive retention strategies that save acquisition costs.

## 💡 Solution
End-to-end ML pipeline: EDA → feature engineering → model training (Logistic Regression, Random Forest, XGBoost) → evaluation → Streamlit prediction app.

## 🏗 Pipeline
```
Raw Customer Data → EDA & Feature Engineering → Train/Test Split
    │                                               │
    ▼                                               ▼
Feature Store                            Model Training (3 models)
                                                    │
                                                    ▼
                                         Model Evaluation (AUC, F1)
                                                    │
                                                    ▼
                                         Streamlit Prediction App
```

## 📊 Results
| Model | AUC | Precision | Recall | F1 Score |
|-------|-----|-----------|--------|----------|
| Logistic Regression | 0.82 | 0.78 | 0.71 | 0.74 |
| Random Forest | 0.87 | 0.83 | 0.76 | 0.79 |
| **XGBoost** | **0.89** | **0.85** | **0.80** | **0.82** |

## 🚀 How to Run
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn streamlit
python src/train_model.py
streamlit run src/app.py
```

## 📜 License
MIT
