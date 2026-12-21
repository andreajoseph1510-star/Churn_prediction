# 📡 SenseChurn: Telecom Customer Churn Predictor

SenseChurn predicts whether a telecom customer is likely to leave, explains **why** using SHAP, and suggests retention actions with the help of the Gemini API.

**Live demo:** [ADD YOUR HUGGING FACE SPACE LINK HERE]

![SenseChurn screenshot](ADD_SCREENSHOT.png)

## What it does

- **Predict:** enter a customer's details and get a churn probability with a risk band (Low, Medium, High).
- **Explain:** a SHAP chart shows which features pushed this customer's risk up or down.
- **Insights:** a dashboard of churn patterns by contract type, internet service, payment method, tenure and more.
- **AI Assistant:** Gemini gives retention advice for the customer and answers follow-up questions.
- **Login:** Firebase authentication protects access to the app.

## How it works

1. Data preprocessing: cleaning, label encoding of categorical features, scaling.
2. Class imbalance: the dataset is imbalanced, so **SMOTE is applied on the training set only, after the train/test split**, to avoid data leakage.
3. Model: XGBoost classifier, saved with the encoders and scaler in `artifacts.pkl`.
4. The Streamlit app loads the saved artifacts once and runs predictions directly.
5. SHAP (TreeExplainer) explains each individual prediction.

## Risk bands

| Churn probability | Risk | Suggested action |
|---|---|---|
| 70% and above | High | Personal call, long-term contract offer |
| 40% to 70% | Medium | Survey, small discount |
| Below 40% | Low | Stable customer, upsell |

## Model performance

Evaluated on a held-out test set with the original class distribution.

| Metric | Score |
|---|---|
| ROC-AUC | ADD |
| Recall (churn class) | ADD |
| Precision (churn class) | ADD |
| PR-AUC | ADD |

Accuracy alone is misleading on imbalanced data, so recall and precision are tracked for the churn class.

## Tech stack

Python, XGBoost, SHAP, SMOTE (imbalanced-learn), scikit-learn, pandas, Streamlit, Plotly, Firebase Authentication, Gemini API. Deployed on Hugging Face Spaces.

## Run locally

```bash
git clone https://github.com/andreajoseph1510-star/ADD-REPO-NAME.git
cd ADD-REPO-NAME
pip install -r requirements.txt
```

Create a `.env` file (or set environment variables) with your keys:

```
GEMINI_API_KEY=your_key_here
```

Add your Firebase configuration as used in `login.py`, then run:

```bash
streamlit run app.py
```

## Known limitations

- The Gemini features need an API key and are limited by the free-tier quota. When the quota runs out, AI advice may be unavailable while predictions still work.
- Trained on the public Telco Customer Churn dataset, so results may not transfer to other telecom data.

## Dataset

Telco Customer Churn dataset (`telco_churn.csv`).


[GitHub](https://github.com/andreajoseph1510-star) · [LinkedIn](https://linkedin.com/in/andrea-maria-joseph-0a5b6439a)
Project Preview:
<img width="1883" height="831" alt="Screenshot 2026-04-12 112655" src="https://github.com/user-attachments/assets/da94a305-4b8b-439c-a14f-29174c4ec48b" />
login page <img width="1894" height="835" alt="Screenshot 2026-04-12 114934" src="https://github.com/user-attachments/assets/48c41f45-74c4-4876-8d65-a12e3087a53d" />
Prediction result
<img width="1781" height="836" alt="Screenshot 2026-04-12 122230" src="https://github.com/user-attachments/assets/35381ce6-12db-460a-b6b5-344d5815160c" />

AI assistance
<img width="1889" height="831" alt="Screenshot 2026-04-12 122355" src="https://github.com/user-attachments/assets/d2836fb9-56a4-4ea7-adc0-b20ef68a467a" />
<img width="1765" height="739" alt="Screenshot 2026-04-12 145139" src="https://github.com/user-attachments/assets/712dc0dc-35b1-416e-8188-907956af0ea3" />
<img width="1783" height="605" alt="Screenshot 2026-04-12 145232" src="https://github.com/user-attachments/assets/b5559956-1881-403c-bf66-ae95ccf05553" />

Insights dashboard 
<img width="1851" height="805" alt="Screenshot 2026-04-12 122619" src="https://github.com/user-attachments/assets/3c5dcfb9-ff4b-4f9d-83d8-e9216e53a0c5" />
<img width="1894" height="842" alt="Screenshot 2026-04-12 144938" src="https://github.com/user-attachments/assets/00fa5d8c-8f8c-4825-b77d-390b35ec63b5" />
<img width="1791" height="767" alt="Screenshot 2026-04-12 145014" src="https://github.com/user-attachments/assets/34124f80-db17-4832-9275-ae8c108b6660" />

Get help
<img width="1814" height="424" alt="Screenshot 2026-04-12 145301" src="https://github.com/user-attachments/assets/0e0eb42b-7439-4665-b2c2-576bf48befde" />

Feedback
<img width="1826" height="468" alt="Screenshot 2026-04-12 145338" src="https://github.com/user-attachments/assets/574ccf31-f89a-4a84-87b4-85bb425d8ee0" />

Try the app here -> [![Live App](https://img.shields.io/badge/Live-App-green)](https://huggingface.co/spaces/andrea100/SenseChurn_app)

Future Improvements:

Improve model accuracy with advanced algorithms
Add real-time customer data integration
Expand AI assistant capabilities

Author:

Andrea Maria Joseph
LinkedIn: [My profile](https://www.linkedin.com/in/andrea-maria-joseph-0a5b6439a/?lipi=urn%3Ali%3Apage%3Ad_flagship3_profile_view_base%3BDp45EjgjTxC7VExZsP4M1w%3D%3D)
GitHub: [My Github](https://github.com/andreajoseph1510-star)

