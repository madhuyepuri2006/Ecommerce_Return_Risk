#  E-Commerce Return Risk Prediction using Local LLM + XGBoost

An end-to-end Machine Learning project that predicts the probability of product returns from customer reviews.

The project combines a **Local Large Language Model (Mistral via Ollama)** with **XGBoost** to extract complaint categories from customer reviews and estimate the overall return risk.

The application includes an interactive **Streamlit Dashboard** where users can enter product details and customer reviews to receive:

-  Local LLM complaint analysis
-  Return Risk Prediction
-  Feature Importance Visualization
-  Return Risk Gauge
-  Human-readable explanation

---

# 🎯 Project Highlights

- 🤖 Local Mistral LLM (Ollama) for complaint extraction
- 📊 XGBoost-based return risk prediction
- 🧠 Human-readable explanation panel
- 📈 Interactive Return Risk Gauge
- 📉 Feature Importance Visualization
- 🌐 Interactive Streamlit Dashboard

---

#  Repository Structure

```text
Ecommerce_Return_Risk/
│
├── app.py                     # Streamlit Dashboard
├── train.py                   # XGBoost Training Script
├── requirements.txt
├── README.md
│
├── data/
│   ├── cleaned_amazon.csv
│   └── llm_features.csv
│
├── LLM/
│   ├── extractor.py
│   └── extractor_ollama.py
│
├── models/
│   ├── xgb_return_predictor.pkl
│   ├── le_brand.pkl
│   └── le_category.pkl
│
└── notebooks/
    └── EDA.ipynb
```
# 🎯 Problem Statement

Product returns create significant financial losses for e-commerce companies.

Although structured features like price and helpful votes provide useful information, customer reviews contain valuable hidden signals explaining **why** customers decide to return products.

This project combines Local LLM-based complaint extraction with Machine Learning to identify the reasons behind returns and estimate the overall probability of product return.

---

#  Dataset

**Source:** Amazon Product Reviews Dataset

**Target Variable:**

```
return
```

Generated from review ratings:

- Rating ≤ 2 → Return = 1
- Rating > 2 → Return = 0

### Features Used

- Brand
- Category
- Price
- Helpful Votes
- Mentions Delivery
- Mentions Defect
- Mentions Sizing
- Mentions Appearance

#  Methodology

| Step | Description |
|------|-------------|
| Data Cleaning | Removed missing values and cleaned customer reviews |
| Target Creation | Generated Return label from ratings |
| Local LLM | Mistral (Ollama) extracts neutral review features|
| Feature Engineering | Added neutral review indicators |
| Encoding | Label Encoding for categorical variables |
| Model | XGBoost Classifier |
| Deployment | Streamlit Dashboard |

---

# 🤖 Local LLM Pipeline

Customer Review

↓

Local Mistral (Ollama)

↓

Review Feature JSON

↓

Machine Learning Features

↓

XGBoost

↓

Return Risk Prediction

# 📈 Model Performance

Model Evaluation

Accuracy : 0.8686
Precision: 0.2143
F1 Score : 0.2791

Confusion Matrix
[[199  22]
 [  9   6]]
---

#  Dashboard Features

✔ Local Mistral Review Analysis

✔ Human Context Panel

✔ Return Risk Gauge

✔ Feature Importance Chart

✔ Return Probability

✔ Interactive Streamlit Interface

# 💻 How to Run Locally

## 1. Clone Repository

```bash
git clone <your-github-link>
cd Ecommerce_Return_Risk
```

## 2. Install Dependencies

```bash
pip install -r requirements.txt
```

## 3. Download Local LLM

```bash
ollama pull mistral
```

## 4. Start Ollama

```bash
ollama run mistral
```

## 5. Launch Streamlit

```bash
streamlit run app.py
```

Open:

```
http://localhost:8501
```
# 🛠 Technologies Used

- Python
- Pandas
- NumPy
- XGBoost
- Scikit-Learn
- Streamlit
- Plotly
- Ollama
- Mistral
- Joblib

---

#  Future Improvements

- Support multiple LLM models
- Explain predictions using SHAP
- Batch CSV prediction
- Improve return prediction accuracy
- Add more review feature categories

---

#  Author

**Madhu Yepuri**

IIT (BHU), Varanasi

GitHub: *(https://github.com/madhuyepuri2006)*

LinkedIn: *(https://www.linkedin.com/in/yepuri-madhu-5230312a4/)*