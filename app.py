import streamlit as st
import pandas as pd
import joblib
import ollama
import json
import psutil
import os
import plotly.graph_objects as go
import plotly.express as px

def extract_features(review):
    """
    Extract complaint categories using Local Mistral (Ollama)
    """

    prompt = f"""
You are an intelligent e-commerce review analyzer.

Analyze the customer review and identify whether it mentions any of the following categories.

The categories are neutral. Detect whether the topic is mentioned, regardless of whether the sentiment is positive or negative.

Return ONLY valid JSON.

Output format:

{{
"Mentions_Delivery":0,
"Mentions_Defect":0,
"Mentions_Sizing":0,
"Mentions_Appearance":0
}}

Category Definitions:

1. Mentions_Delivery
Return 1 if the review mentions delivery, shipping, courier, dispatch, arrival time, receiving the product or packaging during delivery.

2. Mentions_Defect
Return 1 if the review mentions defects, damage, malfunction, broken parts, poor quality, durability or functionality.

3. Mentions_Sizing
Return 1 if the review mentions size, fitting, dimensions, measurements or weight.

4. Mentions_Appearance
Return 1 if the review mentions colour, design, style, appearance, finish or texture.

Rules:
- Return only JSON.
- No explanation.
- Every key must contain either 0 or 1.

Review:

{review}
"""

    try:

        response = ollama.chat(
            model="mistral",
            messages=[
                {
                    "role": "user",
                    "content": prompt
               }
            ]
       )

        clean_response = (
            response["message"]["content"]
            .replace("```json", "")
            .replace("```", "")
            .strip()
        )

        return json.loads(clean_response)

    except Exception as e:

        st.error(f"LLM Error: {e}")
        return None
    

def prepare_input(brand, category, price, helpful, features):

    brand_encoded = le_brand.transform([brand])[0]
    category_encoded = le_category.transform([category])[0]

    X = pd.DataFrame([{

        "brand": brand_encoded,

        "categories": category_encoded,

        "price": price,

        "reviews.numHelpful": helpful,

        "Mentions_Delivery": features["Mentions_Delivery"],

        "Mentions_Defect": features["Mentions_Defect"],

        "Mentions_Sizing": features["Mentions_Sizing"],

        "Mentions_Appearance": features["Mentions_Appearance"]

    }])

    return X


def predict_return_risk(X):

    prediction = model.predict(X)[0]

    probability = model.predict_proba(X)[0][1]

    return prediction, probability

# -----------------------------
# Load Saved Files
# -----------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "models")


model = joblib.load(os.path.join(MODEL_DIR, "xgb_return_predictor.pkl"))

le_brand = joblib.load(os.path.join(MODEL_DIR, "le_brand.pkl"))
le_category = joblib.load(os.path.join(MODEL_DIR, "le_category.pkl"))

def main():
# -----------------------------
# Streamlit UI
# -----------------------------

    st.set_page_config(
        page_title="E-Commerce Return Risk Predictor",
        page_icon="📦",
        layout="wide"
    )

    st.title("📦 E-Commerce Return Risk Predictor")

    st.markdown("""
    Predict whether a customer is likely to return a product using:

    - 🤖 Local LLM (Mistral via Ollama)
    - 🌲 XGBoost Classifier
    - 📊 Explainable AI Dashboard
    """)

    st.sidebar.header("🖥 System Telemetry")

    cpu = psutil.cpu_percent()

    ram = psutil.virtual_memory()

    st.sidebar.metric(
        "CPU Usage",
        f"{cpu}%"
    )

    st.sidebar.metric(
        "RAM Usage",
        f"{ram.percent}%"
    )

    st.sidebar.metric(
        "Available RAM",
        f"{ram.available/1024**3:.2f} GB"
    )

    try:

        ollama.list()

        st.sidebar.success("🟢 Ollama Running")

    except:

        st.sidebar.error("🔴 Ollama Not Running")

    st.header("📝 Product Details")

    col1, col2 = st.columns(2)

    with col1:

        brand = st.selectbox(
            "Brand",
            list(le_brand.classes_)
       )

        price = st.number_input(
            "Price",
            min_value=0.0,
            value=100.0
        )

    with col2:

        category = st.selectbox(
            "Category",
            list(le_category.classes_)
        )

        helpful = st.number_input(
            "Helpful Votes",
            min_value=0,
            value=0
        )

    review = st.text_area(
        "Customer Review",
        height=180
    )

    predict = st.button("Predict Return Risk")

# ====================================
# Prediction Button
# ====================================
# 
    if predict:

        if review.strip() == "":
            st.warning("Please enter a review.")
            st.stop()

        with st.spinner("Analyzing review using Local Mistral..."):

            features = extract_features(review)

            if features is None:
                st.stop()

            try:

                if features is None:
                    st.stop()

            except Exception as e:

                st.error(e)
                st.stop()

            X = prepare_input(
                brand,
                category,
                price,
                helpful,
            features
   )

            prediction, probability = predict_return_risk(X)

        st.divider()

        left, right = st.columns(2)

        with left:

            st.subheader("🧠 Human Context")

            st.markdown("### LLM Complaint Analysis")

            if features["Mentions_Delivery"] == 1:
                st.warning("🚚 Delivery mentioned in the review.")
            else:
                st.success("✅ Delivery not mentioned.")

            if features["Mentions_Defect"] == 1:
                st.warning("🔧Product Defect mentioned ")
            else:
                st.success("✅ Product Defect not mentioned.")

            if features["Mentions_Sizing"] == 1:
                st.warning("📏 Sizing mentioned")
            else:
                st.success("✅ Sizing not mentioned.")

            if features["Mentions_Appearance"] == 1:
                st.warning("🎨 Appearance mentioned")
            else:
                st.success("✅ Appearance not mentioned.")

            st.divider()

            if prediction == 1:

                st.error(
                    f"""
        The review contains complaint indicators extracted by the Local LLM.

        Based on these extracted features, the XGBoost model predicts a **HIGH Return Risk**.

        Predicted Return Probability: **{probability*100:.2f}%**
        """
         )

            else:

                st.success(
                    f"""
        The review contains very few complaint indicators.

        The Local LLM did not detect any major issues.

        Therefore, the XGBoost model predicts a **LOW Return Risk**.

        Predicted Return Probability: **{probability*100:.2f}%**
        """
            )

        with right:

            st.subheader("📊 Return Risk")

            fig = go.Figure(go.Indicator(

                mode="gauge+number",

                value=probability * 100,

                title={'text': "Return Risk %"},

                gauge={

                    'axis': {'range': [0, 100]},

                    'bar': {'color': "red"},

                    'steps': [

                        {'range': [0, 40], 'color': "lightgreen"},

                        {'range': [40, 70], 'color': "yellow"},

                        {'range': [70, 100], 'color': "pink"}

                    ]
                }
            ))

        st.plotly_chart(fig, use_container_width=True)

        importance = pd.DataFrame({

            "Feature": X.columns,

            "Importance": model.feature_importances_

        })

        importance = (
            importance
            .sort_values(
                by="Importance",
                ascending=False
            )
            .head(5)
        )


        fig2 = px.bar(

            importance,

            x="Importance",

            y="Feature",

            orientation="h",

            color="Importance",

            color_continuous_scale="Blues",

            title="Top Feature Importance"

        )

        fig2.update_layout(
            yaxis=dict(autorange="reversed")
        )
        st.plotly_chart(
            fig2,
            use_container_width=True
        )

if __name__ == "__main__":
    main()