import os
import time
import pandas as pd
import ollama
import json




csv_path = os.path.join(os.getcwd(), "data", "cleaned_amazon.csv")

df = pd.read_csv(csv_path)

df["Mentions_Delivery"] = 0
df["Mentions_Defect"] = 0
df["Mentions_Sizing"] = 0
df["Mentions_Appearance"] = 0



for i in df.index:

    review = df.loc[i, "clean_review"]

    prompt = f"""
    You are an intelligent e-commerce review analyzer.

    Analyze the customer review and identify whether it mentions any of the following categories.

    The categories are neutral. Your task is only to detect whether the topic is mentioned, regardless of whether the sentiment is positive or negative.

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
    Return 1 if the review mentions delivery, shipping, courier, dispatch, arrival time, receiving the product, or packaging during delivery.
    Otherwise return 0.

    2. Mentions_Defect
    Return 1 if the review mentions product defects, damage, malfunction, broken parts, quality issues, durability, or performance problems.
    Otherwise return 0.

    3. Mentions_Sizing
    Return 1 if the review mentions size, fitting, dimensions, measurements, weight, or whether the product fits correctly.
    Otherwise return 0.

    4. Mentions_Appearance
    Return 1 if the review mentions color, design, style, appearance, finish, texture, or visual expectations.
    Otherwise return 0.

    Rules:
    - Return only valid JSON.
    - Do not explain your answer.
    - Do not add markdown.
    - Every key must contain either 0 or 1.

    Review:
    {review}
    """

    try:
        print(f"\nProcessing review {i}")

        response = ollama.chat(
            model="mistral",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
    )

        print(response["message"]["content"])

        clean_response = (
            response["message"]["content"]
            .replace("```json", "")
            .replace("```", "")
            .strip()
    )

        print("\nClean Response:")
        print(clean_response)

        categories = json.loads(clean_response)

        print(categories)

        df.loc[i, "Mentions_Delivery"] = categories["Mentions_Delivery"]
        df.loc[i, "Mentions_Defect"] = categories["Mentions_Defect"]
        df.loc[i, "Mentions_Sizing"] = categories["Mentions_Sizing"]
        df.loc[i, "Mentions_Appearance"] = categories["Mentions_Appearance"]

        print("Saved!")
        df.to_csv("data/llm_features.csv", index=False)


        time.sleep(1)


       

    except Exception as e:
        print("\n========== ERROR ==========")
        print(type(e))
        print(e)
        print("===========================")
        
        


df.to_csv("data/llm_features.csv", index=False)

print("LLM feature extraction completed!")  