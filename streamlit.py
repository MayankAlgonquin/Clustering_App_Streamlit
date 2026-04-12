import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import pickle
import streamlit as st
import numpy as np

import logging
import os
import random


#Implementing logger to track streamlit functions
logging.basicConfig(
    level=os.environ.get("LOGLEVEL", "DEBUG"),
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# Title
st.title("Customer Segmentation App")
st.write("Predict which customer segment a person belongs to.")

# Load model 
try:
    with open("models/kmodel.pkl", "rb") as f:
        model = pickle.load(f)

    st.success("Model loaded successfully")

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()
    
fun_facts = [
    "Younger customers (18–35) tend to have higher spending scores!",
    "High income doesn’t always mean high spending — behavior matters more.",
    "Some of the biggest spenders actually have mid-range incomes.",
    "Spending score is often influenced by lifestyle, not just salary.",
    "Businesses use this data to group customers into target segments."
]
random_fact = "Fun Fact: " + random.choice(fun_facts)
st.info(random_fact)
# Inputs for the form
age = st.number_input("Age", min_value=0, value=30)
income = st.number_input("Annual Income", min_value=0.0, value=50.0)
score = st.number_input("Spending Score", min_value=0.0, value=50.0)


# Predict button
if st.button("Predict Cluster"):

    # Ensures the order matches training data order
    input_data = np.array([[income, score, age]])

    # Predict cluster
    cluster = model.predict(input_data)[0]

    # # Clusters based on income
    # cluster_labels = {
    #     0: "Low Income, Low Spending",
    #     1: "High Income, High Spending",
    #     2: "Young High Spenders",
    #     3: "Balanced Customers",
    #     4: "High Income, Low Spending"
    # }

    st.success(f"Predicted Cluster: {cluster}")
    # st.info(cluster_labels.get(cluster, "Customer Segment"))
    
#Appends image in the webpage
st.image("feature_importance.png")
st.image("clusters.png")

linked = "Like my app? Find me on LinkedIn at https://www.linkedin.com/in/mayannkarora/"

st.info(linked)