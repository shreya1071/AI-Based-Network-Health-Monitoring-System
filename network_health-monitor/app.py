import streamlit as st
import pandas as pd
import numpy as np
import os

st.set_page_config(page_title="Network Health Monitor", layout="wide")
st.title("AI-Based Network Health Monitoring System")

# Define file paths
csv_path = "data/network_data.csv"
model_path = "model/thresholds.npy"

# --- 1. Validation: Check if files exist ---
if not os.path.exists(csv_path) or not os.path.exists(model_path):
    st.error("⚠️ Required files ('network_data.csv' or 'thresholds.npy') are missing.")
    st.stop()

# --- 2. Load and Clean Data ---
data = pd.read_csv(csv_path)

# Important: Extract only numeric data for AI calculations
numeric_data = data.select_dtypes(include=[np.number])

if numeric_data.empty:
    st.error("The uploaded CSV contains no numeric data for analysis.")
    st.stop()

X = numeric_data.values

# --- 3. Anomaly Detection Logic ---
try:
    # Load model parameters
    params = np.load(model_path, allow_pickle=True).item()
    mean = params["mean"]
    std = params["std"]

    # Calculate Z-Scores: |x - mean| / std
    # Added 1e-6 (epsilon) to prevent 'Division by Zero' if std is 0
    z_scores = np.abs((X - mean) / (std + 1e-6))

    # Identify Anomalies (Standard 3-sigma rule)
    data["status"] = np.where(z_scores.max(axis=1) > 3, "Anomaly", "Healthy")

    # --- 4. Dashboard Display ---
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Network Data Status")
        st.dataframe(data, use_container_width=True)

    with col2:
        st.subheader("Anomaly Count")
        # Generate the bar chart seen in your working screenshot
        status_counts = data["status"].value_counts()
        st.bar_chart(status_counts)
        
        # Summary Metrics
        st.metric("Total Records", len(data))
        st.metric("Detected Anomalies", (data["status"] == "Anomaly").sum())

except Exception as e:
    st.error(f"An error occurred during analysis: {e}")