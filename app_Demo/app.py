
# ==========================================
# CREDIT CARD FRAUD DETECTION SYSTEM
# ==========================================

# Import required libraries
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

# Load Random Forest model
with open("fraud_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load scaler
with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

# Load metadata
with open("metadata.pkl", "rb") as file:
    metadata = pickle.load(file)

# Get saved threshold and feature names
threshold = metadata["threshold"]
features = metadata["features"]


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("💳 Fraud Detection")

menu = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Upload Dataset",
        "Fraud Detection",
        "Dashboard",
        "About"
    ]
)


# ==========================================
# HOME PAGE
# ==========================================

if menu == "Home":

    st.title("💳 Credit Card Fraud Detection")

    st.subheader("Machine Learning Based Fraud Detection System")

    st.write("""
    Welcome to the Credit Card Fraud Detection System.

    This application uses Machine Learning to identify
    potentially fraudulent credit card transactions.

    Upload your transaction dataset and detect suspicious transactions.
    """)

    st.info("Project Type: Binary Classification and Anomaly Detection")

    # Display transaction classes
    col1, col2 = st.columns(2)

    with col1:
        st.success("0 - Normal Transaction")

    with col2:
        st.error("1 - Potentially Fraudulent Transaction")


# ==========================================
# UPLOAD DATASET PAGE
# ==========================================

elif menu == "Upload Dataset":

    st.title("📂 Upload Transaction Dataset")

    # Upload CSV file
    uploaded_file = st.file_uploader(
        "Choose your CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        # Read uploaded dataset
        data = pd.read_csv(uploaded_file)

        # Display success message
        st.success("Dataset uploaded successfully!")

        # Display first five records
        st.subheader("Dataset Preview")

        st.dataframe(data.head())

        # Display dataset shape
        st.write("Dataset Shape:", data.shape)

        # Display missing values
        st.subheader("Missing Values")

        st.write(data.isnull().sum())

        # Store data
        st.session_state["uploaded_data"] = data


# ==========================================
# FRAUD DETECTION PAGE
# ==========================================

elif menu == "Fraud Detection":

    st.title("🔍 Fraud Detection")

    st.write("Upload transaction data to detect potential fraud.")

    # Upload dataset
    uploaded_file = st.file_uploader(
        "Upload Credit Card CSV",
        type=["csv"],
        key="fraud_file"
    )

    if uploaded_file is not None:

        # Read CSV file
        data = pd.read_csv(uploaded_file)

        # Check whether required columns exist
        if not all(col in data.columns for col in features):

            st.error("Invalid dataset. Required columns are missing.")

        else:

            # Select features in correct order
            X = data[features].copy()

            # Check missing values
            if X.isnull().any().any():

                st.error("Dataset contains missing values. Please clean the data.")

            else:

                # Scale Time and Amount
                X[["Time", "Amount"]] = scaler.transform(
                    X[["Time", "Amount"]]
                )

                # Predict fraud probabilities
                probabilities = model.predict_proba(X)[:, 1]

                # Apply selected threshold
                predictions = (probabilities >= threshold).astype(int)

                # Add predictions to dataset
                data["Fraud_Probability"] = probabilities

                data["Prediction"] = predictions

                # Display results
                st.subheader("Fraud Detection Results")

                # Calculate transaction counts
                normal = (predictions == 0).sum()

                fraud = (predictions == 1).sum()

                # Display statistics
                col1, col2 = st.columns(2)

                col1.metric("Normal Transactions", normal)

                col2.metric("Potential Fraud", fraud)

                # Display results table
                st.dataframe(data)

                # Display fraud warning
                if fraud > 0:

                    st.warning(
                        f"{fraud} potentially fraudulent transactions detected!"
                    )

                else:

                    st.success("No potentially fraudulent transactions detected.")

                # Download results
                csv = data.to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="Download Detection Results",
                    data=csv,
                    file_name="fraud_detection_results.csv",
                    mime="text/csv"
                )

                # Save results for dashboard
                st.session_state["results"] = data


# ==========================================
# DASHBOARD PAGE
# ==========================================

elif menu == "Dashboard":

    st.title("📊 Fraud Detection Dashboard")

    # Check whether results are available
    if "results" in st.session_state:

        data = st.session_state["results"]

        # Count normal and fraudulent transactions
        normal = (data["Prediction"] == 0).sum()

        fraud = (data["Prediction"] == 1).sum()

        # Display metrics
        col1, col2 = st.columns(2)

        col1.metric("Normal Transactions", normal)

        col2.metric("Potential Fraud", fraud)

        # Create count plot
        st.subheader("Transaction Distribution")

        fig, ax = plt.subplots()

        sns.countplot(
            x="Prediction",
            data=data,
            ax=ax
        )

        ax.set_title("Normal vs Fraudulent Transactions")

        ax.set_xlabel("Transaction Class")

        ax.set_ylabel("Number of Transactions")

        st.pyplot(fig)

        # Create pie chart
        st.subheader("Transaction Percentage")

        fig, ax = plt.subplots()

        ax.pie(
            [normal, fraud],
            labels=["Normal", "Fraud"],
            autopct="%1.1f%%"
        )

        ax.set_title("Transaction Distribution")

        st.pyplot(fig)

        # Display transaction amount histogram
        st.subheader("Transaction Amount Distribution")

        fig, ax = plt.subplots()

        sns.histplot(
            data["Amount"],
            bins=30,
            kde=True,
            ax=ax
        )

        ax.set_title("Transaction Amount Histogram")

        st.pyplot(fig)

    else:

        st.info("Please upload a dataset and run fraud detection first.")


# ==========================================
# ABOUT PAGE
# ==========================================

elif menu == "About":

    st.title("About the Project")

    st.write("""
    Project Name:
    Credit Card Fraud Detection Using Machine Learning

    Programming Language: Python

    Platform: Jupyter Notebook

    Web Framework: Streamlit

    Machine Learning Algorithm:
    Random Forest Classifier

    Additional Algorithms:
    Logistic Regression and Isolation Forest

    Data Balancing Technique:
    SMOTE and Random Undersampling

    Dataset:
    Credit Card Fraud Detection Dataset (Kaggle)

    Objective:
    To detect potentially fraudulent credit card transactions
    using Machine Learning.
    """)

    st.success("Developed as a BCA Machine Learning Project.")




