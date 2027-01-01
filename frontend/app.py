"""
Network Traffic Machine Learning Deployment
===========================================

Module    : Frontend Application
Framework : Streamlit
Author    : Ifti Ahmed
Version   : 1.0.0

Overview
--------
This module implements an interactive web interface for
encrypted network traffic and application classification.

The frontend communicates with the FastAPI backend through
HTTP requests and displays the resulting predictions,
confidence scores and class probabilities.

Application Features
--------------------
1. Backend availability monitoring.
2. Classification task selection.
3. Model performance overview.
4. Predefined sample input selection.
5. Editable numerical feature inputs.
6. CSV-based feature input.
7. REST API communication.
8. Classification result visualization.
9. Prediction probability analysis.
10. Input validation and error handling.

The frontend does not train or directly load machine learning
models. All model inference is performed by the FastAPI backend.
"""


# ============================================================
# 1. LIBRARY IMPORTS
# ============================================================

# Standard Python libraries
import os
import json
import math
import hashlib

from pathlib import Path

# Data processing and API communication
import pandas as pd
import requests

# Web application development
import streamlit as st


# ============================================================
# 2. APPLICATION CONFIGURATION
# ============================================================

# Configure the browser tab title and page layout.

st.set_page_config(
    page_title="Network Traffic Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dynamically locate deployment artifacts.

ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts"

# Retrieve the backend URL from an environment variable.
#
# The default address is used during local development.
# Environment variables allow the backend address to be
# configured during Docker or cloud deployment.

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")


# ============================================================
# 3. LOAD APPLICATION METADATA
# ============================================================

@st.cache_data
def load_artifacts():
    """
    Load metadata, sample inputs and model evaluation results.

    Streamlit caching avoids repeatedly reading the same
    files whenever the user interacts with the application.

    Returns
    -------
    tuple
        Model metadata, sample inputs and evaluation metrics.
    """

    # Load model metadata.

    with open(ARTIFACT_DIR / "model_metadata.json") as file:
        metadata = json.load(file)

    # Load sample inputs exported during model optimization.

    with open(ARTIFACT_DIR / "sample_inputs.json") as file:
        samples = json.load(file)

    # Load final held-out test performance metrics.

    metrics = pd.read_csv(
        ARTIFACT_DIR / "metrics" /
        "selected_model_test_metrics.csv"
    )

    return metadata, samples, metrics


metadata, samples, metrics = load_artifacts()


# ============================================================
# 4. BACKEND COMMUNICATION
# ============================================================

def check_backend():
    """
    Verify whether the FastAPI backend is operational
    and whether both classification models are loaded.

    Returns
    -------
    bool
        True if the backend is available and ready.
    """

    try:

        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )

        response.raise_for_status()

        result = response.json()

        loaded = set(result.get("models_loaded", []))

        return (
            result.get("status") == "healthy"
            and {"traffic", "application"}.issubset(loaded)
        )

    except (requests.RequestException, ValueError):

        # Prevent the frontend from crashing when the
        # backend is unavailable.

        return False


def request_prediction(task, features):
    """
    Submit numerical network features to the backend.

    Parameters
    ----------
    task : str
        Traffic or application classification task.

    features : dict
        Numerical network traffic features.

    Returns
    -------
    dict
        Prediction results returned by FastAPI.
    """

    # Send the input features as JSON to the appropriate
    # prediction endpoint.

    response = requests.post(
        f"{API_URL}/predict/{task}",
        json={"features": features},
        timeout=30
    )

    # Raise an exception if the backend returns an
    # unsuccessful HTTP response.

    response.raise_for_status()

    return response.json()


# ============================================================
# 5. APPLICATION HEADER
# ============================================================

st.title("Network Traffic Intelligence")

st.caption(
    "Random Forest-powered encrypted network traffic "
    "and application classification"
)

st.divider()


# ============================================================
# 6. SIDEBAR AND CLASSIFICATION TASK SELECTION
# ============================================================

st.sidebar.header("Classification Settings")

# Check backend availability.

backend_available = check_backend()

if backend_available:

    st.sidebar.success("Backend Online")

else:

    st.sidebar.error("Backend Offline")

    st.sidebar.info(
        "Start the FastAPI server before requesting predictions."
    )


# Allow the user to select a classification task.

task = st.sidebar.radio(
    "Classification Task",
    options=["traffic", "application"],
    format_func=lambda value: {
        "traffic": "Traffic Classification",
        "application": "Application Classification"
    }[value]
)

# Retrieve configuration for the selected model.

config = metadata["models"][task]

expected_features = config["features"]

classes = config["classes"]


st.sidebar.divider()

st.sidebar.subheader("Selected Model")

st.sidebar.write(config["model_name"])

st.sidebar.write("Algorithm: Random Forest")

st.sidebar.write(
    f"Numerical Features: {len(expected_features)}"
)

st.sidebar.write(
    f"Classification Classes: {len(classes)}"
)

with st.sidebar.expander("Available Classes"):

    for label in classes:

        st.write(f"- {label}")


# ============================================================
# 7. MODEL PERFORMANCE OVERVIEW
# ============================================================

st.subheader("Model Performance")

# Retrieve the held-out test results associated with
# the selected classification task.

selected_metrics = metrics[
    metrics["Task"].astype(str).str.lower() == task
].iloc[0]

# Display performance metrics using independent KPI cards.

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Test Accuracy",
    f"{selected_metrics['Test Accuracy (%)']:.2f}%"
)

col2.metric(
    "Macro F1 Score",
    f"{selected_metrics['Macro F1 (%)']:.2f}%"
)

col3.metric(
    "Input Features",
    len(expected_features)
)

col4.metric(
    "Output Classes",
    len(classes)
)

st.caption(
    "Performance metrics are based on the held-out "
    "test dataset from the model optimization experiment."
)

st.divider()


# ============================================================
# 8. INPUT METHOD SELECTION
# ============================================================

st.subheader("Network Flow Input")

# Provide two methods for entering network traffic data:
#
# 1. Load and modify a predefined sample.
# 2. Upload a CSV containing the required features.

input_method = st.radio(
    "Choose an input method",
    [
        "Sample / Manual Input",
        "Upload CSV"
    ],
    horizontal=True
)


# ============================================================
# 9. SAMPLE AND MANUAL FEATURE INPUT
# ============================================================

if input_method == "Sample / Manual Input":

    # Retrieve a previously exported sample belonging
    # to the selected classification task.

    sample = samples[task]

    # Construct a single-row DataFrame using the original
    # feature order expected by the trained model.

    input_data = pd.DataFrame(
        [sample["features"]],
        columns=expected_features
    )

    # Use the sample as a starting point for manual input.

    editor_key = f"sample_{task}"

    st.info(
        "A predefined sample has been loaded. "
        "You can modify the numerical feature values "
        "before requesting a prediction."
    )

    # Display the original sample label for reference.

    st.caption(
        f"Original sample class: {sample['actual_class']}"
    )


# ============================================================
# 10. CSV FEATURE INPUT
# ============================================================

else:

    # Allow users to upload their own structured network
    # traffic data in CSV format.

    uploaded_file = st.file_uploader(
        "Upload network feature data",
        type=["csv"]
    )

    st.caption(
        "The CSV must contain all 64 required numerical "
        "feature columns. One record is classified at a time."
    )

    # Provide a valid CSV example based on the exported
    # sample features.

    example_csv = pd.DataFrame(
        [samples[task]["features"]],
        columns=expected_features
    ).to_csv(index=False)

    st.download_button(
        label="Download Example CSV",
        data=example_csv,
        file_name=f"{task}_sample.csv",
        mime="text/csv"
    )

    # Stop execution until a CSV file has been provided.

    if uploaded_file is None:

        st.stop()

    # Limit the file size for this demonstration application.

    if uploaded_file.size > 1_000_000:

        st.error("CSV file must not exceed 1 MB.")

        st.stop()

    try:

        # Convert uploaded CSV data into a DataFrame.

        uploaded_data = pd.read_csv(uploaded_file)

    except Exception as error:

        st.error(f"Unable to read CSV file: {error}")

        st.stop()


    # --------------------------------------------------------
    # 10.1 Validate uploaded feature schema
    # --------------------------------------------------------

    # Identify missing and unexpected feature columns.

    missing = sorted(
        set(expected_features) - set(uploaded_data.columns)
    )

    unexpected = sorted(
        set(uploaded_data.columns) - set(expected_features)
    )

    # Prevent incorrectly structured data from being
    # submitted to the backend.

    if missing or unexpected:

        st.error("CSV feature schema does not match the model.")

        st.write("Missing features:", missing)

        st.write("Unexpected features:", unexpected)

        st.stop()

    # Ensure that at least one record is available.

    if uploaded_data.empty:

        st.error("The uploaded CSV contains no records.")

        st.stop()


    # --------------------------------------------------------
    # 10.2 Validate numerical values
    # --------------------------------------------------------

    try:

        # Reject non-numerical values while allowing
        # permitted missing numerical values.

        uploaded_data = uploaded_data[
            expected_features
        ].apply(
            pd.to_numeric,
            errors="raise"
        )

    except (ValueError, TypeError):

        st.error(
            "CSV feature values must be numerical or empty."
        )

        st.stop()


    # --------------------------------------------------------
    # 10.3 Select a record for classification
    # --------------------------------------------------------

    selected_row = st.selectbox(
        "Select record",
        options=list(range(len(uploaded_data))),
        format_func=lambda index: f"Record {index + 1}"
    )

    # Extract one record and preserve feature ordering.

    input_data = uploaded_data.iloc[
        [selected_row]
    ].copy()

    # Generate a separate editor identity for each
    # uploaded file, record and classification task.

    file_hash = hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()[:12]

    editor_key = (
        f"csv_{task}_{file_hash}_{selected_row}"
    )


# ============================================================
# 11. INTERACTIVE FEATURE EDITOR
# ============================================================

# Convert the single-row DataFrame into a vertical table.
#
# A vertical layout makes it easier to inspect and modify
# the 64 numerical features.

feature_table = pd.DataFrame({

    "Feature": expected_features,

    "Value": input_data[
        expected_features
    ].iloc[0].astype(float).tolist()
})


# Display editable numerical values.
#
# Feature names are disabled to preserve the required
# model input schema.

edited_features = st.data_editor(

    feature_table,

    key=editor_key,

    disabled=["Feature"],

    hide_index=True,

    num_rows="fixed",

    height=400,

    width="stretch",

    column_config={

        "Feature": st.column_config.TextColumn(
            "Network Feature",
            width="large"
        ),

        "Value": st.column_config.NumberColumn(
            "Numerical Value"
        )
    }
)

st.caption(
    f"{len(expected_features)} required numerical features."
)

st.divider()


# ============================================================
# 12. PREDICTION REQUEST
# ============================================================

st.subheader("Classification Results")

# Disable prediction requests if the backend is offline.

predict_button = st.button(

    "Run Classification",

    type="primary",

    disabled=not backend_available
)


if predict_button:

    # --------------------------------------------------------
    # 12.1 Prepare prediction payload
    # --------------------------------------------------------

    # Construct a JSON-compatible dictionary containing
    # the edited feature names and numerical values.

    features = {}

    for _, row in edited_features.iterrows():

        value = row["Value"]

        # Convert missing numerical values into None.
        #
        # The fitted backend imputer will handle these
        # missing values during inference.

        if pd.isna(value):

            features[row["Feature"]] = None

        else:

            # Convert numerical values into standard
            # Python floats for JSON serialization.

            value = float(value)

            # Reject infinite numerical values.

            if not math.isfinite(value):

                st.error(
                    "Feature values must be finite numbers."
                )

                st.stop()

            features[row["Feature"]] = value


    # --------------------------------------------------------
    # 12.2 Communicate with FastAPI
    # --------------------------------------------------------

    try:

        # Display a loading indicator while waiting
        # for the backend prediction response.

        with st.spinner(
            "Analyzing network traffic..."
        ):

            result = request_prediction(
                task,
                features
            )


        # ----------------------------------------------------
        # 12.3 Display classification results
        # ----------------------------------------------------

        st.success(
            "Classification completed successfully."
        )

        result_col1, result_col2, result_col3 = st.columns(3)

        result_col1.metric(
            "Predicted Class",
            result["prediction"]
        )

        result_col2.metric(
            "Prediction Confidence",
            f"{result['confidence'] * 100:.2f}%"
        )

        result_col3.metric(
            "Features Used",
            result["features_used"]
        )

        st.caption(
            "Confidence represents the model's highest "
            "estimated class probability. It is not a "
            "guarantee of prediction correctness."
        )


        # ----------------------------------------------------
        # 12.4 Visualize class probabilities
        # ----------------------------------------------------

        st.subheader("Class Probability Distribution")

        # Convert the returned probability dictionary
        # into a structured Pandas DataFrame.

        probability_data = pd.DataFrame(

            list(result["probabilities"].items()),

            columns=["Class", "Probability"]
        )

        # Convert probability values into percentages.

        probability_data["Probability (%)"] = (
            probability_data["Probability"] * 100
        )

        # Arrange classes by descending probability.

        probability_data = probability_data.sort_values(

            "Probability (%)",

            ascending=False
        )


        # Create chart and table side by side.

        chart_col, table_col = st.columns([2, 1])

        with chart_col:

            st.bar_chart(
                probability_data.set_index("Class")[
                    "Probability (%)"
                ],
                horizontal=True
            )

        with table_col:

            st.dataframe(

                probability_data[
                    ["Class", "Probability (%)"]
                ].round(2),

                hide_index=True,

                width="stretch"
            )


        # ----------------------------------------------------
        # 12.5 Display the original API response
        # ----------------------------------------------------

        # Allow technical users to inspect the full
        # structured JSON response from FastAPI.

        with st.expander("View Raw API Response"):

            st.json(result)


    # --------------------------------------------------------
    # 12.6 Handle backend communication errors
    # --------------------------------------------------------

    except requests.exceptions.Timeout:

        st.error(
            "The prediction request timed out. "
            "Please try again."
        )

    except requests.exceptions.ConnectionError:

        st.error(
            "Unable to connect to the backend server."
        )

    except requests.exceptions.HTTPError as error:

        st.error(f"Prediction request failed: {error}")

        if error.response is not None:

            st.code(error.response.text)

    except (requests.RequestException, ValueError) as error:

        st.error(f"Application error: {error}")


# ============================================================
# 13. MODEL EVALUATION SUMMARY
# ============================================================

st.divider()

with st.expander("Model Evaluation Summary"):

    # Display the original evaluation results exported
    # from the Kaggle model optimization experiment.

    st.dataframe(

        metrics,

        hide_index=True,

        width="stretch"
    )


# ============================================================
# 14. APPLICATION INFORMATION
# ============================================================

st.caption(
    "Experimental machine learning application developed "
    "using CIC-Darknet2020 data, Random Forest, FastAPI "
    "and Streamlit. Not validated for production security "
    "monitoring."
)

st.caption(
    "Developed by Ifti Ahmed"
)