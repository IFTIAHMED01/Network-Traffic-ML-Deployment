"""
Network Traffic Machine Learning Deployment
===========================================

Module    : Backend API
Framework : FastAPI
Algorithm : Random Forest
Author    : Ifti Ahmed
Version   : 1.0.0

Overview
--------
This module implements a REST API for encrypted network traffic
and application classification using pre-trained Random Forest
models developed and evaluated in Kaggle.

The backend acts as an interface between the trained machine
learning models and external applications, including the
Streamlit frontend.

Backend Workflow
----------------
1. Import required libraries and dependencies.
2. Locate deployment artifacts and model metadata.
3. Verify model integrity using SHA-256 checksums.
4. Load and validate pre-trained Random Forest models.
5. Initialize the FastAPI application.
6. Receive and validate incoming prediction requests.
7. Arrange input features according to the training schema.
8. Perform machine learning inference.
9. Calculate prediction confidence and class probabilities.
10. Return structured JSON responses to the client.

API Endpoints
-------------
GET  /                    : API information
GET  /health              : Backend and model health status
GET  /models              : Model metadata
POST /predict/traffic     : Network traffic classification
POST /predict/application : Network application classification

This module performs model inference only. Data preprocessing
for training, feature engineering, model optimization and
evaluation are conducted separately in the model optimization
notebook.

The deployed models contain the fitted preprocessing pipelines
required to process incoming prediction inputs.
"""


# ============================================================
# 1. LIBRARY IMPORTS
# ============================================================

# Standard Python libraries
import json
import hashlib

from pathlib import Path
from contextlib import asynccontextmanager

# Machine learning and numerical processing libraries
import joblib
import numpy as np
import pandas as pd

# REST API development and request validation
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict


# ============================================================
# 2. PROJECT CONFIGURATION
# ============================================================

# Dynamically locate the artifacts directory relative to this
# Python file instead of using a machine-specific absolute path.
#
# This allows the backend to operate across GitHub Codespaces,
# Docker containers and cloud deployment environments.

ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts"


# Dictionary used to store trained models in memory.
# Models are loaded once during application startup and reused
# for subsequent prediction requests.

MODELS = {}


# ============================================================
# 3. MODEL METADATA LOADING
# ============================================================

# Load the metadata exported from the Kaggle training notebook.
#
# Metadata contains:
# - Model file locations
# - Expected numerical features
# - Feature ordering
# - Classification labels
# - Model checksums
# - Training dependency versions
#
# This avoids manually hardcoding model-specific information
# throughout the backend.

with open(ARTIFACT_DIR / "model_metadata.json") as file:
    METADATA = json.load(file)


# ============================================================
# 4. APPLICATION LIFECYCLE AND MODEL INITIALIZATION
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application startup and shutdown operations.

    During startup:
        1. Locate exported model files.
        2. Verify model file integrity.
        3. Deserialize trained models.
        4. Validate feature schemas.
        5. Validate classification labels.
        6. Configure inference parallelism.
        7. Store verified models in memory.

    During normal shutdown:
        Release references to the loaded models.

    Raises
    ------
    RuntimeError
        If model integrity, feature schema or class mapping
        verification fails.
    """

    # Iterate through all classification tasks defined
    # in the exported model metadata.

    for task, config in METADATA["models"].items():

        # ----------------------------------------------------
        # 4.1 Locate the trained model
        # ----------------------------------------------------

        # Construct the complete path to the serialized
        # Random Forest model.

        path = ARTIFACT_DIR / config["model_file"]


        # ----------------------------------------------------
        # 4.2 Verify model integrity
        # ----------------------------------------------------

        # Read the model file and calculate its SHA-256 checksum.
        #
        # A checksum acts as a digital fingerprint that helps
        # detect accidental file corruption or modification.

        checksum = hashlib.sha256(path.read_bytes()).hexdigest()

        # Compare the calculated checksum with the original
        # checksum recorded during model export in Kaggle.

        if checksum != config["sha256"]:
            raise RuntimeError(f"Model integrity failed: {task}")


        # ----------------------------------------------------
        # 4.3 Deserialize the trained model
        # ----------------------------------------------------

        # Load the previously trained machine learning pipeline
        # into memory without performing additional training.
        #
        # The model artifact includes the fitted preprocessing
        # pipeline and Random Forest classifier.
        #
        # Joblib files should only be loaded from trusted sources.

        model = joblib.load(path)


        # ----------------------------------------------------
        # 4.4 Validate the feature schema
        # ----------------------------------------------------

        # Ensure that the features expected by the loaded model
        # exactly match the feature names and ordering recorded
        # in the original metadata.
        #
        # Incorrect feature ordering may otherwise produce
        # invalid or unreliable predictions.

        if list(model.feature_names_in_) != config["features"]:
            raise RuntimeError(f"Feature schema mismatch: {task}")


        # ----------------------------------------------------
        # 4.5 Validate classification labels
        # ----------------------------------------------------

        # Confirm that the model's classification labels and
        # their ordering match the original metadata.
        #
        # This is necessary for correctly associating predicted
        # probabilities with their corresponding classes.

        if model.classes_.tolist() != config["classes"]:
            raise RuntimeError(f"Class mapping mismatch: {task}")


        # ----------------------------------------------------
        # 4.6 Configure inference resources
        # ----------------------------------------------------

        # Restrict Random Forest inference to a single worker.
        #
        # This reduces parallel CPU usage and helps make
        # resource consumption more predictable in lightweight
        # Docker and cloud hosting environments.
        #
        # This configuration does not retrain the model.

        model.set_params(classifier__n_jobs=1)


        # ----------------------------------------------------
        # 4.7 Register the verified model
        # ----------------------------------------------------

        # Store the verified model in the global dictionary
        # using its classification task as the associated key.
        #
        # Subsequent API requests can reuse this model without
        # repeatedly loading it from disk.

        MODELS[task] = model

        # Display successful model initialization.

        print(f"Model loaded and verified: {task}")


    # Yield control to FastAPI after startup initialization.
    #
    # At this point, the application can begin accepting
    # incoming API requests.

    yield


    # --------------------------------------------------------
    # 4.8 Application shutdown
    # --------------------------------------------------------

    # Remove references to loaded models during normal
    # application shutdown.

    MODELS.clear()


# ============================================================
# 5. FASTAPI APPLICATION INITIALIZATION
# ============================================================

# Create the REST API application and configure its
# title, description, version and lifecycle management.
#
# FastAPI also generates interactive Swagger documentation
# at the /docs endpoint.

app = FastAPI(
    title="Network Traffic Classification API",
    description="Random Forest inference for encrypted network flows",
    version="1.0.0",
    lifespan=lifespan
)


# ============================================================
# 6. REQUEST SCHEMA AND DATA VALIDATION
# ============================================================

class PredictionRequest(BaseModel):
    """
    Define the expected structure of prediction requests.

    Attributes
    ----------
    features : dict[str, float | None]
        Dictionary containing numerical network traffic features.

        Dictionary keys represent feature names, while values
        represent numerical measurements or permitted missing
        values.

        The complete feature schema is validated separately
        against the selected model's metadata.
    """

    # Configure strict request validation.

    model_config = ConfigDict(

        # Reject additional fields outside the defined
        # request schema.
        extra="forbid",

        # Reject infinite and NaN numerical inputs.
        allow_inf_nan=False,

        # Prevent inappropriate automatic type conversion,
        # such as converting numerical strings into numbers.
        strict=True
    )

    # Define the feature dictionary accepted by the API.
    #
    # Missing numerical values represented by None are allowed
    # because the exported model contains a fitted imputer
    # capable of handling missing values.

    features: dict[str, float | None]


# ============================================================
# 7. GENERAL API ENDPOINT
# ============================================================

@app.get("/")
def root():
    """
    Return general information about the backend application.

    This endpoint confirms that the API is running and provides
    the location of the interactive API documentation.

    Returns
    -------
    dict
        Application name, operational status and documentation
        endpoint.
    """

    return {
        "application": "Network Traffic ML Deployment",
        "status": "running",
        "documentation": "/docs"
    }


# ============================================================
# 8. HEALTH CHECK ENDPOINT
# ============================================================

@app.get("/health")
def health():
    """
    Return the operational status of the backend.

    This endpoint reports the classification models currently
    loaded in memory.

    Health endpoints can be used by monitoring systems,
    Docker containers and cloud deployment environments.

    Returns
    -------
    dict
        Backend status and available classification tasks.
    """

    return {
        "status": "healthy",
        "models_loaded": list(MODELS.keys())
    }


# ============================================================
# 9. MODEL INFORMATION ENDPOINT
# ============================================================

@app.get("/models")
def model_information():
    """
    Return metadata describing the deployed machine learning
    models.

    The returned information includes model configurations,
    required features, classification labels and artifact
    verification details.

    External applications can use this information to prepare
    prediction requests according to the required input schema.

    Returns
    -------
    dict
        Metadata for all available classification models.
    """

    return METADATA["models"]


# ============================================================
# 10. MODEL PREDICTION ENDPOINT
# ============================================================

@app.post("/predict/{task}")
def predict(task: str, request: PredictionRequest):
    """
    Perform network traffic or application classification.

    Parameters
    ----------
    task : str
        Classification task requested by the client.

        Supported values:
        - traffic
        - application

    request : PredictionRequest
        Validated request containing numerical network traffic
        features.

    Returns
    -------
    dict
        Classification task, predicted class, confidence score,
        probabilities for all available classes and the number
        of input features used.

    Raises
    ------
    HTTPException (404)
        If the requested classification task is unsupported.

    HTTPException (422)
        If required features are missing, unexpected features
        are provided or numerical values exceed the supported
        range.
    """


    # --------------------------------------------------------
    # 10.1 Validate classification task
    # --------------------------------------------------------

    # Check whether the requested classification model
    # is currently available in memory.
    #
    # Return HTTP 404 if an unsupported task is requested.

    if task not in MODELS:
        raise HTTPException(404, "Unknown classification task")


    # --------------------------------------------------------
    # 10.2 Retrieve model configuration
    # --------------------------------------------------------

    # Retrieve metadata associated with the requested task.
    #
    # The expected feature list defines the exact input schema
    # required by the trained machine learning model.

    config = METADATA["models"][task]
    expected = config["features"]


    # --------------------------------------------------------
    # 10.3 Validate required input features
    # --------------------------------------------------------

    # Identify features required by the model but missing
    # from the client's prediction request.

    missing = sorted(set(expected) - set(request.features))

    # Identify features submitted by the client that are
    # not part of the model's expected feature schema.

    unexpected = sorted(set(request.features) - set(expected))

    # Reject requests containing missing or unexpected features.
    #
    # HTTP 422 indicates that the submitted input cannot be
    # processed according to the required prediction schema.

    if missing or unexpected:

        raise HTTPException(
            status_code=422,
            detail={
                "missing_features": missing,
                "unexpected_features": unexpected
            }
        )


    # --------------------------------------------------------
    # 10.4 Validate numerical feature ranges
    # --------------------------------------------------------

    # Determine the maximum representable float32 value.
    #
    # Scikit-learn's Random Forest implementation uses float32
    # input internally. Extremely large numerical values could
    # otherwise cause overflow or inference errors.

    limit = float(np.finfo(np.float32).max)

    # Check all provided numerical feature values.
    #
    # None is permitted and will be handled by the fitted
    # imputation component of the machine learning pipeline.

    for value in request.features.values():

        if value is not None and abs(value) > limit:
            raise HTTPException(
                422, "Feature value exceeds supported numerical range"
            )


    # --------------------------------------------------------
    # 10.5 Prepare input data for inference
    # --------------------------------------------------------

    # Convert the incoming feature dictionary into a
    # single-row Pandas DataFrame.
    #
    # The columns argument preserves the exact feature ordering
    # used during model training.
    #
    # The dtype argument converts the input representation
    # into numerical values suitable for model inference,
    # representing None values as missing numerical values.

    row = pd.DataFrame(
        [request.features],
        columns=expected,
        dtype=float
    )


    # --------------------------------------------------------
    # 10.6 Retrieve the trained model
    # --------------------------------------------------------

    # Access the appropriate model from memory.
    #
    # Models were already loaded and verified during startup,
    # so no additional model loading or training is required.

    model = MODELS[task]


    # --------------------------------------------------------
    # 10.7 Perform machine learning inference
    # --------------------------------------------------------

    # Generate estimated probabilities for all available
    # classification labels.
    #
    # The fitted preprocessing pipeline handles missing
    # numerical values before classification.
    #
    # predict_proba returns one probability array per input
    # record. Index [0] retrieves the result for the single
    # submitted network flow.

    probabilities = model.predict_proba(row)[0]


    # --------------------------------------------------------
    # 10.8 Determine the predicted class
    # --------------------------------------------------------

    # Retrieve the classification labels in model-defined
    # probability ordering.

    classes = model.classes_

    # Identify the index corresponding to the highest
    # estimated class probability.
    #
    # The class with the highest probability is selected
    # as the final prediction.

    index = int(np.argmax(probabilities))


    # --------------------------------------------------------
    # 10.9 Generate structured prediction response
    # --------------------------------------------------------

    # Return the prediction results in JSON-compatible format.
    #
    # NumPy values are converted into standard Python types
    # to ensure compatibility with JSON serialization.
    #
    # The confidence score represents the model's highest
    # estimated class probability, not a guaranteed measure
    # of prediction correctness.

    return {
        "task": task,

        # Final predicted classification label.
        "prediction": str(classes[index]),

        # Highest estimated class probability.
        "confidence": float(probabilities[index]),

        # Probability estimates for every available class.
        "probabilities": {
            str(label): float(probability)
            for label, probability in zip(classes, probabilities)
        },

        # Number of numerical features used for inference.
        "features_used": len(expected)
    }