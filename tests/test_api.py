"""
Network Traffic Machine Learning Deployment
===========================================

Module    : Automated API Testing
Framework : Pytest
Author    : Ifti Ahmed

Overview
--------
This module implements automated functional and integration
tests for the FastAPI machine learning backend.

The test suite verifies backend availability, model metadata,
prediction consistency, request validation, numerical boundaries,
missing value handling and error responses.

Testing Categories
------------------
1. Smoke testing
2. API functional testing
3. Model integration testing
4. Input schema validation
5. Negative testing
6. Numerical boundary testing
7. Missing value handling
8. Prediction consistency

Tests use FastAPI TestClient to execute API requests without
requiring a separately running web server.
"""


# ============================================================
# 1. LIBRARY IMPORTS
# ============================================================

import json

from pathlib import Path

import numpy as np
import pytest

from fastapi.testclient import TestClient

from backend.main import app


# ============================================================
# 2. TEST CONFIGURATION
# ============================================================

# Locate the deployment artifacts relative to this test file.

ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts"

# Load original model metadata.

with open(ARTIFACT_DIR / "model_metadata.json") as file:
    METADATA = json.load(file)

# Load reference samples and original model predictions.

with open(ARTIFACT_DIR / "sample_inputs.json") as file:
    SAMPLES = json.load(file)

# Define the classification tasks covered by the test suite.

TASKS = ["traffic", "application"]


# ============================================================
# 3. PYTEST FIXTURE
# ============================================================

@pytest.fixture(scope="module")
def client():
    """
    Initialize the FastAPI test client.

    Module scope allows all tests in this file to reuse the
    same client and loaded machine learning models.

    The context manager executes FastAPI startup and shutdown
    operations automatically.
    """

    with TestClient(app) as test_client:

        yield test_client


# ============================================================
# 4. SMOKE TESTING
# ============================================================

def test_root_endpoint(client):
    """Verify general API availability."""

    response = client.get("/")

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "running"

    assert result["documentation"] == "/docs"


def test_health_endpoint(client):
    """Verify backend health and model availability."""

    response = client.get("/health")

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "healthy"

    assert set(result["models_loaded"]) == set(TASKS)


# ============================================================
# 5. MODEL METADATA TESTING
# ============================================================

@pytest.mark.parametrize("task", TASKS)
def test_model_metadata(client, task):
    """
    Verify model feature schemas and classification labels.

    Parameterization executes the same test independently
    for traffic and application classification.
    """

    response = client.get("/models")

    assert response.status_code == 200

    result = response.json()

    assert task in result

    config = result[task]

    assert config["feature_count"] == 64

    assert config["features"] == METADATA["models"][task]["features"]

    expected_class_count = 4 if task == "traffic" else 8

    assert len(config["classes"]) == expected_class_count

    assert config["classes"] == METADATA["models"][task]["classes"]


# ============================================================
# 6. MODEL PREDICTION AND INTEGRATION TESTING
# ============================================================

@pytest.mark.parametrize("task", TASKS)
def test_sample_prediction(client, task):
    """
    Verify backend predictions using the original exported
    reference samples.

    The predicted class must match the reference prediction
    generated in the Kaggle optimization notebook.
    """

    sample = SAMPLES[task]

    response = client.post(

        f"/predict/{task}",

        json={"features": sample["features"]}
    )

    assert response.status_code == 200

    result = response.json()

    # Verify classification task and predicted label.

    assert result["task"] == task

    assert result["prediction"] == sample["model_prediction"]

    # Verify the number of processed numerical features.

    assert result["features_used"] == 64

    # Verify the probability distribution.

    probabilities = result["probabilities"]

    expected_classes = METADATA["models"][task]["classes"]

    assert set(probabilities) == set(expected_classes)

    assert all(

        0 <= probability <= 1

        for probability in probabilities.values()
    )

    # All class probabilities should sum to approximately 1.

    assert sum(probabilities.values()) == pytest.approx(
        1.0,
        abs=1e-6
    )

    # Confidence must match the predicted class probability.

    assert result["confidence"] == pytest.approx(
        probabilities[result["prediction"]]
    )

    # The predicted class must have the highest probability.

    assert result["confidence"] == pytest.approx(
        max(probabilities.values())
    )


# ============================================================
# 7. FEATURE ORDER CONSISTENCY TESTING
# ============================================================

@pytest.mark.parametrize("task", TASKS)
def test_feature_order_consistency(client, task):
    """
    Verify that rearranging the submitted feature dictionary
    does not affect the prediction.

    The backend should restore the original feature ordering
    before performing machine learning inference.
    """

    features = SAMPLES[task]["features"].copy()

    # Reverse the order of the submitted feature dictionary.

    reversed_features = dict(
        reversed(list(features.items()))
    )

    original_response = client.post(

        f"/predict/{task}",

        json={"features": features}
    )

    reordered_response = client.post(

        f"/predict/{task}",

        json={"features": reversed_features}
    )

    assert original_response.status_code == 200

    assert reordered_response.status_code == 200

    original = original_response.json()

    reordered = reordered_response.json()

    assert original["prediction"] == reordered["prediction"]

    assert original["confidence"] == pytest.approx(
        reordered["confidence"]
    )

    assert original["probabilities"] == pytest.approx(
        reordered["probabilities"]
    )


# ============================================================
# 8. MISSING VALUE HANDLING
# ============================================================

@pytest.mark.parametrize("task", TASKS)
def test_missing_numerical_value(client, task):
    """
    Verify that permitted missing numerical values are
    processed by the fitted imputation pipeline.
    """

    features = SAMPLES[task]["features"].copy()

    # Replace one numerical value with None while preserving
    # the required feature name.

    first_feature = next(iter(features))

    features[first_feature] = None

    response = client.post(

        f"/predict/{task}",

        json={"features": features}
    )

    assert response.status_code == 200

    result = response.json()

    assert result["features_used"] == 64

    assert result["prediction"] in METADATA["models"][task]["classes"]

    assert sum(result["probabilities"].values()) == pytest.approx(
        1.0,
        abs=1e-6
    )


# ============================================================
# 9. NEGATIVE TESTING — UNSUPPORTED CLASSIFICATION TASK
# ============================================================

def test_unknown_classification_task(client):
    """Verify rejection of unsupported classification tasks."""

    response = client.post(

        "/predict/unknown",

        json={"features": SAMPLES["traffic"]["features"]}
    )

    assert response.status_code == 404

    assert response.json()["detail"] == "Unknown classification task"


# ============================================================
# 10. NEGATIVE TESTING — MISSING FEATURES
# ============================================================

@pytest.mark.parametrize("task", TASKS)
def test_missing_required_feature(client, task):
    """Verify rejection of requests missing required features."""

    features = SAMPLES[task]["features"].copy()

    # Remove one required feature completely.

    removed_feature = next(iter(features))

    del features[removed_feature]

    response = client.post(

        f"/predict/{task}",

        json={"features": features}
    )

    assert response.status_code == 422

    detail = response.json()["detail"]

    assert removed_feature in detail["missing_features"]


# ============================================================
# 11. NEGATIVE TESTING — UNEXPECTED FEATURES
# ============================================================

@pytest.mark.parametrize("task", TASKS)
def test_unexpected_feature(client, task):
    """Verify rejection of unrecognized input features."""

    features = SAMPLES[task]["features"].copy()

    # Add a feature that does not belong to the model schema.

    features["invalid_feature"] = 100

    response = client.post(

        f"/predict/{task}",

        json={"features": features}
    )

    assert response.status_code == 422

    detail = response.json()["detail"]

    assert "invalid_feature" in detail["unexpected_features"]


# ============================================================
# 12. NUMERICAL BOUNDARY TESTING
# ============================================================

@pytest.mark.parametrize("task", TASKS)
def test_numerical_overflow(client, task):
    """
    Verify rejection of numerical inputs exceeding the
    maximum representable float32 value.
    """

    features = SAMPLES[task]["features"].copy()

    first_feature = next(iter(features))

    # Generate a numerical value outside the supported
    # float32 representable range.

    features[first_feature] = float(
        np.finfo(np.float32).max
    ) * 2

    response = client.post(

        f"/predict/{task}",

        json={"features": features}
    )

    assert response.status_code == 422

    assert response.json()["detail"] == (
        "Feature value exceeds supported numerical range"
    )


# ============================================================
# 13. NEGATIVE TESTING — INVALID DATA TYPES
# ============================================================

@pytest.mark.parametrize(
    "invalid_value",
    ["not-a-number", "123.4"]
)
def test_invalid_feature_type(client, invalid_value):
    """
    Verify that strict request validation rejects
    non-numerical strings and numerical strings.
    """

    features = SAMPLES["traffic"]["features"].copy()

    first_feature = next(iter(features))

    features[first_feature] = invalid_value

    response = client.post(

        "/predict/traffic",

        json={"features": features}
    )

    assert response.status_code == 422


# ============================================================
# 14. NEGATIVE TESTING — INVALID REQUEST STRUCTURE
# ============================================================

def test_unexpected_request_field(client):
    """Verify rejection of additional request-level fields."""

    response = client.post(

        "/predict/traffic",

        json={
            "features": SAMPLES["traffic"]["features"],
            "unexpected_field": True
        }
    )

    assert response.status_code == 422


def test_missing_request_body(client):
    """Verify rejection of requests without required input."""

    response = client.post(

        "/predict/traffic",

        json={}
    )

    assert response.status_code == 422