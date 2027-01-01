# Network Traffic ML Deployment

An end-to-end machine learning application for encrypted network traffic
and application classification using optimized Random Forest models,
FastAPI, Streamlit, Pytest, Docker and Microsoft Azure Container Apps.

![Python](https://img.shields.io/badge/Python-3.13.18-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-21%2F21%20Passed-44A833?logo=pytest&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Verified-2496ED?logo=docker&logoColor=white)
![Azure](https://img.shields.io/badge/Azure-Deployment%20Pending-0078D4)

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Project Objectives](#2-project-objectives)
3. [System Architecture](#3-system-architecture)
4. [Technology Stack](#4-technology-stack)
5. [Dataset and Preprocessing](#5-dataset-and-preprocessing)
6. [Feature Selection and Model Optimization](#6-feature-selection-and-model-optimization)
7. [Final Model Evaluation](#7-final-model-evaluation)
8. [Model Serialization and Artifact Verification](#8-model-serialization-and-artifact-verification)
9. [FastAPI Backend Development](#9-fastapi-backend-development)
10. [Streamlit Frontend Development](#10-streamlit-frontend-development)
11. [Software Testing and Verification](#11-software-testing-and-verification)
12. [Docker Containerization](#12-docker-containerization)
13. [Microsoft Azure Deployment](#13-microsoft-azure-deployment)
14. [Repository Structure](#14-repository-structure)
15. [Installation and Execution](#15-installation-and-execution)
16. [Project Limitations](#16-project-limitations)
17. [Project Status](#17-project-status)
18. [References](#18-references)
19. [Author](#19-author)

---

## 1. Project Overview

Encrypted network traffic classification is an important application of
machine learning in network analytics, cybersecurity and traffic
management.

This project extends previous ET-BERT encrypted traffic classification
and feature importance experiments by developing a standalone machine
learning deployment application using Random Forest classifiers.

Full-feature and reduced-feature Random Forest models were evaluated
to determine their suitability for deployment. The selected models
were serialized and integrated into a REST API backend and an
interactive web application.

The application supports two classification tasks:

### Traffic Classification

Classification of network traffic into four categories:

- Non-Tor
- NonVPN
- Tor
- VPN

### Application Classification

Classification of network traffic into eight application categories:

- Audio-Streaming
- Browsing
- Chat
- Email
- File-Transfer
- P2P
- VOIP
- Video-Streaming

The project covers the machine learning application development
lifecycle, from experimental model evaluation to backend integration,
frontend development, automated testing and containerization.

Microsoft Azure Container Apps has been selected as the cloud
deployment platform.

**Current status:** The application has been implemented, tested,
containerized and uploaded to GitHub. Azure deployment is pending.

---

## 2. Project Objectives

The primary objectives of this project are to:

- Extend previous encrypted traffic classification experiments.
- Compare full-feature and reduced-feature Random Forest models.
- Evaluate classification performance using consistent data partitions.
- Select suitable models based on validation performance.
- Export reproducible machine learning deployment artifacts.
- Develop a REST API for model inference using FastAPI.
- Develop an interactive prediction interface using Streamlit.
- Implement automated API and model integration tests using Pytest.
- Containerize the application using Docker.
- Deploy the containerized application to Microsoft Azure.
- Maintain documented and reproducible implementation workflows.

---

## 3. System Architecture

The application follows a frontend-backend architecture in which
Streamlit provides the user interface and FastAPI performs machine
learning inference.

The trained machine learning models are loaded by the backend during
application startup rather than being retrained for each request.

```mermaid
flowchart TD

    A[CIC-Darknet2020 Dataset] --> B[Data Preprocessing]

    B --> C[Feature Selection and Recovery]

    C --> D[Random Forest Model Comparison]

    D --> E[Model Selection and Test Evaluation]

    E --> F[Serialized Models and Metadata]

    F --> G[FastAPI Backend]

    H[Streamlit Frontend] <-->|HTTP and JSON| G

    G <-->|Inference| F

    H <-->|User Interaction| I[Web Browser]

    J[Pytest Automated Tests] --> G

    G --> K[Docker Packaging]

    H --> K

    F --> K

    K --> L[Azure Container Apps - Planned]
```

### Application Components

| Component | Responsibility |
|---|---|
| Model Optimization Notebook | Preprocessing, training, comparison and evaluation |
| Model Artifacts | Serialized models, metadata and evaluation results |
| FastAPI Backend | Validation, inference and REST API responses |
| Streamlit Frontend | User interaction and prediction visualization |
| Pytest Test Suite | Automated API and model integration verification |
| Docker Container | Portable application runtime |
| Azure Container Apps | Planned managed cloud hosting |

---

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.13.18 | Primary programming language |
| NumPy 2.1.3 | Numerical computation |
| Pandas 2.3.3 | Data processing and feature preparation |
| Scikit-learn 1.6.1 | Random Forest training and inference |
| Joblib 1.6.0 | Model serialization and deserialization |
| FastAPI | REST API development |
| Uvicorn | ASGI application server |
| Pydantic | Request schema validation |
| Streamlit | Interactive frontend development |
| Requests | HTTP communication |
| Pytest 9.2.0 | Automated API testing |
| Docker | Application containerization |
| Kaggle | Model training and experimental evaluation |
| GitHub Codespaces | Application development environment |
| GitHub | Source control and project hosting |
| GitHub Container Registry | Planned container image distribution |
| Microsoft Azure Container Apps | Planned cloud deployment |

Exact installed dependency versions are recorded in
`requirements-lock.txt`.

---

## 5. Dataset and Preprocessing

### 5.1 Dataset

The project uses the CIC-Darknet2020 dataset from the Canadian
Institute for Cybersecurity (CIC).

The dataset contains numerical network flow characteristics
associated with different traffic and application categories.

The model optimization experiment uses the dataset version and
preprocessing workflow documented in the accompanying Kaggle notebook.

### 5.2 Dataset Summary

| Description | Value |
|---|---:|
| Records used in the model optimization experiment | 141,530 |
| Original numerical features | 79 |
| Constant numerical features removed | 15 |
| Usable numerical features | 64 |
| Reduction through constant feature removal | 18.99% |
| Classification tasks | 2 |

### 5.3 Dataset Partitioning

The dataset was divided into training, validation and testing
partitions.

| Partition | Records | Percentage |
|---|---:|---:|
| Training | 113,201 | Approximately 80% |
| Validation | 14,167 | Approximately 10% |
| Testing | 14,162 | Approximately 10% |
| **Total** | **141,530** | **100%** |

The experiment used grouped, stratified partitioning based on
identical raw feature groups to reduce the risk of identical
feature records appearing across different partitions.

A random seed of `7` was used for reproducibility.

Capture-level independence was not established; therefore,
the resulting metrics should be interpreted within the scope
of this experimental dataset and partitioning strategy.

### 5.4 Data Preprocessing

Preprocessing included:

1. Numerical feature identification.
2. Handling of non-finite and missing numerical values.
3. Dataset partitioning.
4. Identification and removal of constant features.
5. Training-derived median imputation.
6. Feature schema verification.

Imputation statistics were fitted using training data rather than
using validation or test data.

The final preprocessing verification identified no remaining
missing values in the prepared training, validation and test
partitions.

The exported machine learning pipelines also include fitted
imputation components for handling permitted missing numerical
values during application inference.

---

## 6. Feature Selection and Model Optimization

### 6.1 Feature Selection Strategy

Feature selection was based on previously generated feature
importance experiments using:

- Mutual Information
- Random Forest feature importance
- Combined feature ranking

The original selected feature rankings were recovered for both
classification tasks.

Two model variants were evaluated for each task:

- Full-feature model using 64 numerical features.
- Reduced-feature model using 10 selected numerical features.

The reduced-feature configuration represents an 87.34% reduction
relative to the original 79 numerical features.

### 6.2 Random Forest Configuration

The candidate Random Forest classifiers used the following
shared configuration:

| Hyperparameter | Value |
|---|---|
| Number of estimators | 100 |
| Maximum tree depth | 20 |
| Minimum samples per leaf | 2 |
| Maximum features | sqrt |
| Class weighting | balanced |
| Random state | 7 |
| Training parallelism | 4 workers |

Class weighting was used to address differences in class representation.

The same experimental settings and validation partitions were used
to support a consistent comparison between the full-feature and
reduced-feature models.

### 6.3 Validation Performance Comparison

| Model | Features | Validation Accuracy | Macro F1 | Training Time | Model Size |
|---|---:|---:|---:|---:|---:|
| rf_traffic_64 | 64 | 98.5742% | 96.8419% | 14.72 s | 7.90 MiB |
| rf_traffic_10 | 10 | 97.7906% | 95.1228% | 9.38 s | 10.41 MiB |
| rf_application_64 | 64 | 90.3579% | 81.2014% | 18.22 s | 28.31 MiB |
| rf_application_10 | 10 | 89.2850% | 79.6287% | 11.57 s | 30.84 MiB |

A total of four candidate models were trained and evaluated.

Total model comparison execution time was approximately 63.67 seconds
in the recorded Kaggle environment.

### 6.4 Model Selection

The reduced-feature models demonstrated shorter training times.
However, both produced lower validation Macro F1 scores and larger
serialized model files than their full-feature counterparts.

A predefined Macro F1 tolerance of one percentage point was used
to assess whether the reduced-feature models offered an acceptable
performance trade-off.

| Classification Task | Macro F1 Difference | Selected Model |
|---|---:|---|
| Traffic | 1.7191 percentage points | rf_traffic_64 |
| Application | 1.5727 percentage points | rf_application_64 |

Since both performance differences exceeded the predefined
tolerance, the 64-feature models were selected for deployment.

The final model selection was based on validation results rather
than held-out test performance.

---

## 7. Final Model Evaluation

The selected Random Forest models were evaluated on the held-out
test partition.

### 7.1 Final Test Performance

| Metric | Traffic Classification | Application Classification |
|---|---:|---:|
| Selected Model | rf_traffic_64 | rf_application_64 |
| Numerical Features | 64 | 64 |
| Output Classes | 4 | 8 |
| Test Samples | 14,162 | 14,162 |
| Test Accuracy | 98.6866% | 90.3968% |
| Macro F1 Score | 97.0742% | 81.4852% |
| Weighted F1 Score | 98.6874% | 90.6261% |
| Balanced Accuracy | 96.6210% | 83.2380% |

The traffic classification model demonstrated stronger overall
classification performance than the application classification model.

The difference between accuracy and Macro F1 in application
classification also highlights the importance of evaluating
class-level performance rather than relying exclusively on
overall accuracy.

### 7.2 Evaluation Artifacts

The following experimental results are included in the repository:

- Candidate model comparison results.
- Selected model test performance.
- Traffic classification report.
- Application classification report.
- Traffic confusion matrix.
- Application confusion matrix.

These files are available in:

[`artifacts/metrics/`](artifacts/metrics/)

---

## 8. Model Serialization and Artifact Verification

### 8.1 Model Export

The selected machine learning pipelines were exported using Joblib
to support deployment without model retraining.

| Artifact | Size |
|---|---:|
| rf_traffic_64.joblib | 7.90 MiB |
| rf_application_64.joblib | 28.31 MiB |
| Original deployment archive | 35.95 MiB |

The extracted model artifacts are included directly in the
repository. The duplicate deployment archive is excluded from
Git version control.

### 8.2 Deployment Metadata

The exported `model_metadata.json` file contains information such as:

- Model names and file locations.
- Required numerical features.
- Feature ordering.
- Classification labels.
- Model integrity checksums.
- Training dependency versions.
- Experimental configuration details.

The `sample_inputs.json` file contains reference network flow
samples and their original model predictions.

### 8.3 Artifact Verification

The deployment artifacts were verified before integration into
the backend.

| Verification | Result |
|---|---|
| Model serialization | Passed |
| Model integrity using SHA-256 | Passed |
| Feature schema verification | Passed |
| Classification label verification | Passed |
| Prediction consistency | Passed |
| Deployment archive integrity | Passed |

SHA-256 verification helps identify accidental model file corruption
or modification when compared against trusted expected metadata.

It does not independently establish the trustworthiness of downloaded
model files. Joblib artifacts should only be deserialized from trusted
sources.

---

## 9. FastAPI Backend Development

### 9.1 Backend Configuration

The REST API backend was implemented in:

[`backend/main.py`](backend/main.py)

The backend performs inference using the previously trained
Random Forest models and does not perform additional model training.

The development environment was configured to use the same Python
version and compatible core dependency versions as the original
Kaggle training environment.

### 9.2 Backend Implementation Workflow

The backend performs the following operations:

1. Locate exported model artifacts and metadata.
2. Calculate SHA-256 checksums.
3. Verify model integrity.
4. Load trained machine learning pipelines using Joblib.
5. Validate the required feature schema and ordering.
6. Verify available classification labels.
7. Register the models in memory at application startup.
8. Receive and validate incoming prediction requests.
9. Convert submitted features into a Pandas DataFrame.
10. Perform inference using the selected model.
11. Calculate class probabilities and predicted labels.
12. Return structured JSON responses.
13. Handle unsupported tasks and invalid requests.

Random Forest inference parallelism was limited to a single worker
to support more predictable resource utilization in lightweight
hosting environments.

### 9.3 REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | General API information |
| GET | `/health` | Backend health and loaded models |
| GET | `/models` | Model configuration and metadata |
| GET | `/docs` | Interactive Swagger API documentation |
| POST | `/predict/traffic` | Network traffic classification |
| POST | `/predict/application` | Network application classification |

### 9.4 Request Validation

Pydantic and model-specific validation are used to reject:

- Missing required feature names.
- Unexpected features.
- Invalid input types.
- Unsupported classification tasks.
- Unexpected request-level fields.
- Non-finite numerical inputs.
- Numerical values exceeding the supported float32 range.

Permitted missing numerical values are handled by the fitted
imputation component of the selected model pipeline.

### 9.5 Example API Response

The following response was obtained from the original traffic
classification reference sample:

```json
{
  "task": "traffic",
  "prediction": "Non-Tor",
  "confidence": 0.9965631554121914,
  "probabilities": {
    "Non-Tor": 0.9965631554121914,
    "NonVPN": 0.0012872375679523927,
    "Tor": 0.001843069910974758,
    "VPN": 0.0003065371088818359
  },
  "features_used": 64
}
```

### 9.6 Backend Prediction Verification

| Classification Task | Reference Prediction | Backend Prediction | Confidence |
|---|---|---|---:|
| Traffic | Non-Tor | Non-Tor | 99.66% |
| Application | Browsing | Browsing | 43.94% |

The backend successfully reproduced the reference predictions
generated by the exported models.

Individual prediction confidence represents the highest estimated
class probability and should not be interpreted as overall model
accuracy or a calibrated guarantee of prediction correctness.

---

## 10. Streamlit Frontend Development

The interactive frontend was implemented in:

[`frontend/app.py`](frontend/app.py)

The application communicates with FastAPI through HTTP requests
and displays the corresponding model predictions.

Machine learning inference remains the responsibility of the backend.

### 10.1 Application Features

- Backend availability monitoring.
- Traffic and application classification selection.
- Selected model information.
- Held-out test performance KPI cards.
- Predefined sample network flow inputs.
- Editable numerical feature values.
- CSV feature input.
- Downloadable example CSV files.
- Input schema validation.
- Individual network flow record selection.
- Predicted classification labels.
- Prediction confidence scores.
- Class probability distribution charts.
- Detailed probability tables.
- Raw API response inspection.
- Model evaluation summary.

### 10.2 Frontend Implementation Workflow

1. Load model metadata and reference sample inputs.
2. Check backend availability using the health endpoint.
3. Allow the user to select a classification task.
4. Display model-specific performance metrics.
5. Load predefined input or CSV-based input.
6. Validate the required numerical features.
7. Convert the input into a JSON-compatible request.
8. Submit the request to the appropriate FastAPI endpoint.
9. Receive the classification response.
10. Display prediction results and class probabilities.

### 10.3 User Interface Configuration

The frontend uses a customized navy-blue and light-grey theme.

Theme settings are stored in:

[`.streamlit/config.toml`](.streamlit/config.toml)

The application currently processes one selected network flow record
per prediction request.

---

## 11. Software Testing and Verification

The project includes manual frontend functionality testing and
automated backend API and model integration testing.

### 11.1 Manual Frontend Testing

| Test ID | Test Scenario | Result |
|---|---|---|
| FT-01 | Traffic classification | Passed |
| FT-02 | Application classification | Passed |
| FT-03 | Manual numerical feature modification | Passed |
| FT-04 | CSV upload and classification | Passed |

Manual testing verified frontend-backend communication and
interactive prediction functionality.

### 11.2 Automated Testing

Automated tests were implemented using Pytest and FastAPI TestClient.

Test implementation:

[`tests/test_api.py`](tests/test_api.py)

The automated test suite verifies both successful prediction
operations and unsuccessful or invalid API requests.

| Testing Category | Passed | Total |
|---|---:|---:|
| Smoke testing | 2 | 2 |
| Model metadata validation | 2 | 2 |
| Model prediction and integration | 2 | 2 |
| Feature ordering consistency | 2 | 2 |
| Missing numerical value handling | 2 | 2 |
| Unsupported classification task | 1 | 1 |
| Missing required feature validation | 2 | 2 |
| Unexpected feature validation | 2 | 2 |
| Numerical overflow validation | 2 | 2 |
| Invalid data type validation | 2 | 2 |
| Invalid request structure | 2 | 2 |
| **Total** | **21** | **21** |

### 11.3 Final Automated Test Results

| Metric | Result |
|---|---:|
| Total automated tests | 21 |
| Passed | 21 |
| Failed | 0 |
| Test pass rate | 100% |
| Final execution time | 2.38 seconds |
| Remaining warnings | 1 |

The final warning relates to a Starlette TestClient dependency
deprecation.

Numerical overflow warnings detected during the initial test
execution were resolved by converting the float32 numerical
boundary into a standard Python float before comparison.

### 11.4 Test Execution Reports

The automated execution evidence is available in:

- [`reports/api_test_results.txt`](reports/api_test_results.txt)
- [`reports/api_test_results.xml`](reports/api_test_results.xml)

The TXT report provides human-readable test evidence, while the
JUnit XML report provides machine-readable execution results.

### 11.5 Overall Testing Summary

| Testing Method | Passed | Total |
|---|---:|---:|
| Manual frontend functionality testing | 4 | 4 |
| Automated backend API and integration testing | 21 | 21 |
| **Total** | **25** | **25** |

All planned test cases passed.

This result does not represent 100% source code coverage or
comprehensive production reliability testing.

---

## 12. Docker Containerization

The backend, frontend, dependency environment and trained models
were packaged into a single Docker container.

This provides a portable application environment that can be
recreated independently of the original GitHub Codespaces
development environment.

### 12.1 Docker Configuration

| File | Responsibility |
|---|---|
| `Dockerfile` | Defines the application image |
| `.dockerignore` | Excludes unnecessary development files |
| `start.sh` | Starts and manages both application services |
| `requirements-lock.txt` | Records exact installed package versions |

### 12.2 Docker Architecture

```mermaid
flowchart TD

    A[Web Browser] --> B[Published Frontend Port]

    subgraph C[Docker Container]

        B --> D[Streamlit - Port 8501]

        D <-->|HTTP and JSON| E[FastAPI - Port 8000]

        E --> F[Random Forest Traffic Model]

        E --> G[Random Forest Application Model]

        H[Container Health Check] --> D

        H --> E

    end
```

The frontend is exposed through the published container port,
while the FastAPI backend communicates internally through the
container loopback interface.

### 12.3 Docker Implementation Workflow

1. Select the Python 3.13.18 slim base image.
2. Configure application environment variables.
3. Install locked Python dependencies.
4. Copy backend and frontend source code.
5. Copy trained model artifacts and metadata.
6. Copy the Streamlit theme configuration.
7. Configure a non-root application user.
8. Configure startup and shutdown process management.
9. Expose the frontend application port.
10. Implement health checks for both services.
11. Build and launch the Docker image.
12. Verify frontend and backend functionality.

### 12.4 Docker Verification

| Verification | Result |
|---|---|
| Docker image build | Passed |
| Image build operations | 16/16 completed |
| Recorded build time | 104.7 seconds |
| Container startup | Passed |
| FastAPI availability | Passed |
| Streamlit availability | Passed |
| Container health status | Healthy |
| Traffic classification | Passed |
| Application classification | Passed |

### 12.5 Observed Container Resource Utilization

| Metric | Recorded Value |
|---|---:|
| CPU utilization | 0.51% |
| Memory usage | 596.2 MiB |
| Available memory limit | 7.756 GiB |
| Memory utilization | 7.51% |
| Network received | 88.8 kB |
| Network transmitted | 4.77 MB |
| Block I/O | 276 MB read / 0 B written |
| Processes and threads | 16 |

These measurements represent a resource utilization snapshot from
the development container, not peak-load or stress-testing results.

---

## 13. Microsoft Azure Deployment

### Deployment Status: Pending

Microsoft Azure Container Apps has been selected as the target
cloud deployment platform.

The Docker application has already been built and verified
locally in GitHub Codespaces.

No live Azure deployment URL is currently available. This section
documents the planned deployment configuration and procedure.

### 13.1 Deployment Architecture

```mermaid
flowchart TD

    A[GitHub Repository] --> B[Docker Image Build]

    B --> C[GitHub Container Registry]

    C --> D[Azure Container Apps]

    subgraph E[Azure Application Environment]

        D --> F[Streamlit Frontend]

        F <-->|Internal HTTP| G[FastAPI Backend]

        G --> H[Traffic Classification Model]

        G --> I[Application Classification Model]

    end

    J[External Web User] <-->|HTTPS| F
```

### 13.2 Proposed Azure Configuration

| Configuration | Planned Setting |
|---|---|
| Cloud Provider | Microsoft Azure |
| Hosting Service | Azure Container Apps |
| Hosting Plan | Consumption |
| Container Registry | GitHub Container Registry |
| Deployment Method | Existing Docker image |
| Container Port | 8501 |
| Internal Backend Port | 8000 |
| External Ingress | Enabled |
| Public Connection | HTTPS |
| Initial CPU Allocation | 1 vCPU |
| Initial Memory Allocation | 2 GiB |
| Minimum Replicas | 0 |
| Initial Maximum Replicas | 1 |

The proposed resource allocation is based on the observed local
container resource usage and is subject to adjustment after
cloud deployment verification.

### 13.3 Azure Account Preparation

Before deploying the application:

1. Verify Azure subscription availability.
2. Check Azure for Students or other credit eligibility.
3. Review the applicable Consumption plan pricing.
4. Configure available billing alerts and cost controls.
5. Select an appropriate Azure region.
6. Create a dedicated resource group.

Azure resources may generate charges depending on resource usage,
logging, storage and subscription configuration.

### 13.4 Publish Docker Image

The existing verified Docker image will be published to GitHub
Container Registry.

Proposed image name:

```text
ghcr.io/iftiahmed01/network-traffic-ml:1.0
```

The image will be reviewed before publication to ensure that no
credentials, private environment files or unnecessary development
artifacts are included.

The planned image publishing workflow is:

1. Authenticate Docker with GitHub Container Registry.
2. Tag the existing Docker image.
3. Push the image to the registry.
4. Configure the image package visibility.
5. Verify that the image is accessible to the deployment platform.

### 13.5 Deploy Azure Container App

The planned Azure deployment procedure is:

1. Open the Azure Portal.
2. Select Azure Container Apps.
3. Create a Container Apps environment.
4. Configure the Consumption hosting plan.
5. Select the published container image.
6. Configure CPU and memory allocation.
7. Enable external ingress.
8. Set the target container port to `8501`.
9. Configure minimum and maximum replica limits.
10. Review the estimated resource configuration and deploy.
11. Verify the generated public HTTPS endpoint.

The FastAPI backend remains internal to the container and is accessed
by the Streamlit frontend through the loopback interface.

### 13.6 Cloud Deployment Verification

Following deployment, the following checks will be performed:

| Verification | Status |
|---|---|
| Container image publication | Pending |
| Azure Container App creation | Pending |
| Cloud application startup | Pending |
| Backend availability | Pending |
| Frontend HTTPS availability | Pending |
| Traffic classification prediction | Pending |
| Application classification prediction | Pending |
| Resource utilization review | Pending |
| Public application URL verification | Pending |

The final application URL and cloud verification results will be
added after successful Azure deployment.

---

## 14. Repository Structure

```text
Network-Traffic-ML-Deployment/
│
├── .streamlit/
│   └── config.toml
│
├── artifacts/
│   ├── models/
│   │   ├── rf_traffic_64.joblib
│   │   └── rf_application_64.joblib
│   │
│   ├── metrics/
│   │   ├── random_forest_model_comparison.csv
│   │   ├── selected_model_test_metrics.csv
│   │   ├── traffic_test_classification_report.csv
│   │   ├── traffic_test_confusion_matrix.csv
│   │   ├── application_test_classification_report.csv
│   │   └── application_test_confusion_matrix.csv
│   │
│   ├── artifact_inventory.csv
│   ├── model_metadata.json
│   └── sample_inputs.json
│
├── backend/
│   ├── __init__.py
│   └── main.py
│
├── frontend/
│   └── app.py
│
├── notebooks/
│   └── darknet-ml-model-optimization.ipynb
│
├── reports/
│   ├── api_test_results.txt
│   └── api_test_results.xml
│
├── tests/
│   └── test_api.py
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── start.sh
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

---

## 15. Installation and Execution

The application can be executed using either a Python virtual
environment or Docker.

Model retraining and GPU resources are not required to run the
exported classification models.

### 15.1 Clone the Repository

```bash
git clone https://github.com/IFTIAHMED01/Network-Traffic-ML-Deployment.git

cd Network-Traffic-ML-Deployment
```

### 15.2 Local Execution

Python 3.13.18 is recommended to match the training and verified
development environment.

Create a virtual environment:

```bash
python3.13 -m venv .venv
```

Activate the environment on Linux or macOS:

```bash
source .venv/bin/activate
```

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the locked project dependencies:

```bash
python -m pip install -r requirements-lock.txt
```

Verify dependency compatibility:

```bash
python -m pip check
```

### 15.3 Start the FastAPI Backend

From the project root, execute:

```bash
python -m uvicorn backend.main:app \
--host 127.0.0.1 \
--port 8000
```

Backend address:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### 15.4 Start the Streamlit Frontend

Open a second terminal, activate the virtual environment and
execute:

```bash
python -m streamlit run frontend/app.py \
--server.address 0.0.0.0 \
--server.port 8501
```

Open the application in a browser:

```text
http://localhost:8501
```

Both the backend and frontend must remain running for local
execution.

### 15.5 Execute Automated Tests

From the project root, run:

```bash
python -m pytest tests/test_api.py -v
```

To regenerate the test execution reports on Linux or macOS:

```bash
mkdir -p reports

set -o pipefail

python -m pytest tests/test_api.py -v \
--junitxml=reports/api_test_results.xml \
2>&1 | tee reports/api_test_results.txt
```

The test suite manages its own FastAPI test client and does not
require a separately running backend server.

### 15.6 Build the Docker Image

Docker must be installed and running.

From the project root, execute:

```bash
docker build -t network-traffic-ml:1.0 .
```

### 15.7 Run the Docker Container

```bash
docker run -d \
--name network-traffic-ml \
-p 127.0.0.1:8501:8501 \
network-traffic-ml:1.0
```

Open the containerized application:

```text
http://localhost:8501
```

If port 8501 is already occupied by the local development
application, use port 8502 instead:

```bash
docker run -d \
--name network-traffic-ml \
-p 127.0.0.1:8502:8501 \
network-traffic-ml:1.0
```

Use only one of the preceding Docker run commands for the same
container name.

In GitHub Codespaces, forward the corresponding application port
through the Ports panel.

### 15.8 Monitor the Docker Container

List running containers:

```bash
docker ps
```

View application startup logs:

```bash
docker logs network-traffic-ml
```

Check container health:

```bash
docker inspect --format='{{.State.Health.Status}}' network-traffic-ml
```

Monitor container resource utilization:

```bash
docker stats --no-stream network-traffic-ml
```

### 15.9 Stop the Docker Container

```bash
docker stop network-traffic-ml
```

Restart the existing container:

```bash
docker start network-traffic-ml
```

Stopping the container does not remove the source code or
trained model artifacts.

---

## 16. Project Limitations

The project is designed as an experimental machine learning
deployment and educational portfolio application.

The following limitations should be considered:

- Model evaluation is based on the CIC-Darknet2020 dataset.
- Generalization to contemporary or previously unseen network
  environments has not been independently established.
- Capture-level independence has not been established.
- Application classification performance varies across classes.
- Class probabilities have not been independently calibrated.
- The frontend processes one network flow record per request.
- The application does not perform live network packet capture.
- Comprehensive concurrency, load and stress testing have not
  been conducted.
- The application has not been validated for production security
  monitoring.
- Cloud deployment performance and resource usage remain to be
  evaluated following Azure deployment.

The project should therefore be interpreted as a functional
machine learning engineering demonstration rather than a
production-ready cybersecurity monitoring system.

---

## 17. Project Status

| Phase | Description | Status |
|---|---|---|
| 1 | Project initialization | Completed |
| 2 | Development environment preparation | Completed |
| 3 | Dataset preparation and partitioning | Completed |
| 4 | Numerical feature preprocessing | Completed |
| 5 | Feature recovery and model comparison | Completed |
| 6 | Model selection and final evaluation | Completed |
| 7 | Model serialization and verification | Completed |
| 8 | FastAPI backend development | Completed |
| 9 | Streamlit frontend development | Completed |
| 10 | Automated testing and verification | Completed |
| 11 | Docker containerization | Completed |
| 12 | Microsoft Azure cloud deployment | Pending |

### Current Implementation Summary

| Achievement | Result |
|---|---|
| Classification tasks | 2 |
| Candidate Random Forest models | 4 |
| Selected deployment models | 2 |
| Traffic classification accuracy | 98.69% |
| Application classification accuracy | 90.40% |
| Manual frontend tests | 4/4 passed |
| Automated API and integration tests | 21/21 passed |
| Docker container verification | Passed |
| Docker health status | Healthy |
| Source code and artifacts | Committed to GitHub |
| Azure cloud deployment | Pending |

---

## 18. References

- [CIC-Darknet2020 Dataset](https://www.unb.ca/cic/datasets/darknet2020.html)
- [ET-BERT Original Repository](https://github.com/linwhitehat/ET-BERT)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Pytest Documentation](https://docs.pytest.org/)
- [Docker Documentation](https://docs.docker.com/)
- [GitHub Container Registry Documentation](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry)
- [Azure Container Apps Documentation](https://learn.microsoft.com/en-us/azure/container-apps/)
- [Azure Container Apps Deployment Guide](https://learn.microsoft.com/en-us/azure/container-apps/get-started-existing-container-image-portal)

### Acknowledgements

This project builds upon previous encrypted network traffic
classification and feature importance experiments involving
ET-BERT and CIC-Darknet2020.

The Random Forest optimization, REST API development, frontend
implementation, software testing and containerization form a
separate machine learning deployment project.

Credit for the original dataset and ET-BERT implementation belongs
to their respective researchers and maintainers.

---

## 19. Author

**Ifti Ahmed**

Project interests:

- Artificial Intelligence and Machine Learning
- Machine Learning Engineering
- Software Development
- Data Analytics
- Software Quality Assurance and Automation
- Cloud Computing

**GitHub:** [IFTIAHMED01](https://github.com/IFTIAHMED01)

**LinkedIn:** [Ifti Ahmed](https://www.linkedin.com/in/ifti-ahmed/)

---

**Project Status:** Locally implemented, documented, tested and
containerized. Microsoft Azure deployment pending.
