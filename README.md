# Network Traffic ML Deployment

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest-228B22)
![Scikit Learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerization-2496ED?logo=docker&logoColor=white)
![Azure](https://img.shields.io/badge/Microsoft%20Azure-Container%20Apps-0078D4)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-CI%2FCD-2088FF?logo=githubactions&logoColor=white)
![Tests](https://img.shields.io/badge/API%20Tests-21%20Passed-brightgreen)
[![CI/CD Pipeline](https://github.com/IFTIAHMED01/Network-Traffic-ML-Deployment/actions/workflows/ci-cd.yml/badge.svg?branch=main)](https://github.com/IFTIAHMED01/Network-Traffic-ML-Deployment/actions/workflows/ci-cd.yml)
![Status](https://img.shields.io/badge/Project%20Status-Completed-brightgreen)

An end-to-end machine learning application for encrypted network traffic
and application classification, featuring optimized Random Forest models,
a FastAPI backend, an interactive Streamlit frontend, automated API testing,
Docker containerization, Microsoft Azure cloud deployment, and an automated
GitHub Actions CI/CD pipeline.

---

## Live Application

**[Launch Network Traffic Intelligence](https://network-traffic-ml.delightfulsky-4846eca9.centralindia.azurecontainerapps.io)**

The application is deployed on Microsoft Azure Container Apps and accessible
through a public HTTPS endpoint.

The application may require additional startup time after periods of
inactivity because Azure Container Apps is configured to scale to zero
to minimize cloud resource consumption.

---

## 1. Project Overview

Encrypted network traffic classification is an important area of network
security, traffic analysis, and network management.

As modern applications increasingly use encrypted communication protocols,
traditional payload inspection becomes less effective for identifying
network traffic and application categories.

This project uses machine learning to classify network traffic through
numerical network-flow characteristics rather than relying on inspection
of decrypted packet payloads.

The project demonstrates a complete machine learning deployment lifecycle,
from data preprocessing and model optimization to cloud-hosted inference
and automated software delivery.

### Project Objectives

- Analyze numerical network-flow characteristics.
- Perform data preprocessing and feature engineering.
- Develop and optimize Random Forest classification models.
- Evaluate traffic-level and application-level classification performance.
- Export trained machine learning models as reusable artifacts.
- Develop a REST API for model inference.
- Build an interactive classification dashboard.
- Validate backend functionality using automated tests.
- Package the application using Docker.
- Publish container images to GitHub Container Registry.
- Deploy the application to Microsoft Azure.
- Implement secure, automated CI/CD using GitHub Actions.

---

## 2. Key Features

### Machine Learning

- Two independently trained Random Forest classification models.
- Traffic-level classification.
- Application-level classification.
- Numerical feature-based inference.
- 64 input features for each deployed model.
- Model performance evaluation.
- Prediction confidence estimation.
- Class probability distributions.
- Reusable serialized model artifacts.

### Backend

- FastAPI REST API.
- Model metadata retrieval.
- Backend health monitoring.
- Input schema validation.
- Feature-order consistency.
- Numerical input validation.
- Missing and unexpected feature handling.
- Invalid request handling.
- Numerical overflow protection.

### Frontend

- Interactive Streamlit dashboard.
- Traffic and application classification selection.
- Sample and manual network-flow input.
- CSV-based input.
- Model performance indicators.
- Predicted class visualization.
- Prediction confidence display.
- Class probability charts and tables.
- Backend connectivity status.
- Raw API response inspection.

### Deployment and DevOps

- Reproducible Docker containerization.
- Versioned container images.
- GitHub Container Registry integration.
- Microsoft Azure Container Apps deployment.
- HTTPS-enabled public application access.
- Automatic container scaling.
- Automated GitHub Actions CI/CD.
- Federated identity authentication using OIDC.
- Automated deployment and health verification.

---

## 3. System Architecture

```mermaid
flowchart TD
    A[Network Traffic Dataset] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Random Forest Training and Optimization]

    D --> E[Traffic Classification Model]
    D --> F[Application Classification Model]

    E --> G[Serialized Model Artifacts]
    F --> G

    G --> H[FastAPI Backend]
    H <--> I[Streamlit Frontend]

    H --> J[Automated API Testing]
    I --> K[Docker Container]
    H --> K

    K --> L[GitHub Container Registry]
    L --> M[Microsoft Azure Container Apps]
    M --> N[Public HTTPS Application]

    O[GitHub Actions CI/CD] --> J
    O --> L
    O --> M
```

---

## 4. Dataset

The project is based on numerical network-flow characteristics associated
with encrypted network traffic and application classification.

The dataset contains statistical characteristics of network communications
that can be used for machine learning-based classification.

### Dataset Characteristics

Network-flow information includes categories such as:

- Flow-related statistics.
- Packet-length characteristics.
- Inter-arrival time statistics.
- Forward and backward traffic characteristics.
- Packet and byte transmission rates.
- Active and idle flow characteristics.
- Transmission-related numerical measurements.

The exact input feature definitions and expected ordering for the deployed
models are maintained in the model metadata artifacts.

### Classification Tasks

The project supports two supervised machine learning tasks:

1. Network Traffic Classification
2. Application Classification

---

## 5. Data Preprocessing

Data preprocessing was performed to prepare numerical network-flow
information for machine learning experiments.

The preprocessing workflow includes:

- Dataset inspection.
- Data-quality verification.
- Numerical feature identification.
- Missing and invalid value handling.
- Classification label preparation.
- Feature consistency verification.
- Preparation of training, validation, and testing datasets.

The preprocessing and model optimization experiments are documented in
the project notebook.

[Model Optimization Notebook](notebooks/darknet-ml-model-optimization.ipynb)

---

## 6. Feature Engineering

Feature engineering was performed to identify suitable numerical
network-flow characteristics for classification.

The objective was to improve predictive performance while maintaining
a practical feature representation for deployment.

The final deployed models use:

| Model | Numerical Features |
|---|---:|
| Traffic Classification | 64 |
| Application Classification | 64 |

The backend maintains consistent feature ordering between model training
and inference.

Feature metadata is stored separately from the trained model files to
support reproducible predictions and input validation.

---

## 7. Machine Learning Models

Random Forest was selected as the final machine learning algorithm for
both classification tasks.

Random Forest is an ensemble learning algorithm that combines multiple
decision trees to generate classification predictions.

### Reasons for Using Random Forest

- Suitable for structured numerical datasets.
- Capable of modeling nonlinear relationships.
- Supports multiclass classification.
- Provides class probability estimates.
- Supports feature importance analysis.
- Does not require a GPU for deployed inference.
- Can be serialized and integrated into a web application.

### Deployed Models

| Classification Task | Model Identifier | Algorithm | Features | Classes |
|---|---|---|---:|---:|
| Traffic Classification | `rf_traffic_64` | Random Forest | 64 | 4 |
| Application Classification | `rf_application_64` | Random Forest | 64 | 8 |

---

## 8. Traffic Classification

The traffic classification model identifies the general category of
network traffic represented by an input network flow.

### Supported Classes

| Class | Description |
|---|---|
| Non-Tor | Traffic belonging to the dataset's Non-Tor category |
| NonVPN | Traffic belonging to the dataset's NonVPN category |
| Tor | Traffic belonging to the dataset's Tor category |
| VPN | Traffic belonging to the dataset's VPN category |

The categories correspond to the labels used during model training.

The model generates:

- Predicted traffic class.
- Estimated prediction confidence.
- Probability distribution across supported classes.
- Number of input features used.

---

## 9. Application Classification

The application classification model predicts the general application
category associated with a network flow.

### Supported Classes

| Class | Description |
|---|---|
| Browsing | Web browsing activity |
| Audio-Streaming | Audio streaming activity |
| Video-Streaming | Video streaming activity |
| Chat | Messaging and chat activity |
| Email | Email communication |
| File-Transfer | File transfer activity |
| P2P | Peer-to-peer traffic |
| VOIP | Voice-over-IP communication |

The application classification model uses 64 numerical features and
predicts one of eight supported application categories.

---

## 10. Model Optimization

Model optimization experiments were performed to select suitable
Random Forest configurations for both classification tasks.

The optimization workflow involved:

1. Preparing numerical network-flow features.
2. Training candidate Random Forest models.
3. Comparing candidate model configurations.
4. Evaluating model performance.
5. Selecting suitable final models.
6. Exporting the selected model artifacts.
7. Preparing classification metadata and sample inputs.
8. Integrating the optimized models into the inference API.

Model comparisons and selected-model evaluation results are available
in the artifacts directory.

[Random Forest Model Comparison](artifacts/metrics/random_forest_model_comparison.csv)

---

## 11. Model Evaluation

The selected models were evaluated using held-out test data.

### Traffic Classification Performance

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 98.69% |
| Macro F1 Score | 97.07% |
| Numerical Input Features | 64 |
| Classification Classes | 4 |

### Application Classification Performance

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 90.40% |
| Numerical Input Features | 64 |
| Classification Classes | 8 |

The complete recorded evaluation metrics are available in the
project's model evaluation artifacts.

### Evaluation Artifacts

- [Selected Model Test Metrics](artifacts/metrics/selected_model_test_metrics.csv)
- [Traffic Classification Report](artifacts/metrics/traffic_test_classification_report.csv)
- [Traffic Confusion Matrix](artifacts/metrics/traffic_test_confusion_matrix.csv)
- [Application Classification Report](artifacts/metrics/application_test_classification_report.csv)
- [Application Confusion Matrix](artifacts/metrics/application_test_confusion_matrix.csv)
- [Random Forest Model Comparison](artifacts/metrics/random_forest_model_comparison.csv)

### Evaluation Considerations

Reported test accuracy and F1 scores represent performance on the
held-out experimental test dataset.

They should not be interpreted as guaranteed performance on every
unseen network environment or network-flow distribution.

---

## 12. Model Serialization and Artifacts

The selected Random Forest models are exported using Joblib.

### Serialized Models

| Artifact | Purpose |
|---|---|
| `rf_traffic_64.joblib` | Traffic classification inference |
| `rf_application_64.joblib` | Application classification inference |

Additional artifacts include:

- Model metadata.
- Sample network-flow inputs.
- Classification reports.
- Confusion matrices.
- Model comparison results.
- Model inventory.

The deployed application loads the existing trained models and does
not require retraining during application startup.

### Artifact Locations

```text
artifacts/
├── artifact_inventory.csv
├── model_metadata.json
├── sample_inputs.json
├── metrics/
└── models/
    ├── rf_traffic_64.joblib
    └── rf_application_64.joblib
```

Only trusted model artifacts should be loaded because serialized
Python objects may execute code during deserialization.

---

## 13. FastAPI Backend

FastAPI provides the inference and application service layer.

The backend is responsible for:

- Loading serialized machine learning models.
- Maintaining model metadata.
- Accepting classification requests.
- Validating numerical input features.
- Maintaining the expected feature order.
- Executing model inference.
- Returning predicted classes.
- Returning prediction confidence.
- Returning class probabilities.
- Handling invalid requests.
- Providing application health information.

### Backend Implementation

[backend/main.py](backend/main.py)

### REST API Capabilities

| Capability | Description |
|---|---|
| Root Endpoint | Provides API service information |
| Health Endpoint | Reports backend health |
| Model Metadata | Provides model and feature information |
| Traffic Prediction | Executes traffic classification |
| Application Prediction | Executes application classification |

The complete API schema and endpoint definitions can be accessed through
FastAPI's interactive OpenAPI documentation when running the backend locally.

```text
http://localhost:8000/docs
```

Alternative API documentation:

```text
http://localhost:8000/redoc
```

The deployed public application exposes the Streamlit interface.
The backend is accessed internally by the frontend within the container.

---

## 14. Input Validation and Error Handling

The backend implements validation mechanisms to improve inference reliability.

Validation includes:

- Required feature verification.
- Unexpected feature rejection.
- Numerical feature type validation.
- Feature-order consistency.
- Missing numerical value handling.
- Numerical overflow protection.
- Unsupported classification task handling.
- Unexpected request field rejection.
- Missing request body handling.

These validation mechanisms are covered by automated API tests.

Input validation reduces failures caused by invalid requests but does
not guarantee that every valid numerical input represents a realistic
network flow.

---

## 15. Streamlit Frontend

The frontend is implemented using Streamlit and provides an interactive
network traffic intelligence dashboard.

### Application Interface

The dashboard provides:

- Backend connectivity status.
- Classification task selection.
- Selected model information.
- Model performance metrics.
- Available classification classes.
- Network-flow input controls.
- Sample and manual input.
- CSV input.
- Classification execution.
- Predicted class.
- Prediction confidence.
- Class probability distribution.
- Raw API response inspection.

### Frontend Implementation

[frontend/app.py](frontend/app.py)

### Classification Workflow

```mermaid
flowchart TD
    A[Open Dashboard] --> B[Select Classification Task]
    B --> C[Choose Input Method]
    C --> D[Provide Network Flow Features]
    D --> E[Run Classification]
    E --> F[FastAPI Model Inference]
    F --> G[Predicted Class]
    F --> H[Prediction Confidence]
    F --> I[Class Probability Distribution]
```

### Prediction Confidence

Prediction confidence represents the highest estimated class probability
returned by the selected Random Forest model.

Confidence should not be interpreted as a guarantee that the prediction
is correct.

---

## 16. Automated Software Testing

Automated API testing was implemented using pytest and FastAPI TestClient.

The test suite validates backend functionality, input validation,
inference behavior, and error handling.

### Test Coverage

| Test Category | Test Cases | Result |
|---|---:|---|
| Root endpoint | 1 | Passed |
| Health endpoint | 1 | Passed |
| Model metadata | 2 | Passed |
| Sample predictions | 2 | Passed |
| Feature-order consistency | 2 | Passed |
| Missing numerical values | 2 | Passed |
| Unknown classification task | 1 | Passed |
| Missing required features | 2 | Passed |
| Unexpected features | 2 | Passed |
| Numerical overflow | 2 | Passed |
| Invalid feature types | 2 | Passed |
| Unexpected request field | 1 | Passed |
| Missing request body | 1 | Passed |
| **Total** | **21** | **21 Passed** |

### Test Results

| Metric | Result |
|---|---:|
| Total Tests | 21 |
| Passed | 21 |
| Failed | 0 |
| Test Pass Rate | 100% |

A dependency-level Starlette deprecation warning was observed during
testing. It did not prevent successful test execution.

### Test Implementation

[tests/test_api.py](tests/test_api.py)

### Test Reports

- [API Test Results](reports/api_test_results.txt)
- [JUnit XML Test Results](reports/api_test_results.xml)

### Execute Tests

```bash
python -m pytest tests/ -v
```

Generate a JUnit XML report:

```bash
python -m pytest tests/ -v \
  --junitxml=reports/api_test_results.xml
```

The automated test suite is also executed as part of the CI/CD pipeline.

---

## 17. Technology Stack

### Programming and Machine Learning

| Technology | Purpose |
|---|---|
| Python | Application development |
| Scikit-learn | Machine learning and model inference |
| Random Forest | Multiclass classification |
| Pandas | Data processing |
| NumPy | Numerical computation |
| Joblib | Model serialization |
| Jupyter Notebook | Model development and experimentation |
| Kaggle | Machine learning experimentation environment |

### Application Development

| Technology | Purpose |
|---|---|
| FastAPI | REST API backend |
| Pydantic | Input validation |
| Uvicorn | ASGI application server |
| Streamlit | Interactive frontend |
| OpenAPI | REST API documentation |
| HTTP/JSON | Application communication |

### Software Quality Assurance

| Technology | Purpose |
|---|---|
| pytest | Automated testing |
| FastAPI TestClient | API testing |
| JUnit XML | Machine-readable test reports |
| GitHub Actions | Automated test execution |

### Cloud and DevOps

| Technology | Purpose |
|---|---|
| Git | Version control |
| GitHub | Source code management |
| GitHub Codespaces | Cloud development environment |
| Docker | Application containerization |
| Docker Buildx | Container image building |
| GitHub Container Registry | Docker image publication |
| Microsoft Azure | Cloud hosting |
| Azure Container Apps | Managed container deployment |
| Azure CLI | Cloud deployment automation |
| Microsoft Entra ID | Identity management |
| OpenID Connect (OIDC) | Federated authentication |
| Azure RBAC | Resource-level authorization |
| GitHub Actions | CI/CD automation |
| HTTPS | Secure public application access |

---

## 18. Repository Structure

```text
Network-Traffic-ML-Deployment/
│
├── .github/
│   └── workflows/
│       └── ci-cd.yml
│
├── .streamlit/
│   └── config.toml
│
├── artifacts/
│   ├── artifact_inventory.csv
│   ├── model_metadata.json
│   ├── sample_inputs.json
│   │
│   ├── metrics/
│   │   ├── application_test_classification_report.csv
│   │   ├── application_test_confusion_matrix.csv
│   │   ├── random_forest_model_comparison.csv
│   │   ├── selected_model_test_metrics.csv
│   │   ├── traffic_test_classification_report.csv
│   │   └── traffic_test_confusion_matrix.csv
│   │
│   └── models/
│       ├── rf_application_64.joblib
│       └── rf_traffic_64.joblib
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
├── requirements.txt
├── requirements-lock.txt
├── start.sh
└── README.md
```

---

## 19. Local Installation

### Prerequisites

- Python 3.13
- Git
- pip

Docker is required for containerized execution.

### Clone the Repository

```bash
git clone \
  https://github.com/IFTIAHMED01/Network-Traffic-ML-Deployment.git

cd Network-Traffic-ML-Deployment
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the virtual environment on Linux or macOS:

```bash
source .venv/bin/activate
```

Activate the virtual environment on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
python -m pip install -r requirements-lock.txt
```

### Verify Dependencies

```bash
python -m pip check
```

### Execute Automated Tests

```bash
python -m pytest tests/ -v
```

---

## 20. Run the Application Locally

### Start the FastAPI Backend

```bash
python -m uvicorn backend.main:app \
  --host 127.0.0.1 \
  --port 8000
```

Backend documentation:

```text
http://localhost:8000/docs
```

### Start the Streamlit Frontend

Open a second terminal, activate the virtual environment, and execute:

```bash
python -m streamlit run frontend/app.py
```

Frontend URL:

```text
http://localhost:8501
```

The dashboard should display:

```text
Backend Online
```

Ensure that the frontend is configured to communicate with the
local backend if using a different port or non-default API configuration.

---

## 21. Docker Containerization

The application is packaged using Docker to provide a consistent and
reproducible execution environment.

The Docker image includes:

- Python runtime.
- Locked application dependencies.
- FastAPI backend.
- Streamlit frontend.
- Trained Random Forest models.
- Model metadata.
- Sample input artifacts.
- Streamlit configuration.
- Application startup script.

### Docker Configuration

| Configuration | Value |
|---|---|
| Base Image | Python 3.13.18 Slim |
| Application Working Directory | `/app` |
| Application User | `appuser` |
| Frontend Port | 8501 |
| Platform | Linux AMD64 |

The application runs as a non-root user inside the container.

### Docker Build

```bash
docker build -t network-traffic-ml:1.0 .
```

### Docker Run

```bash
docker run -d \
  --name network-traffic-ml \
  -p 8501:8501 \
  network-traffic-ml:1.0
```

Open:

```text
http://localhost:8501
```

### Check Container Status

```bash
docker ps
```

### View Container Logs

```bash
docker logs network-traffic-ml
```

### Monitor Container Resources

```bash
docker stats network-traffic-ml
```

### Check Frontend Health

```bash
curl --fail http://localhost:8501/_stcore/health
```

### Stop and Remove Local Container

```bash
docker stop network-traffic-ml
docker rm network-traffic-ml
```

### Containerization Files

- [Dockerfile](Dockerfile)
- [Docker Ignore Configuration](.dockerignore)
- [Startup Script](start.sh)
- [Locked Dependencies](requirements-lock.txt)

---

## 22. GitHub Container Registry

The Docker image is published to GitHub Container Registry (GHCR).

### Container Registry

```text
ghcr.io/iftiahmed01/network-traffic-ml
```

### Initial Release Image

```text
ghcr.io/iftiahmed01/network-traffic-ml:1.0
```

### Pull the Initial Release

```bash
docker pull ghcr.io/iftiahmed01/network-traffic-ml:1.0
```

### Run the Published Release

```bash
docker run --rm \
  -p 8501:8501 \
  ghcr.io/iftiahmed01/network-traffic-ml:1.0
```

### Container Versioning

The initial cloud deployment used the manually published `1.0` image.

The CI/CD pipeline subsequently publishes commit-specific Docker images
using the complete GitHub commit SHA.

```text
ghcr.io/iftiahmed01/network-traffic-ml:<commit-sha>
```

Commit-specific tags improve deployment traceability by associating
application images with their corresponding source code revisions.

### Container Registry Package

[Network Traffic ML Container Package](https://github.com/users/IFTIAHMED01/packages/container/package/network-traffic-ml)

---

## 23. Microsoft Azure Cloud Deployment

The application is deployed using Microsoft Azure Container Apps.

Azure Container Apps provides a managed container hosting environment
that supports application deployment, HTTPS ingress, revision management,
and automatic scaling.

The initial application deployment was completed through the Azure Portal.

Subsequent application deployments are automated through GitHub Actions.

### Azure Deployment Architecture

```mermaid
flowchart TD
    A[GitHub Repository] --> B[Docker Container Image]
    B --> C[GitHub Container Registry]
    C --> D[Azure Container Apps]

    subgraph Azure Container
        E[FastAPI Backend]
        F[Random Forest Model Artifacts]
        G[Streamlit Frontend]

        G <--> E
        E <--> F
    end

    D --> G
    G --> H[Public HTTPS Endpoint]
    H --> I[End User]
```

### Azure Resource Configuration

| Configuration | Value |
|---|---|
| Cloud Provider | Microsoft Azure |
| Hosting Service | Azure Container Apps |
| Subscription Type | Azure for Students |
| Resource Group | `network-traffic-ml-rg` |
| Container App | `network-traffic-ml` |
| Container Apps Environment | `network-traffic-ml-env` |
| Deployment Region | Central India |
| Workload Profile | Consumption |
| Container Registry | GitHub Container Registry |
| Container Platform | Linux AMD64 |
| Public Ingress | Enabled |
| Ingress Type | HTTP |
| Target Port | 8501 |
| Insecure Connections | Not Allowed |
| Minimum Replicas | 0 |
| Maximum Replicas | 1 |
| Deployment Status | Successful |

### Live Application Endpoint

https://network-traffic-ml.delightfulsky-4846eca9.centralindia.azurecontainerapps.io

---

## 24. Cloud Scaling and Resource Management

The Azure Container App uses consumption-based resource allocation.

The application is configured with a minimum replica count of zero and
a maximum replica count of one to limit unnecessary resource consumption
for a portfolio demonstration.

### Scaling Configuration

| Setting | Value |
|---|---:|
| Minimum Replicas | 0 |
| Maximum Replicas | 1 |
| Cooldown Period | 300 seconds |
| Polling Interval | 30 seconds |

Scaling to zero allows the application to reduce compute usage when
there is no active workload.

The first request following a period of inactivity may experience a
cold-start delay while the application container initializes.

Actual cloud resource consumption depends on application traffic,
execution duration, resource allocation, and Azure pricing.

---

## 25. Continuous Integration and Continuous Deployment

The project implements a complete CI/CD workflow using GitHub Actions,
GitHub Container Registry, Microsoft Entra ID, and Azure Container Apps.

The pipeline automatically verifies application changes, publishes a
versioned Docker image, and deploys the updated application to Azure.

### CI/CD Workflow Status

[![CI/CD Pipeline](https://github.com/IFTIAHMED01/Network-Traffic-ML-Deployment/actions/workflows/ci-cd.yml/badge.svg?branch=main)](https://github.com/IFTIAHMED01/Network-Traffic-ML-Deployment/actions/workflows/ci-cd.yml)

### Workflow Configuration

[GitHub Actions CI/CD Workflow](.github/workflows/ci-cd.yml)

### CI/CD Architecture

```mermaid
flowchart TD
    A[Developer Pushes Code to GitHub] --> B[GitHub Actions Trigger]

    B --> C[Configure Python Environment]
    C --> D[Install Locked Dependencies]
    D --> E[Dependency Compatibility Check]
    E --> F[Execute 21 API Tests]

    F --> G{All Tests Passed?}

    G -->|No| H[Pipeline Fails]
    G -->|Yes| I[Build Docker Image]

    I --> J[Tag Image with Git Commit SHA]
    J --> K[Publish Image to GHCR]

    K --> L[Authenticate with Azure Using OIDC]
    L --> M[Update Azure Container App]
    M --> N[Verify Active Revision and Image]
    N --> O[Verify Live Application Health]

    O --> P{Verification Successful?}
    P -->|No| H
    P -->|Yes| Q[Deployment Completed]

    Q --> R[Live Azure Application]
```

---

## 26. CI/CD Pipeline Stages

The workflow consists of three dependent jobs.

### Stage 1 — Automated API Testing

This stage implements continuous integration.

The workflow:

1. Checks out the GitHub repository.
2. Configures the Python environment.
3. Restores the dependency cache when available.
4. Installs locked application dependencies.
5. Verifies dependency compatibility.
6. Executes the automated API test suite.

The Docker build and deployment jobs depend on successful test execution.

### Stage 2 — Docker Build and GHCR Publication

This stage creates the deployable application image.

The workflow:

1. Checks out the repository.
2. Authenticates with GitHub Container Registry.
3. Builds the Docker image using Docker Buildx.
4. Targets the Linux AMD64 platform.
5. Tags the image using the complete Git commit SHA.
6. Publishes the image to GHCR.
7. Removes temporary registry authentication information.

The published image contains the tested application source code,
dependencies, and trained model artifacts.

### Stage 3 — Azure Cloud Deployment

This stage implements continuous deployment.

The workflow:

1. Authenticates with Microsoft Azure using OIDC.
2. Configures the Azure Container Apps CLI extension.
3. Updates the Azure Container App with the published Docker image.
4. Verifies that an active revision uses the expected image.
5. Confirms that the active revision receives 100% of application traffic.
6. Executes an HTTP health check against the live application.
7. Reports successful deployment completion.

### Pipeline Execution Summary

| Job | Purpose | Result |
|---|---|---|
| Automated API Testing | Validate backend functionality | Passed |
| Docker Build and GHCR Publication | Build and publish container image | Passed |
| Azure Cloud Deployment | Deploy and verify application | Passed |

---

## 27. Workflow Triggers

The CI/CD workflow supports three execution methods.

| Trigger | Behavior |
|---|---|
| Push to `main` | Testing, image publication, and deployment |
| Pull request targeting `main` | Automated testing |
| Manual workflow execution | Execute workflow, with deployment restricted to `main` |

Markdown-only documentation changes are excluded from automatic
push and pull-request workflow execution.

This avoids unnecessary application builds and cloud deployments
when only Markdown documentation is modified.

### Manually Execute the Pipeline

1. Open the repository on GitHub.
2. Navigate to the Actions tab.
3. Select Network Traffic ML CI/CD.
4. Click Run workflow.
5. Select the main branch.
6. Execute the workflow.

---

## 28. Secure Azure Authentication

The GitHub Actions pipeline authenticates with Microsoft Azure through
OpenID Connect (OIDC) and Microsoft Entra ID.

OIDC allows GitHub Actions to obtain short-lived Azure access tokens
without requiring a long-lived Azure client secret.

### Authentication Components

| Component | Purpose |
|---|---|
| Microsoft Entra ID | Cloud identity management |
| App Registration | Pipeline application identity |
| Federated Identity Credential | Trust relationship with GitHub Actions |
| OIDC | Short-lived token-based authentication |
| Azure RBAC | Resource-level authorization |
| GitHub Actions Secrets | Store Azure identity configuration values |

### Authentication Flow

```mermaid
flowchart TD
    A[GitHub Actions Workflow] --> B[GitHub OIDC Identity Token]
    B --> C[Microsoft Entra ID]
    C --> D[Validate Federated Identity]
    D --> E[Issue Temporary Azure Access Token]
    E --> F[Azure RBAC Authorization]
    F --> G[Azure Container App Deployment]
```

### Repository Secrets

The following repository secrets are used by the GitHub Actions workflow.

| Secret Name | Purpose |
|---|---|
| `AZURE_CLIENT_ID` | Microsoft Entra application client ID |
| `AZURE_TENANT_ID` | Microsoft Entra directory tenant ID |
| `AZURE_SUBSCRIPTION_ID` | Azure subscription identifier |

The workflow uses the GitHub-provided temporary `GITHUB_TOKEN`
for authenticated GitHub Container Registry publication.

Actual credential values are not included in the source code or
project documentation.

### Security Controls

- Federated OIDC authentication.
- Short-lived Azure access tokens.
- Resource-scoped Azure role-based access control.
- Restricted GitHub Actions permissions.
- Temporary GHCR authentication.
- Non-root Docker container execution.
- HTTPS-enabled application access.
- Automated validation before deployment.

---

## 29. Automated Deployment Verification

The CI/CD workflow performs post-deployment checks to confirm that
Azure is serving the expected application version.

### Revision Verification

The workflow checks:

- Whether an Azure revision is active.
- Whether the revision uses the expected commit-specific Docker image.
- Whether the revision receives 100% of application traffic.

The verification logic checks the actual deployed image rather than
depending on a predetermined Azure revision name.

This supports the application's revision naming behavior and prevents
incorrect verification failures caused by revision-name mismatches.

### Live Application Health Verification

Following revision verification, the workflow executes an HTTP health
check against the Streamlit application.

```text
/_stcore/health
```

The health verification uses retry handling to accommodate temporary
startup delays associated with cloud container initialization.

The workflow reports success only after the deployment verification
and application health check complete successfully.

The Streamlit health check verifies frontend service availability.
Backend inference functionality is validated through the automated
API tests and separate manual end-to-end classification checks.

---

## 30. Deployment Validation Results

The complete cloud deployment and CI/CD workflow were successfully
validated.

### Automated Verification

| Verification | Result |
|---|---|
| Python Dependency Compatibility | Passed |
| Automated API Tests | 21/21 Passed |
| Docker Image Build | Passed |
| GHCR Image Publication | Passed |
| Microsoft Azure Authentication | Passed |
| Azure Container Update | Passed |
| Active Revision Verification | Passed |
| Live Application Health Check | Passed |
| Complete CI/CD Workflow | Passed |

### Manual End-to-End Verification

| Verification | Result |
|---|---|
| Public Azure Website Availability | Passed |
| Streamlit Frontend Loading | Passed |
| FastAPI Backend Connectivity | Passed |
| Traffic Classification | Passed |
| Application Classification | Passed |

The successfully deployed application is accessible through its public
Azure HTTPS endpoint.

---

## 31. Project Development Lifecycle

The project was implemented through an end-to-end development lifecycle
covering machine learning, software engineering, cloud deployment,
and DevOps.

| Phase | Development Component | Status |
|---:|---|---|
| 1 | Project Planning and Repository Setup | Complete |
| 2 | Data Preparation | Complete |
| 3 | Data Preprocessing | Complete |
| 4 | Feature Engineering | Complete |
| 5 | Random Forest Model Development | Complete |
| 6 | Model Optimization and Evaluation | Complete |
| 7 | Model Serialization and Artifact Management | Complete |
| 8 | FastAPI Backend Development | Complete |
| 9 | Streamlit Frontend Development | Complete |
| 10 | Automated API Testing | Complete |
| 11 | Docker Containerization | Complete |
| 12 | Microsoft Azure Cloud Deployment | Complete |
| 13 | Automated CI/CD Implementation | Complete |

These phases summarize the major components of the completed
project development lifecycle.

---

## 32. Reproducibility

The project incorporates several mechanisms to support reproducibility.

- Version-controlled source code.
- Documented model optimization notebook.
- Serialized machine learning models.
- Model metadata and feature definitions.
- Sample classification inputs.
- Recorded model evaluation results.
- Locked Python dependencies.
- Automated software tests.
- Docker containerization.
- Commit-specific container image tags.
- Automated CI/CD deployment.
- Cloud deployment configuration documentation.

The repository allows the application to be executed locally or through
its published Docker container without requiring model retraining.

---

## 33. Project Limitations

The project is designed as a machine learning deployment and portfolio
demonstration rather than a production network monitoring platform.

Current limitations include:

- Classification performance depends on the training dataset.
- Model predictions may be affected by changes in traffic distribution.
- Confidence scores are not guaranteed to represent calibrated
  probabilities.
- The application expects network-flow feature inputs rather than
  performing live packet capture.
- Azure scale-to-zero configuration may introduce cold-start latency.
- The application does not currently implement automated model retraining.
- Production-scale load testing and enterprise monitoring are outside
  the current project scope.

---

## 34. Future Improvements

Potential future enhancements include:

- Live network packet capture and feature extraction.
- Real-time network-flow classification.
- Automated model retraining.
- Model registry integration.
- Experiment tracking using MLflow.
- Model drift and data drift detection.
- Prediction probability calibration.
- Expanded automated frontend testing.
- Performance and load testing.
- Centralized application monitoring.
- Structured production logging.
- Model explainability using SHAP.
- Additional machine learning and deep learning model comparisons.
- Infrastructure as Code using Terraform or Bicep.
- Advanced deployment strategies and automated rollback.
- Enterprise-grade application authentication and rate limiting.

The existing CI/CD pipeline and Azure deployment are already implemented.

---

## 35. Skills Demonstrated

### Machine Learning and Data Science

- Supervised machine learning.
- Multiclass classification.
- Random Forest classification.
- Data preprocessing.
- Feature engineering.
- Model optimization.
- Model evaluation.
- Confusion matrix analysis.
- Classification metrics.
- Model serialization.
- Model inference.

### Software Engineering

- Python application development.
- REST API development.
- FastAPI.
- Streamlit.
- Input validation.
- Backend and frontend integration.
- Error handling.
- Dependency management.
- Technical documentation.

### Software Quality Assurance

- Automated API testing.
- pytest.
- Functional testing.
- Negative testing.
- Input validation testing.
- Regression testing.
- Automated test reporting.

### Cloud Computing and DevOps

- Microsoft Azure.
- Azure Container Apps.
- Microsoft Entra ID.
- OpenID Connect authentication.
- Azure role-based access control.
- Azure CLI.
- Docker.
- Docker Buildx.
- GitHub Container Registry.
- GitHub Actions.
- Continuous Integration.
- Continuous Deployment.
- Container image versioning.
- Cloud application deployment.
- Application health verification.
- Cloud resource management.

---

## 36. Project Status

**Completed — Cloud Deployed with Automated CI/CD**

The project successfully integrates:

- Machine learning model development.
- Random Forest optimization.
- Backend API development.
- Interactive frontend development.
- Automated software testing.
- Docker containerization.
- Container registry publication.
- Microsoft Azure cloud deployment.
- Secure federated cloud authentication.
- Automated continuous integration and continuous deployment.

### Final Results

| Component | Final Result |
|---|---|
| Traffic Classification Accuracy | 98.69% |
| Traffic Classification Macro F1 Score | 97.07% |
| Application Classification Accuracy | 90.40% |
| Deployed Machine Learning Models | 2 |
| Input Features per Model | 64 |
| Automated API Tests | 21/21 Passed |
| Docker Containerization | Successful |
| Azure Cloud Deployment | Successful |
| CI/CD Pipeline | Successful |
| Live Application Verification | Successful |

---

## 37. Author

**Ifti Ahmed**

Portfolio project demonstrating the integration of machine learning,
software engineering, software quality assurance, cloud computing,
and DevOps practices.

- GitHub: [IFTIAHMED01](https://github.com/IFTIAHMED01)
- Project Repository: [Network Traffic ML Deployment](https://github.com/IFTIAHMED01/Network-Traffic-ML-Deployment)
- Live Application: [Network Traffic Intelligence](https://network-traffic-ml.delightfulsky-4846eca9.centralindia.azurecontainerapps.io)

---

## 38. Useful Project Links

| Resource | Link |
|---|---|
| Live Application | [Open Application](https://network-traffic-ml.delightfulsky-4846eca9.centralindia.azurecontainerapps.io) |
| Source Code | [GitHub Repository](https://github.com/IFTIAHMED01/Network-Traffic-ML-Deployment) |
| CI/CD Pipeline | [GitHub Actions](https://github.com/IFTIAHMED01/Network-Traffic-ML-Deployment/actions) |
| Workflow Configuration | [ci-cd.yml](.github/workflows/ci-cd.yml) |
| Container Registry | [GHCR Package](https://github.com/users/IFTIAHMED01/packages/container/package/network-traffic-ml) |
| Model Optimization | [Jupyter Notebook](notebooks/darknet-ml-model-optimization.ipynb) |
| Model Performance | [Evaluation Metrics](artifacts/metrics/) |
| Automated Tests | [Test Suite](tests/test_api.py) |
| Test Reports | [Test Reports](reports/) |

---

## Acknowledgements

This project uses open-source technologies including Python,
Scikit-learn, FastAPI, Streamlit, NumPy, Pandas, Joblib, pytest,
and Docker.

GitHub, GitHub Actions, GitHub Container Registry, and Microsoft Azure
provide the development, automation, container publication, and
cloud deployment infrastructure.

---

**End-to-End Machine Learning | Software Engineering | Software Testing |
Cloud Computing | MLOps | DevOps**
