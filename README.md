# Network Traffic ML Deployment

An end-to-end machine learning application for encrypted network traffic and application classification, developed using Random Forest, FastAPI, Streamlit, Docker, and Microsoft Azure Container Apps.

The project extends previous ET-BERT reproduction and feature engineering experiments by transforming network traffic classification research into a functional, tested, containerized, and cloud-deployed machine learning application.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest-green)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red)
![Testing](https://img.shields.io/badge/API%20Tests-21%20Passed-brightgreen)
![Docker](https://img.shields.io/badge/Container-Docker-blue)
![Azure](https://img.shields.io/badge/Cloud-Microsoft%20Azure-0078D4)
![Deployment](https://img.shields.io/badge/Deployment-Live-brightgreen)

---

## Live Application

**Network Traffic Intelligence**

[Launch Live Application](https://network-traffic-ml.delightfulsky-4846eca9.centralindia.azurecontainerapps.io)

The application is deployed using Microsoft Azure Container Apps and provides an interactive interface for encrypted network traffic and application classification.

The application uses consumption-based hosting with scale-to-zero functionality. The first request following an inactive period may experience a short startup delay.

---

## Table of Contents

- Project Overview
- Project Objectives
- Related Projects
- Technology Stack
- System Architecture
- Dataset
- Data Preprocessing
- Feature Engineering
- Random Forest Model Optimization
- Model Selection
- Final Model Performance
- Model Export and Integrity Verification
- Backend Development
- Frontend Development
- Automated Testing
- Docker Containerization
- GitHub Container Registry
- Microsoft Azure Deployment
- Cloud Deployment Verification
- Resource Management
- Project Structure
- Local Installation
- Docker Execution
- Application Usage
- Limitations
- Key Achievements
- Skills Demonstrated
- Future Improvements
- Author

---

## 1. Project Overview

Encrypted network traffic classification is an important area of cybersecurity, network intelligence, and machine learning.

Traditional payload-based traffic inspection becomes less effective when network communications are encrypted. Flow-level statistical features provide an alternative approach for identifying traffic categories and application types without directly inspecting encrypted payload contents.

This project implements a machine learning classification system using numerical network flow characteristics from the CIC-Darknet2020 dataset.

Two classification tasks are supported:

1. Network traffic classification.
2. Network application classification.

The project covers the complete machine learning development lifecycle, including:

- Data preparation and preprocessing.
- Feature engineering and feature importance analysis.
- Random Forest model training and optimization.
- Model comparison and selection.
- Held-out test evaluation.
- Model serialization and integrity verification.
- REST API development.
- Interactive frontend development.
- Automated API testing.
- Docker containerization.
- Container registry publication.
- Microsoft Azure cloud deployment.

The deployed application demonstrates how machine learning research can be transformed into an accessible software application.

---

## 2. Project Objectives

- Develop machine learning models for encrypted network traffic classification.
- Compare full-feature and reduced-feature Random Forest models.
- Investigate the relationship between classification performance, feature count, training time, inference time, and model size.
- Select suitable models for deployment based on validation performance.
- Export reproducible machine learning artifacts.
- Develop a REST API for model inference.
- Build an interactive frontend for classification and visualization.
- Validate backend functionality through automated testing.
- Package the application into a Docker container.
- Publish the container image to GitHub Container Registry.
- Deploy the application to Microsoft Azure Container Apps.
- Provide a publicly accessible machine learning demonstration.

---

## 3. Related Projects

This project represents the deployment-focused extension of earlier work involving encrypted network traffic classification.

### Research Foundation

Previous work included:

- ET-BERT experiment reproduction.
- Encrypted network traffic classification.
- Network flow feature engineering.
- Mutual Information feature ranking.
- Random Forest feature importance analysis.
- Classification performance evaluation.

ET-BERT is a transformer-based approach to encrypted traffic classification.

The present application deploys independently trained Random Forest classifiers using flow-level numerical features. It does not deploy or modify the original ET-BERT transformer model.

### Power BI Analytics

A separate Power BI project was developed to visualize classification performance and feature engineering results.

Repository:

[Network Traffic Power BI Analytics](https://github.com/IFTIAHMED01/Network-Traffic-Power-BI-Analytics)

The Power BI dashboard and the deployed machine learning application serve complementary purposes.

- Power BI provides analytical reporting and visualization.
- The machine learning application performs interactive model inference.

---

## 4. Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Classification Algorithm | Random Forest |
| Feature Selection | Mutual Information and Random Forest Importance |
| Data Processing | Pandas and NumPy |
| Model Serialization | Joblib |
| Model Development | Kaggle |
| Development Environment | GitHub Codespaces |
| Backend Framework | FastAPI |
| Request Validation | Pydantic |
| API Server | Uvicorn |
| Frontend Framework | Streamlit |
| Automated Testing | Pytest |
| API Testing | FastAPI TestClient |
| Containerization | Docker |
| Container Registry | GitHub Container Registry |
| Cloud Platform | Microsoft Azure |
| Cloud Hosting | Azure Container Apps |
| Version Control | Git and GitHub |

---

## 5. System Architecture

```mermaid
flowchart TD
    A[CIC-Darknet2020 Dataset] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Mutual Information Ranking]
    C --> E[Random Forest Importance]
    D --> F[Feature Selection]
    E --> F
    F --> G[Random Forest Model Training]
    G --> H[Model Comparison]
    H --> I[Optimal Model Selection]
    I --> J[Test Evaluation]
    J --> K[Model Export and Verification]
    K --> L[FastAPI Backend]
    L <--> M[Streamlit Frontend]
    L --> N[Docker Container]
    M --> N
    N --> O[GitHub Container Registry]
    O --> P[Azure Container Apps]
    P --> Q[Public Live Application]
```

### Deployment Architecture

```mermaid
flowchart TD
    A[User Browser] -->|HTTPS| B[Azure Container Apps Ingress]
    B -->|Port 8501| C[Streamlit Frontend]
    C -->|Local REST API - Port 8000| D[FastAPI Backend]
    D --> E[Traffic Classification Model]
    D --> F[Application Classification Model]
    D --> G[Model Metadata and Feature Schema]
    E --> H[Classification Results]
    F --> H
    H --> D
    D --> C
```

The FastAPI backend and Streamlit frontend run inside the same Docker container.

Azure exposes the Streamlit interface through HTTPS, while the backend communicates internally with the frontend.

The FastAPI inference service does not require a separately exposed public port.

---

## 6. Dataset

The machine learning experiments use the CIC-Darknet2020 dataset.

The dataset contains numerical network flow characteristics representing encrypted and non-encrypted communication patterns.

### Dataset Summary

| Metric | Value |
|---|---:|
| Processed Dataset Records | 141,530 |
| Original Numerical Features | 79 |
| Constant Features Removed | 15 |
| Usable Numerical Features | 64 |
| Reduced Feature Set | 10 |
| Classification Tasks | 2 |

### Training, Validation, and Testing Partitions

| Partition | Records |
|---|---:|
| Training | 113,201 |
| Validation | 14,167 |
| Testing | 14,162 |
| Total | 141,530 |

The training dataset was used for model fitting.

The validation dataset was used for model comparison and selection.

The held-out testing dataset was used for final performance evaluation.

### Network Traffic Classification Classes

- Non-Tor
- NonVPN
- Tor
- VPN

### Network Application Classification Classes

- Audio-Streaming
- Browsing
- Chat
- Email
- File-Transfer
- P2P
- VOIP
- Video-Streaming

---

## 7. Data Preprocessing

The preprocessing stage prepares network flow characteristics for model development.

### Preprocessing Workflow

1. Load the network traffic dataset.
2. Identify numerical input features.
3. Prepare traffic and application classification labels.
4. Establish training, validation, and testing partitions.
5. Identify constant numerical features.
6. Remove constant features.
7. Handle missing numerical values.
8. Preserve the feature schema across all partitions.
9. Export preprocessing summaries.

### Constant Feature Removal

A total of 15 constant features were removed from the original numerical feature set.

| Metric | Value |
|---|---:|
| Original Numerical Features | 79 |
| Constant Features Removed | 15 |
| Remaining Features | 64 |
| Feature Reduction | 18.99% |

After preprocessing, no missing numerical values remained in the training, validation, or testing partitions.

Training-derived imputation statistics were used to maintain consistency between model development and inference.

---

## 8. Feature Engineering

Feature engineering was performed to investigate the importance of network flow characteristics.

Two complementary feature ranking approaches were used.

### 8.1 Mutual Information

Mutual Information measures the statistical dependency between an input feature and a classification target.

It helps identify features that provide useful information about the target class.

Mutual Information is a feature selection technique rather than a standalone classification algorithm.

### 8.2 Random Forest Feature Importance

Random Forest feature importance measures the contribution of individual features to model decision-making.

The resulting importance scores provide an alternative method for ranking numerical network flow characteristics.

### 8.3 Combined Feature Ranking

Mutual Information rankings and Random Forest importance rankings were combined through average ranking.

The combined ranking was used to recover the top 10 features for each classification task.

### Traffic Classification: Selected Features

| Rank | Feature |
|---:|---|
| 1 | Packet Length Mean |
| 2 | Average Packet Size |
| 3 | FWD Init Win Bytes |
| 4 | Flow IAT Max |
| 5 | Flow IAT Min |
| 6 | Idle Max |
| 7 | Flow Duration |
| 8 | Flow IAT Mean |
| 9 | Total Length of Fwd Packet |
| 10 | Fwd Packets/s |

### Application Classification: Selected Features

| Rank | Feature |
|---:|---|
| 1 | Dst Port |
| 2 | Idle Max |
| 3 | Src Port |
| 4 | Idle Mean |
| 5 | Flow IAT Max |
| 6 | Idle Min |
| 7 | Flow Duration |
| 8 | Fwd Packets/s |
| 9 | Flow IAT Mean |
| 10 | Fwd IAT Max |

### Feature Reduction

Reducing the original 79 numerical features to 10 features represents an 87.34% reduction.

Reducing the 64 usable numerical features to 10 features represents an 84.38% reduction.

The reduced feature sets were subsequently evaluated against the full usable feature sets.

---

## 9. Random Forest Model Optimization

Random Forest was selected for the deployment experiment because it provides an effective classification approach for structured numerical data and supports CPU-based inference.

Four candidate models were trained.

| Model | Classification Task | Features |
|---|---|---:|
| rf_traffic_64 | Traffic | 64 |
| rf_traffic_10 | Traffic | 10 |
| rf_application_64 | Application | 64 |
| rf_application_10 | Application | 10 |

All candidate models were evaluated using consistent dataset partitions.

### Validation Performance

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| rf_traffic_64 | 98.57% | 96.84% | 98.57% |
| rf_traffic_10 | 97.79% | 95.12% | 97.79% |
| rf_application_64 | 90.36% | 81.20% | 90.59% |
| rf_application_10 | 89.29% | 79.63% | 89.50% |

### Computational Comparison

| Model | Training Time | Median Single Prediction | Model Size |
|---|---:|---:|---:|
| rf_traffic_64 | 14.72 s | 37.00 ms | 7.90 MiB |
| rf_traffic_10 | 9.38 s | 37.66 ms | 10.41 MiB |
| rf_application_64 | 18.22 s | 27.49 ms | 28.31 MiB |
| rf_application_10 | 11.57 s | 36.81 ms | 30.84 MiB |

The reduced-feature models required less training time.

However, reducing the number of input features did not necessarily reduce the serialized model size or improve single-prediction latency.

This demonstrates the importance of evaluating multiple deployment-related metrics rather than using feature count alone as an optimization criterion.

---

## 10. Optimal Model Selection

The full-feature models were selected for deployment based on their superior validation performance.

### Traffic Classification

Selected Model:

```text
rf_traffic_64
```

Validation Macro F1 improvement over the reduced-feature model:

```text
1.72 percentage points
```

### Application Classification

Selected Model:

```text
rf_application_64
```

Validation Macro F1 improvement over the reduced-feature model:

```text
1.57 percentage points
```

Both selected models use the 64 usable numerical network flow features.

The final deployment decision balances classification performance, model size, computational requirements, and inference suitability.

---

## 11. Final Model Performance

The selected models were evaluated using the held-out testing dataset.

| Metric | Traffic Classification | Application Classification |
|---|---:|---:|
| Selected Model | rf_traffic_64 | rf_application_64 |
| Input Features | 64 | 64 |
| Output Classes | 4 | 8 |
| Test Samples | 14,162 | 14,162 |
| Test Accuracy | 98.69% | 90.40% |
| Macro F1 Score | 97.07% | 81.49% |
| Weighted F1 Score | 98.69% | 90.63% |
| Balanced Accuracy | 96.62% | 83.24% |

The results demonstrate strong traffic classification performance and comparatively greater difficulty in distinguishing between application categories.

Macro F1 and balanced accuracy provide additional insights into performance across classes with different levels of representation.

Confusion matrices and detailed classification reports are included in the deployment artifacts.

---

## 12. Model Export and Integrity Verification

The selected Random Forest models were serialized using Joblib.

### Exported Models

```text
rf_traffic_64.joblib
rf_application_64.joblib
```

### Deployment Artifacts

The exported deployment bundle contains:

- Trained Random Forest models.
- Model metadata.
- Feature schemas.
- Class mappings.
- Sample prediction inputs.
- Model comparison metrics.
- Final test metrics.
- Classification reports.
- Confusion matrices.
- Artifact inventory.

### Verification Procedures

The exported artifacts were validated through:

- SHA-256 checksum verification.
- Model serialization verification.
- Feature schema verification.
- Class mapping verification.
- Prediction consistency verification.
- Deployment archive integrity verification.

| Verification | Result |
|---|---|
| Traffic Model Integrity | Passed |
| Application Model Integrity | Passed |
| Feature Schema Validation | Passed |
| Class Mapping Validation | Passed |
| Prediction Consistency | Passed |
| Archive Integrity | Passed |

The deployment bundle was exported from Kaggle and transferred to GitHub Codespaces for application development.

---

## 13. Backend Development

The backend was developed using FastAPI.

It provides a REST API that connects the trained machine learning models to external applications.

### Backend Responsibilities

1. Locate deployment artifacts.
2. Load model metadata.
3. Verify SHA-256 checksums.
4. Deserialize trained models.
5. Validate feature schemas.
6. Validate class mappings.
7. Receive prediction requests.
8. Validate numerical input values.
9. Preserve the original feature ordering.
10. Perform Random Forest inference.
11. Calculate prediction confidence and class probabilities.
12. Return structured JSON responses.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | API information |
| GET | /health | Backend and model health |
| GET | /models | Model metadata |
| POST | /predict/traffic | Traffic classification |
| POST | /predict/application | Application classification |

### API Documentation

FastAPI provides automatically generated interactive documentation.

When running the backend locally:

```text
http://localhost:8000/docs
```

### Request Validation

The backend validates:

- Classification task names.
- Required input features.
- Unexpected features.
- Numerical data types.
- Missing numerical values.
- Unsupported numerical ranges.
- Unexpected request fields.
- Request body structure.

Invalid requests return appropriate HTTP error responses.

The backend performs inference only. Model training and optimization are conducted separately in the model development notebook.

---

## 14. Frontend Development

The interactive frontend was developed using Streamlit.

The application is titled:

**Network Traffic Intelligence**

### Frontend Features

- Backend health monitoring.
- Traffic classification.
- Application classification.
- Model performance metrics.
- Available class information.
- Sample input loading.
- Manual numerical feature modification.
- CSV input support.
- Classification predictions.
- Prediction confidence.
- Class probability visualization.
- Structured result tables.
- Raw API response inspection.

### Classification Workflow

```mermaid
flowchart TD
    A[Select Classification Task] --> B[Choose Input Method]
    B --> C[Sample or Manual Input]
    B --> D[CSV Input]
    C --> E[Run Classification]
    D --> E
    E --> F[FastAPI Request]
    F --> G[Random Forest Prediction]
    G --> H[Predicted Class]
    G --> I[Prediction Confidence]
    G --> J[Class Probabilities]
```

### Frontend Configuration

The application uses a customized Streamlit theme defined in:

```text
.streamlit/config.toml
```

The frontend communicates with the backend through the internal REST API.

---

## 15. Automated Testing

Automated backend testing was implemented using Pytest and FastAPI TestClient.

The test suite validates application functionality, model consistency, request handling, and error responses.

### Test Coverage

| Test Category | Test Cases | Result |
|---|---:|---|
| API Information and Health | 2 | Passed |
| Model Metadata | 2 | Passed |
| Sample Predictions | 2 | Passed |
| Feature Order Consistency | 2 | Passed |
| Missing Numerical Values | 2 | Passed |
| Unknown Classification Task | 1 | Passed |
| Missing Required Features | 2 | Passed |
| Unexpected Features | 2 | Passed |
| Numerical Overflow | 2 | Passed |
| Invalid Feature Types | 2 | Passed |
| Unexpected Request Field | 1 | Passed |
| Missing Request Body | 1 | Passed |
| Total | 21 | Passed |

### Final Test Results

```text
21 passed
0 failed
```

The final recorded test execution completed in approximately 2.38 seconds.

A dependency deprecation warning remained but did not affect test execution.

### Test Execution

```bash
python -m pytest tests/ -v
```

### Test Reports

The generated test reports are available in:

```text
reports/api_test_results.txt
reports/api_test_results.xml
```

Manual frontend verification was also performed to validate classification functionality and backend communication.

---

## 16. Docker Containerization

Docker was used to package the backend, frontend, trained models, dependencies, and application configuration into a portable container image.

### Containerized Components

- Python runtime.
- FastAPI backend.
- Uvicorn API server.
- Streamlit frontend.
- Random Forest models.
- Model metadata and metrics.
- Application configuration.
- Locked Python dependencies.
- Startup script.

### Docker Configuration

The Dockerfile uses a lightweight Python 3.13.18 base image.

The application runs under a non-root container user.

A startup script initializes both application services.

```text
start.sh
```

### Build the Docker Image

```bash
docker build -t network-traffic-ml:1.0 .
```

### Run the Docker Container

```bash
docker run -d \
  --name network-traffic-ml \
  -p 8501:8501 \
  network-traffic-ml:1.0
```

### Open the Application

```text
http://localhost:8501
```

### Verify Container Status

```bash
docker ps
```

### Inspect Container Logs

```bash
docker logs network-traffic-ml
```

### Monitor Resource Usage

```bash
docker stats network-traffic-ml
```

### Stop the Container

```bash
docker stop network-traffic-ml
```

### Recorded Docker Resource Usage

| Metric | Observed Value |
|---|---:|
| CPU Usage | 0.51% |
| Memory Usage | 596.2 MiB |
| Local Image Disk Usage | 1.27 GB |

These resource measurements were taken during local container testing in GitHub Codespaces.

Actual resource consumption varies according to workload and hosting infrastructure.

### Container Verification

- Docker image build: Passed.
- Container health verification: Passed.
- Backend initialization: Passed.
- Traffic classification: Passed.
- Application classification: Passed.

---

## 17. GitHub Container Registry Publication

The Docker image was published to GitHub Container Registry (GHCR).

GHCR provides a centralized registry from which the cloud hosting platform can retrieve the application's container image.

### Published Container Image

```text
ghcr.io/iftiahmed01/network-traffic-ml:1.0
```

### Image Architecture

```text
linux/amd64
```

### Container Package

[GitHub Container Packages](https://github.com/IFTIAHMED01?tab=packages)

### Publication Workflow

1. Verify the Docker image.
2. Confirm Linux AMD64 compatibility.
3. Generate a temporary GitHub personal access token.
4. Authenticate Docker with GHCR.
5. Assign the registry-compatible image tag.
6. Publish the Docker image.
7. Configure package visibility.
8. Verify anonymous registry access.
9. Remove temporary authentication credentials.
10. Revoke the temporary access token.

### Verify Image Architecture

```bash
docker image inspect network-traffic-ml:1.0 \
  --format='{{.Os}}/{{.Architecture}}'
```

### Tag the Image

```bash
docker tag network-traffic-ml:1.0 \
  ghcr.io/iftiahmed01/network-traffic-ml:1.0
```

### Authenticate with GHCR

A temporary GitHub classic personal access token with package publishing permissions was used.

```bash
read -rsp "Enter GitHub access token: " GHCR_TOKEN
echo

echo "$GHCR_TOKEN" | docker login ghcr.io \
  -u IFTIAHMED01 --password-stdin

unset GHCR_TOKEN
```

No access tokens are stored in the repository.

### Publish the Image

```bash
docker push --platform linux/amd64 \
  ghcr.io/iftiahmed01/network-traffic-ml:1.0
```

### Registry Troubleshooting

The initial Docker push successfully uploaded the image layers but encountered a registry denial during the final publishing operation.

The original Docker build included an OCI image index and build attestations.

Publishing the specific Linux AMD64 platform manifest resolved the issue.

This approach published the application image without including the additional image index and build attestations.

### Published Image Digest

```text
sha256:f2aa2a5be5c0b8565f82491267637f52c28165dc9c34606395f3a28f57f4ca84
```

### Anonymous Access Verification

The container package was configured for public access.

```bash
docker logout ghcr.io

docker manifest inspect \
  ghcr.io/iftiahmed01/network-traffic-ml:1.0
```

The image manifest was successfully retrieved without Docker authentication.

The temporary GitHub access token was subsequently revoked.

---

## 18. Microsoft Azure Cloud Deployment

The containerized application was successfully deployed using Microsoft Azure Container Apps on January 1, 2027.

Azure Container Apps provides a managed hosting environment for containerized applications without requiring direct management of virtual machines or Kubernetes infrastructure.

### Azure Services and Resources

| Service | Purpose |
|---|---|
| Azure for Students | Cloud subscription |
| Azure Resource Group | Resource organization |
| Azure Container Apps Environment | Container hosting environment |
| Azure Container App | Application execution |
| Azure Container Apps Ingress | Public HTTPS access |
| Azure Scaling Configuration | Resource allocation management |

### Deployment Configuration

| Setting | Value |
|---|---|
| Subscription | Azure for Students |
| Resource Group | network-traffic-ml-rg |
| Container App | network-traffic-ml |
| Container Apps Environment | network-traffic-ml-env |
| Azure Region | Central India |
| Deployment Source | Existing Container Image |
| Container Registry | GitHub Container Registry |
| Registry Visibility | Public |
| Container Image Version | 1.0 |
| Workload Profile | Consumption |
| Recommended CPU Allocation | 1 vCPU |
| Recommended Memory Allocation | 2 GiB |
| GPU | Not Required |
| Ingress | External |
| Ingress Type | HTTP |
| Transport | Auto |
| Public Endpoint | HTTPS |
| Target Port | 8501 |
| Additional TCP Ports | None |
| Minimum Replicas | 0 |
| Maximum Replicas | 1 |
| Cooldown Period | 300 seconds |
| Polling Interval | 30 seconds |
| Zone Redundancy | Disabled |

### Deployment Procedure

#### Step 1: Azure Account Preparation

An Azure for Students subscription was activated to provide educational cloud credits for application deployment and experimentation.

#### Step 2: Prepare the Container Image

The existing Docker image was verified for compatibility with Azure Container Apps.

The image was published to GitHub Container Registry under version 1.0.

#### Step 3: Create the Resource Group

A dedicated resource group was configured:

```text
network-traffic-ml-rg
```

The resource group provides centralized organization and management of application resources.

#### Step 4: Configure the Container Apps Environment

A dedicated Container Apps environment was configured:

```text
network-traffic-ml-env
```

The Central India region was selected for hosting.

The Consumption workload profile was used to support on-demand resource allocation.

The monitoring configuration was set to avoid persistent log storage where possible.

#### Step 5: Configure the Container App

A container app named:

```text
network-traffic-ml
```

was configured using the published GHCR image.

The existing Docker startup configuration was preserved without introducing additional command overrides or unnecessary environment variables.

#### Step 6: Configure Application Ingress

External HTTP ingress was enabled.

The target container port was configured as:

```text
8501
```

This exposes the Streamlit application through Azure's public HTTPS endpoint.

The FastAPI backend continues to communicate internally through port 8000.

Additional TCP ports were not exposed.

#### Step 7: Apply Resource Tags

The following tags were configured to support resource organization and ownership.

| Tag | Value |
|---|---|
| Project | Network-Traffic-ML-Deployment |
| Environment | Demo |
| Owner | Ifti-Ahmed |
| Purpose | Portfolio |
| Technology | Machine-Learning |

#### Step 8: Validate and Deploy

Azure validated the application configuration.

The deployment was submitted through the Azure Portal.

Azure retrieved the published container image from GHCR and initialized the application within the managed Container Apps environment.

The deployment completed successfully.

#### Step 9: Access the Public Application

Azure generated a public HTTPS application endpoint.

[Open Network Traffic Intelligence](https://network-traffic-ml.delightfulsky-4846eca9.centralindia.azurecontainerapps.io)

#### Step 10: Verify Classification Functionality

Both classification tasks were tested through the deployed Streamlit interface.

The frontend successfully communicated with the backend, and the trained Random Forest models performed inference within the Azure-hosted container.

#### Step 11: Configure Scaling

The application was configured with a minimum replica count of zero and a maximum replica count of one.

This configuration supports resource conservation when the application is inactive.

---

## 19. Cloud Deployment Verification

The deployed application was tested through its public Azure URL.

### Verification Results

| Verification | Result |
|---|---|
| Azure Resource Deployment | Passed |
| GHCR Image Retrieval | Passed |
| Container Initialization | Passed |
| Public Application Access | Passed |
| HTTPS Access | Passed |
| Streamlit Frontend Startup | Passed |
| FastAPI Backend Availability | Passed |
| Traffic Classification | Passed |
| Application Classification | Passed |

### Expected Default Sample Results

The following reference predictions were obtained during application verification.

| Classification Task | Predicted Class | Confidence |
|---|---|---:|
| Traffic Classification | Non-Tor | 99.66% |
| Application Classification | Browsing | 43.94% |

Prediction confidence represents the highest estimated class probability returned by the model.

It should not be interpreted as a guarantee of prediction correctness.

### Deployment Status

```text
Azure Deployment: SUCCESSFUL
Frontend Availability: VERIFIED
Backend Communication: VERIFIED
Traffic Classification: PASSED
Application Classification: PASSED
```

The Azure deployment operates independently of GitHub Codespaces.

Stopping the development environment does not stop the deployed cloud application.

---

## 20. Resource Management and Cost Optimization

The deployment was designed as a lightweight portfolio demonstration.

### Resource Management Strategies

- Consumption-based hosting.
- CPU-based machine learning inference.
- No GPU requirement.
- Scale-to-zero configuration.
- Maximum replica count limited to one.
- Public container registry access.
- No dedicated Azure Container Registry requirement.
- No separately exposed backend port.
- Avoid unnecessary persistent log storage.
- Resource tagging.
- Temporary registry credentials revoked after publication.

### Scaling Configuration

| Setting | Value |
|---|---:|
| Minimum Replicas | 0 |
| Maximum Replicas | 1 |
| Cooldown Period | 300 seconds |
| Polling Interval | 30 seconds |

Scale-to-zero allows the application to release its running compute resources during inactivity.

The application may experience a cold-start delay following an inactive period.

### Cost Considerations

The deployment uses an Azure for Students subscription and available Azure consumption allowances.

Cloud resource usage remains subject to Azure pricing, subscription limits, available credits, and application traffic.

The deployment is not guaranteed to remain permanently free.

The replica limit reduces unnecessary scaling but does not constitute a spending cap.

---

## 21. Project Structure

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
│   │   ├── application_test_classification_report.csv
│   │   ├── application_test_confusion_matrix.csv
│   │   ├── random_forest_model_comparison.csv
│   │   ├── selected_model_test_metrics.csv
│   │   ├── traffic_test_classification_report.csv
│   │   └── traffic_test_confusion_matrix.csv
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
├── requirements.txt
├── requirements-lock.txt
├── start.sh
└── README.md
```

---

## 22. Local Installation

### Prerequisites

- Git.
- Python 3.13.
- Python package manager.
- Docker (optional for container execution).

### Clone the Repository

```bash
git clone https://github.com/IFTIAHMED01/Network-Traffic-ML-Deployment.git

cd Network-Traffic-ML-Deployment
```

### Create a Virtual Environment

```bash
python3.13 -m venv .venv
```

### Activate the Environment

Linux or macOS:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
python -m pip install -r requirements-lock.txt
```

### Verify Dependencies

```bash
python -m pip check
```

### Model Development Environment

| Dependency | Version |
|---|---|
| Python | 3.13.18 |
| NumPy | 2.1.3 |
| Pandas | 2.3.3 |
| Scikit-learn | 1.6.1 |
| Joblib | 1.6.0 |

The locked dependency file supports consistent execution of the application and serialized models.

### Start the Backend

```bash
python -m uvicorn backend.main:app \
  --host 127.0.0.1 \
  --port 8000
```

### Start the Frontend

Open a second terminal, activate the virtual environment, and execute:

```bash
python -m streamlit run frontend/app.py
```

### Application URLs

Frontend:

```text
http://localhost:8501
```

Backend:

```text
http://localhost:8000
```

API Documentation:

```text
http://localhost:8000/docs
```

---

## 23. Docker Execution Without Local Python Installation

Alternatively, the application can be executed directly using the published Docker image.

### Pull the Image

```bash
docker pull ghcr.io/iftiahmed01/network-traffic-ml:1.0
```

### Run the Application

```bash
docker run -d \
  --name network-traffic-ml \
  -p 8501:8501 \
  ghcr.io/iftiahmed01/network-traffic-ml:1.0
```

### Access the Application

```text
http://localhost:8501
```

This approach does not require retraining the machine learning models or manually installing Python dependencies.

### Stop and Remove the Local Container

```bash
docker stop network-traffic-ml

docker rm network-traffic-ml
```

---

## 24. Application Usage

### Traffic Classification

1. Open the application.
2. Select Traffic Classification.
3. Choose an available input method.
4. Load the sample input or provide numerical network flow features.
5. Click Run Classification.
6. Review the predicted traffic category.
7. Inspect prediction confidence and class probabilities.

### Application Classification

1. Select Application Classification.
2. Load or modify the network flow features.
3. Click Run Classification.
4. Review the predicted application category.
5. Inspect the probability distribution.

### CSV Input

The CSV input should follow the required numerical feature schema.

The application expects the features associated with the selected classification model.

Feature names and numerical values must comply with the model input requirements.

### Result Interpretation

The application provides:

- Predicted class.
- Estimated prediction confidence.
- Individual class probabilities.
- Number of input features.
- Historical held-out test performance metrics.

The displayed model performance metrics represent the original testing experiment rather than the accuracy of an individual prediction.

---

## 25. Limitations

- The application uses pretrained Random Forest classifiers rather than the original ET-BERT transformer model.
- The application requires structured network flow features and does not directly classify raw packet capture files.
- Model performance depends on the characteristics and quality of the training dataset.
- Dataset-specific patterns may not generalize to all real-world network environments.
- Predicted probabilities are estimates and are not guaranteed to be calibrated.
- Application classification remains more challenging than traffic classification.
- The public deployment is intended as a demonstration rather than a production cybersecurity monitoring system.
- The application may experience cold-start delays because of scale-to-zero hosting.
- Cloud availability depends on the Azure subscription and available resources.
- Additional production-oriented security, monitoring, and load testing would be required for enterprise use.
- Serialized Joblib artifacts should only be loaded from trusted sources.

---

## 26. Key Achievements

- Processed 141,530 network traffic records.
- Evaluated 79 original numerical features.
- Removed 15 constant numerical features.
- Evaluated full and reduced feature sets.
- Recovered 10 selected features for each classification task.
- Trained and compared four Random Forest models.
- Selected two optimized models for deployment.
- Achieved 98.69% traffic classification test accuracy.
- Achieved 90.40% application classification test accuracy.
- Exported and verified machine learning deployment artifacts.
- Developed a FastAPI inference backend.
- Developed an interactive Streamlit frontend.
- Successfully passed 21 automated API tests.
- Containerized the complete application using Docker.
- Published the Docker image to GitHub Container Registry.
- Successfully deployed the application to Microsoft Azure Container Apps.
- Verified both classification tasks through the live cloud application.
- Implemented consumption-based resource management and scale-to-zero configuration.

---

## 27. Skills Demonstrated

### Machine Learning and Data Science

- Supervised Machine Learning.
- Random Forest Classification.
- Feature Engineering.
- Mutual Information.
- Feature Importance Analysis.
- Model Evaluation.
- Model Selection.
- Data Preprocessing.
- Statistical Analysis.
- Model Serialization.

### Software Development

- Python Programming.
- Backend Development.
- REST API Development.
- FastAPI.
- Streamlit.
- Request Validation.
- Error Handling.
- Software Documentation.

### Software Quality Assurance

- Automated Testing.
- API Testing.
- Pytest.
- Functional Testing.
- Input Validation Testing.
- Negative Testing.
- Regression Verification.
- Test Report Generation.

### Cloud Computing and Deployment

- Docker.
- Containerization.
- GitHub Container Registry.
- Microsoft Azure.
- Azure Container Apps.
- Cloud Deployment.
- Cloud Resource Management.
- Application Ingress.
- Container Scaling.
- Cost Optimization.
- Machine Learning Model Deployment.

### Development Tools

- Git.
- GitHub.
- GitHub Codespaces.
- Kaggle.
- Python Virtual Environments.
- Dependency Management.

---

## 28. Future Improvements

Potential future enhancements include:

- Automated build, testing, and deployment workflows.
- Continuous Integration and Continuous Deployment.
- Model versioning and systematic experiment tracking.
- Production-oriented monitoring and alerting.
- API authentication and rate limiting.
- Load testing and performance benchmarking.
- Model drift monitoring.
- Batch prediction support.
- Improved application classification performance.
- Probability calibration.
- Additional classification algorithms.
- Expanded real-world dataset evaluation.

These enhancements are outside the scope of the current completed deployment.

---

## 29. References

### Dataset

Canadian Institute for Cybersecurity, University of New Brunswick.

[CIC-Darknet2020 Dataset](https://www.unb.ca/cic/datasets/darknet2020.html)

### ET-BERT

[Original ET-BERT Repository](https://github.com/linwhitehat/ET-BERT)

### Technical Documentation

- [Scikit-learn](https://scikit-learn.org/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Streamlit](https://docs.streamlit.io/)
- [Pytest](https://docs.pytest.org/)
- [Docker](https://docs.docker.com/)
- [GitHub Container Registry](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry)
- [Microsoft Azure Container Apps](https://learn.microsoft.com/en-us/azure/container-apps/)

---

## 30. Author

**Ifti Ahmed**

Interests:

- Software Engineering
- Machine Learning
- Data Analytics
- Software Quality Assurance
- Cloud Computing
- Cybersecurity

[GitHub](https://github.com/IFTIAHMED01) |
[LinkedIn](https://www.linkedin.com/in/ifti-ahmed/) |
[Live Application](https://network-traffic-ml.delightfulsky-4846eca9.centralindia.azurecontainerapps.io)

---

## Project Status

| Development Phase | Status |
|---|---|
| Research and Dataset Preparation | Completed |
| Data Preprocessing | Completed |
| Feature Engineering | Completed |
| Random Forest Model Optimization | Completed |
| Model Selection and Evaluation | Completed |
| Model Export and Verification | Completed |
| Backend Development | Completed |
| Frontend Development | Completed |
| Automated Testing | Completed |
| Docker Containerization | Completed |
| GitHub Container Registry Publication | Completed |
| Microsoft Azure Cloud Deployment | Completed |
| Live Application Verification | Completed |
| Cloud Scaling Configuration | Completed |

**Current Status: Successfully deployed and operational on Microsoft Azure Container Apps.**
