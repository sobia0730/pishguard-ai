# PhishGuard AI - Technical Report & Architecture Overview

## 1. Architecture Diagram

```mermaid
flowchart LR
    subgraph Data["Data & Feature Layer"]
        RAW["LegitPhish Dataset (DVC + DagsHub)"] --> VAL["Validation & Preprocessing (src/data, src/features)"]
        VAL --> FEAST["Feast Feature Store (Offline + SQLite Online)"]
    end

    subgraph Train["Training & Orchestration"]
        FEAST --> MLFLOW["MLflow Tracking & Registry (PhishGuardURLClassifier)"]
        AIRFLOW["Apache Airflow DAG"] --> MLFLOW
        KFP["Kubeflow Pipeline (pipelines/kubeflow)"] --> MLFLOW
    end

    subgraph CICD["CI / CD"]
        GHA["GitHub Actions (ruff, bandit, pip-audit, dvc, pytest, docker)"]
    end

    subgraph Serve["Serving, K8s & AWS"]
        MLFLOW --> API["Flask / Gunicorn / BentoML API (:5000)"]
        API --> K8S["Kubernetes (Deployment, Service, HPA)"]
        API --> AWS["AWS Cloud (ECR, S3, EC2/ECS, CloudWatch)"]
    end

    subgraph Obs["Monitoring & Feedback"]
        API --> PROM["Prometheus (:9090)"]
        PROM --> GRAF["Grafana (:3000)"]
        API --> DRIFT["Drift & Feedback Loop (reports/monitoring_drift_check.json)"]
    end
```

## 2. Workflow Diagram

```mermaid
sequenceDiagram
    autonumber
    participant Src as URL Input / Dataset
    participant Pipe as DVC / Airflow / KFP
    participant FS as Feast & MLflow
    participant API as Serving API (:5000)
    participant Mon as Prometheus & Grafana

    Src->>Pipe: Raw URLs / Batch Data
    Pipe->>FS: Validate, Extract Features, Materialize
    Pipe->>FS: Train & Register Candidate Model
    FS-->>API: Load Candidate Model + Features
    Src->>API: POST /predict (URL)
    API-->>Src: Phishing Score & Prediction
    API->>Mon: Expose Metrics, Drift & Feedback Logs
    Mon-->>Pipe: Trigger Retraining When Threshold Exceeded
```

## 3. System Components & Operational Summary
- Data & Reproducibility: DVC + DagsHub tracks data/raw/url_features_extracted1.csv.dvc, dvc.yaml, and dvc.lock with schema/quality checks in reports/data_quality.json.
- Feature Store & Registry: Feast manages offline/online features (SHA-256 hashed URL IDs) and MLflow tracks experiments and registers PhishGuardURLClassifier (candidate / retraining-candidate).
- Orchestration & CI/CD: Apache Airflow DAG and Kubeflow pipeline (pipelines/kubeflow/) handle automated steps; GitHub Actions (ci.yml, deploy.yml) runs linting, bandit/pip-audit security checks, DVC contract checks, pytest, and container builds.
- Serving, Kubernetes & AWS: Containerized API runs on port 5000 alongside Prometheus (9090) and Grafana (3000), with Kubernetes manifests in k8s/ (probes + HPA) and AWS deployment/IAM specs in aws/README_AWS.md and k8s/aws-iam-role-policy.yaml.
- Cost Control & Shutdown: Stop non-essential containers (docker compose stop), shut down WSL when idle (wsl --shutdown), and stop/terminate AWS compute or clean up unused resources after demos.

## 4. Individual Contribution Statement
- Member 1: Data pipeline, validation, DVC/DagsHub setup, and baseline modeling/evaluation.
- Member 2: Feature engineering, Feast store, MLflow tracking/registry, and orchestration workflows.
- Member 3 (You): Local environment & storage optimization (D:\DockerDesktopData), Docker Compose serving & monitoring stack (phishguard-serving-api, prometheus, grafana), Kubernetes manifests & HPA, CI/CD security & workflow integration, architecture/workflow documentation, and final verification.
