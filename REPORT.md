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


5. Experiment tracking and model selection (MLflow)

Nine validation trials were run: three configurations each for Logistic Regression, Random Forest and XGBoost. The decision threshold for each trial is chosen on the validation set to maximise phishing recall under a 10 percent false positive cap. Candidates are ranked by recall, then lower false positive rate, then PR-AUC. The test split is reserved and was not used for selection.

Model	Best configuration	Recall	False positive rate	PR-AUC
Logistic Regression	C = 0.1	0.9970	0.0769	0.99952
Random Forest (selected)	100 trees, min leaf 2	1.0000	0.0503	0.99998
XGBoost	180 trees, depth 4	0.9998	0.0209	0.99994

Random Forest was selected because the ranking rule puts recall first, which fits the cost of missing a phishing site. XGBoost has a lower false positive rate with almost identical recall, so it is a reasonable alternative if false alarms matter more.

Each run records the model type, hyperparameters, fit time, validation metrics and a confusion matrix. The selected model is registered as PhishGuardURLClassifier version 1 with the aliases candidate and retraining-candidate.

MLflow runs

MLflow model registry

6. Orchestration (Airflow and Kubeflow)

Airflow: the DAG phishguard_candidate_pipeline has six tasks in order: pull the raw data from DagsHub, validate, preprocess, prepare the Feast snapshot, train the candidate, then verify DVC status and run the tests. Each task has one retry after five minutes, an execution timeout and a failure callback that logs the DAG, task, run, attempt and log URL without credentials. Airflow does not run natively on Windows, so the DAG was executed inside a Linux container with airflow dags test, which finished with state success and 32 tests passing.

Airflow DAG test result

Full log: evidence/airflow/airflow-dag-test.txt

Kubeflow Pipelines: the pipeline phishguard-ai-kfp-pipeline has three components with typed inputs and outputs. preprocess_op runs validation, preprocessing and the Feast preparation. train_op receives its output and trains the candidate. evaluate_op reads the validation report and raises an error if PR-AUC is below 0.80 or the false positive rate is above 0.10, so a weak model cannot pass. The pipeline was compiled to pipelines/kubeflow/compiled_pipeline.yaml and executed with the KFP local runner inside a Linux container. All three tasks finished with status SUCCESS and the evaluate step returned an approval string.

Full log: evidence/kubeflow/kfp-run.txt

Roles and limits: Airflow schedules and orchestrates the DVC data and training stages. Kubeflow expresses the ML graph as components. Because of cost and Windows limits, the KFP pipeline was run with the local runner and not on a Kubeflow cluster, and the Airflow DAG calls DVC stages directly instead of triggering the KFP run through its API. Triggering KFP from Airflow is listed as future work.

7. Automated testing and CI/CD

The test suite has 32 tests covering unit tests for feature extraction, data validation, model training and prediction, API tests for valid, malformed and empty requests, Feast schema and retrieval tests, MLflow tracking tests and integration tests. When the trained model file is not present (as in CI, where it lives in DVC and not in Git), tests/conftest.py swaps in a fake model service so the API tests still run.

The CI workflow runs on every push and pull request: Ruff linting, Bandit static security scan, pip-audit dependency scan, the DVC contract check and dvc dag, then the full pytest suite. It uses read-only repository permissions and no cloud credentials. A failing step stops the workflow, which is the quality gate. Earlier runs failed at the security scan (Bandit B104 on the bind address, then known vulnerable dependency versions) and were fixed before the run turned green.

CI green run

CI failed quality gate

pip-audit reports one vulnerability with no available fix (PYSEC-2026-2447 in diskcache, a transitive dependency). It is explicitly ignored in the workflow and documented here as an accepted risk. The other findings were fixed by upgrading setuptools and pytest.

8. Serving, containers and Kubernetes

Flask API (serving/app.py, run by Gunicorn): GET /health, GET /model-info, POST /predict and GET /metrics. Requests are validated, an empty or missing url returns HTTP 400, internal errors return HTTP 500, and URLs are not logged. The decision threshold can be set with the environment variable PHISHGUARD_THRESHOLD.

BentoML: serving/bentoml_service.py exposes the same model with health, model_info and predict endpoints and was served locally on port 3001. Flask remains the required API.

BentoML test

Docker: Dockerfile.api installs the pinned dependencies and copies the source, the candidate model and the validation report, with no secrets and no dataset. Docker Compose runs the API, Prometheus and Grafana together.

Docker Compose services

Kubernetes (Docker Desktop cluster): a Deployment with two replicas, a NodePort Service (port 80 to container port 5000), readiness and liveness probes on /health, resource requests and limits, and a HorizontalPodAutoscaler from 2 to 5 pods at 70 percent CPU using metrics-server. The demo shows two running pods, a deleted pod being replaced automatically, a manual scale to four replicas, and the HPA reporting CPU usage. The Service spreads requests across ready pods. Limitations: a single node cluster, NodePort instead of a cloud load balancer, and no ingress or TLS.

Pods running

Pod deleted and replaced

Scaled to four replicas

Horizontal Pod Autoscaler

Service

9. AWS deployment

The Deploy to AWS workflow is started manually. It pulls the model and validation report from DagsHub with DVC, authenticates to AWS using GitHub secrets, builds the image and pushes it to Amazon ECR (phishguard-api, region ap-southeast-2) tagged with the commit SHA. No credential is stored in the repository.

ECR image

The image runs on an EC2 t3.micro instance (Amazon Linux 2023) through Docker with a restart policy. The instance uses an IAM role with ECR read only access plus an inline policy limited to the log group /phishguard/*. The security group allows only port 5000 for the API and port 22 for administration. The deployer IAM user can only push to ECR. A $5 monthly budget alert was created before deployment and the account runs on the AWS free plan credits.

EC2 instance

Security group

Budget alert

Prediction served from AWS (public endpoint, port 5000, IP shown in the EC2 screenshot; the address changes when the instance is restarted):

Prediction test against the AWS endpoint

CloudWatch: container logs are shipped to the log group /phishguard/api, and an alarm phishguard-api-high-cpu (CPU above 70 percent) sends an email through the SNS topic phishguard-alerts.

CloudWatch logs

CloudWatch alarm

SNS subscription confirmed

Rollback on AWS means running the container again with the previous image tag from ECR, since every image is tagged with its commit SHA. The EC2 update itself is manual, which is a limitation. Cost control: smallest instance, budget alert, restricted ports, and the instance is stopped or terminated after the demonstration.

10. Decision threshold change

The model was first evaluated with a validation tuned threshold of 0.005, which maximises recall but flagged a clearly safe site (google.com, probability 0.10) as phishing. Using validation data only (the test split stays closed), the trade-off is:

Threshold	Recall	False alarm rate	Precision
0.005	1.0000	0.0503	0.9712
0.05	0.9999	0.0157	0.9908
0.1	0.9998	0.0134	0.9922
0.2	0.9996	0.0100	0.9941
0.3	0.9994	0.0086	0.9950
0.5	0.9984	0.0030	0.9982

The AWS deployment uses 0.5: false alarms drop from 5.03 percent to 0.30 percent while only 0.16 percent more phishing URLs are missed. The value is an environment variable, so it can be changed without rebuilding the image. The local Compose and Kubernetes containers use the threshold stored in the model artifact unless the variable is set.

11. Monitoring, alerting and retraining

The API exposes Prometheus metrics: total requests, total errors, predictions by class and average inference latency. Prometheus scrapes them and Grafana shows the dashboard. A Grafana alert rule High API latency (average latency above 100 ms) was created and was made to fire for the demonstration by temporarily lowering the threshold to 10 ms. Prometheus also loads alert rules from monitoring/. A custom drift monitor script lives in monitoring/. CloudWatch covers the infrastructure alarm and application logs.

Grafana dashboard

Grafana alert rule

Alert firing

Prometheus targets

Prometheus alert rules

Investigation and retraining: when the latency alert or a drift signal fires, the operator checks the Grafana dashboard and the CloudWatch logs, then starts the retraining workflow (the Airflow DAG or dvc repro train_candidate, followed by python -m src.models.tracking --candidate). The new model is registered as a candidate with the retraining-candidate alias and only replaces the deployed model if it passes the promotion gates.

Promotion and rollback: scripts/promote_model.py compares the candidate with the deployed model. It rejects the candidate if its false positive rate is above the cap (0.10 by default), or if recall, false positive rate or PR-AUC is worse than the deployed model by more than a 0.001 tolerance. On promotion the previous model is archived, and rollback restores the latest archived version. The demonstration shows a promotion, a rejection (with a stricter 0.01 cap) and a rollback. Because the retrained candidate used the same data and seed, its metrics equalled the deployed model, which is expected for this controlled test.

Evidence: the files evidence/retraining/1-promote, 2-reject and 3-rollback (see the folder evidence/retraining).

Limitations: ground truth labels are not collected in production, so performance monitoring on live labels is described but not implemented, and drift was checked with custom code and not with a dedicated library.

12. Security, privacy and ethics

Implemented measures:

Secrets are stored only in GitHub secrets and local DVC configuration (.dvc/config.local is ignored by Git). No key or token is committed.
Least privilege IAM: a deployer user limited to ECR push, an EC2 role limited to ECR read and one log group path.
The security group exposes only the API port and the administration port.
Inputs are validated, URLs are never fetched or logged, and malformed requests return clear errors.
Static analysis (Bandit) and dependency scanning (pip-audit) run in CI.
The dataset licence is CC BY 4.0 and the dataset is attributed in the README.

Limitations and ethics: the model sees only URL text, so it can be evaded by carefully crafted URLs and can be biased toward URL styles that were common in the dataset. A false negative lets a phishing link through, and a false positive blocks a safe site. The API has no authentication or rate limiting, which is acceptable for a demonstration but not for production.

Risk assessment
Risk	Impact	Mitigation
Missed phishing URLs (false negatives)	Users reach a harmful site	Recall focused threshold selection, monitoring, retraining path
False alarms on safe sites	Loss of trust, blocked legitimate use	Threshold analysis (0.5 on AWS), promotion gate on false positive rate
Leaked cloud or DagsHub credentials	Account misuse and cost	GitHub secrets, ignored local config, least privilege IAM, access keys removed after the demo
Unexpected cloud cost	Budget overrun	Smallest instance, $5 budget alert, resources stopped after the demo
Public API abuse	Downtime or cost	Restricted ports, input validation, no authentication yet (documented gap)
Dataset drift over time	Accuracy loss	Drift monitor, alert, retraining and gated promotion
13. Reproducibility

A fresh clone of the repository installs from requirements-dev.txt and the full test suite passes without any model file, because the API tests use a fake model service when the artifact is absent.


Fresh clone test run
   ![Fresh clone tests](evidence/reproducibility/fresh-clone-tests.png)

   The fresh clone test was run inside a Linux container, because a Windows Application Control policy blocked a native SQLAlchemy library in a newly created virtual environment on the laptop.

The README documents the local environment, each pipeline phase, the serving stack, the AWS steps, the environment variable names (never their values) and the cleanup steps.

14. Individual contributions
Member	Main responsibilities
Sobia (Member 1, Data and ML Engineering)	Dataset selection, ingestion, validation, URL features and splits, Feast feature store, model training and selection, MLflow tracking, DVC stages and data versioning
Zainab (Member 2, MLOps and Automation)	Airflow DAG, the candidate reproduction workflow, CI workflow and quality gates, DagsHub and DVC integration
Minahil (Member 3, Deployment and Reliability)	Flask API, BentoML service, Docker and Compose, Kubernetes manifests and scaling demo, Prometheus and Grafana monitoring and alert, AWS deployment (ECR, EC2, CloudWatch, SNS, IAM, budget), promotion and rollback script, real Kubeflow components and run, final evidence and report

All members reviewed the overall architecture and can explain any component.

15. Limitations and future work
One dataset version, with a synthetic Feast timestamp.
Kubeflow was executed with the local runner and Airflow with dags test, not on hosted clusters, and Airflow does not yet trigger Kubeflow through its API.
The EC2 container update is manual. A future step is a workflow that deploys the new image to ECS or EC2 automatically with an approval step.
No live ground truth feedback loop, and no API authentication or rate limiting.
Single node Kubernetes cluster without ingress or TLS, and no container image scanning yet.
16. Evidence index

All screenshots and logs are in the evidence folder: aws, airflow, bentoml, ci, dagshub, diagrams, docker, dvc, feast, github, k8s, kubeflow, mlflow, monitoring, reproducibility, retraining.