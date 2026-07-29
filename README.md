# Dockerizing an Airline Ticket Pricing Machine Learning Pipeline

> **AIG130 – Cloud Computing for Machine Learning** · AIG 2026 Winter · Project 2 · Group 3
> Farbod Bagheri · Julia Ysobel Pineda · Yakhneshan Sivaperuman · Bahar Arabalanjari · Gang Jun

A fully containerized, cloud-ready machine learning service that predicts airline ticket prices. The project takes an existing Linear Regression pricing model and turns it into a portable, reproducible system running consistently across **local Docker**, **AWS ECS/SageMaker**, and **Hugging Face Spaces**.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [The ML Pipeline](#the-ml-pipeline)
- [Containerization with Docker](#containerization-with-docker)
- [CI/CD Pipeline](#cicd-pipeline)
- [Frontend Application](#frontend-application)
- [Testing & Validation](#testing--validation)
- [Cross-Environment Portability](#cross-environment-portability)
- [Evaluation & Impact](#evaluation--impact)
- [Future Work](#future-work)
- [Project Structure](#project-structure)

---

## Overview

This project adapts an airline ticket pricing application into a fully containerized, cloud-ready ML service. The original solution predicted ticket prices for specific routes and flight configurations using a **Linear Regression** model trained on a cleaned airline dataset. Building on that work, we use Docker and cloud services to improve the **reproducibility, portability, and operational robustness** of the system.

The solution is split into a **backend inference service** and a **frontend user interface**, both containerized:

- **Backend** — exposed via FastAPI; runs locally, on AWS (SageMaker or ECS), or as a Docker-based Hugging Face Space, all from the same serialized model artifacts.
- **Frontend** — a Streamlit application that queries the backend, deployed as a container on **Amazon ECS Fargate**.

The four main objectives:

1. **Review & refine** the original ML pipeline so it is ready for containerization, with clear separation between EDA, training, and inference.
2. **Design & inspect** Docker configuration (`Dockerfile`) and dependency specs (`requirements.txt`) so all runtime dependencies and environment settings are captured inside images.
3. **Implement a CI/CD pipeline** that builds and deploys the containerized Streamlit frontend to Amazon ECS Fargate while managing the backend in SageMaker.
4. **Deploy the backend** as a FastAPI endpoint on a Hugging Face Docker Space, consumed by the same frontend running on a local laptop.

---

## Architecture

The application separates a **Streamlit frontend** from a **FastAPI backend**, connected over HTTP. The backend loads the serialized ML artifacts (`model.joblib`, `scaler.joblib`) and preprocessing logic, and returns predictions to the UI.

<p align="center">
  <img src="images/app_architecture.png" alt="Application architecture: User → Streamlit frontend → FastAPI backend → ML model artifacts" width="440">
</p>

The **backend URL is configurable via an environment variable** (`API_URL`), so the same frontend image can point at a local FastAPI container, an AWS backend, or the Hugging Face endpoint just by changing a runtime setting — no code changes.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Model | Linear Regression + MinMaxScaler (scikit-learn) |
| Backend API | FastAPI + Uvicorn |
| Frontend | Streamlit |
| Containerization | Docker (`python:3.10-slim` base) |
| Registry | Amazon ECR |
| Compute | Amazon ECS Fargate, AWS SageMaker |
| Routing | Application Load Balancer (ALB) |
| CI/CD | GitHub Actions |
| External hosting | Hugging Face Docker Spaces |
| Data/Utils | pandas, numpy, joblib, pydantic, requests |

---

## The ML Pipeline

The dataset is an airline ticket pricing CSV (`Clean_Dataset.csv`) combining historical flight records with fields such as **airline, source city, destination city, departure/arrival time buckets, number of stops, ticket class, flight duration, and observed ticket price**. It is reused both in the training notebook and in the Streamlit frontend for lookup and filtering.

**EDA.** We examined distributions of price, duration, and route frequency, and analysed how prices vary across airlines, stops, and classes. Missing values were inspected, erroneous records removed, and categorical labels for airlines and cities normalized to keep training and serving consistent. EDA also surfaced useful time features — departure/arrival time-of-day buckets and **days left** until departure.

**Model.** Several algorithms were evaluated (Linear Regression, Decision Trees, XGBoost, simple baselines). Although XGBoost was competitive, the deployed model is a **Linear Regression + MinMaxScaler**, chosen for its simplicity, efficiency, and interpretability. Training splits the cleaned dataset, fits the scaler and model on the training portion, and exports `model.joblib` and `scaler.joblib` once RMSE/R² are satisfactory.

<p align="center">
  <img src="images/ml_training_pipeline.png" alt="EDA and model training pipeline: load data → preprocessing → train multiple models → model selection → export artifacts" width="360">
</p>

**Enhancements for containerization:**

- **Code modularity** — training logic stays in the notebook; inference logic lives in `api.py` / `inference.py`; label encoding and feature ordering are centralized to prevent divergence.
- **Config via environment variables** — hard-coded paths and endpoints (e.g. the API URL) moved to configuration, enabling switching between local, SageMaker, and Hugging Face endpoints without code changes.
- **Dependency management** — a single `requirements.txt` (FastAPI, uvicorn, pydantic, pandas, numpy, scikit-learn, joblib, streamlit, requests) is the source of truth for both local dev and image builds.
- **Consistent feature names** — training-time feature names aligned with inference payload keys so the scaler/model see exactly the same structure (critical when scikit-learn is fitted with named features), avoiding training–serving skew.

---

## Containerization with Docker

Two separate images are built — one for the backend, one for the frontend.

### Backend — FastAPI Inference Service

Loads the trained model and scaler and exposes a `/predict` endpoint that accepts flight details as JSON and returns a predicted price.

```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY api.py .
COPY model.joblib .
COPY scaler.joblib .
EXPOSE 8888
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8888"]
```

### Frontend — Streamlit UI

Packaged into its own image, independent of the backend. It differs from the backend image by using a different port and start command, and by copying the cleaned dataset (`Clean_Dataset.csv`) into the image so the frontend can filter flight options locally without calling the backend.

---

## CI/CD Pipeline

Source code (`app.py`, the `Dockerfile`, `requirements.txt`, and the ECS task definition) lives in GitHub. When code is pushed to the **main** branch, the GitHub Actions workflow (`fe-ci-cd-ecs.yml`) triggers automatically:

1. **Build** the Docker image from the frontend `Dockerfile`.
2. **Tag** it with the Git commit SHA (for traceability) plus a human-readable tag.
3. **Push** to Amazon ECR.
4. **Render** a new ECS task definition and **deploy** to the ECS service, launching new tasks from the freshly built image.

An **Application Load Balancer (ALB)** sits in front of the ECS tasks and routes incoming HTTP traffic to whichever task is running, exposing the app on a stable URL. This automation closes the loop between a code change and the running cloud service, eliminating manual Docker commands on a developer machine.

<p align="center">
  <img src="images/cicd_architecture.png" alt="CI/CD architecture: GitHub → GitHub Actions (build, tag, push) → Amazon ECR → ECS Fargate behind an Application Load Balancer" width="680">
</p>

The screenshot below shows a successful **CD – Deploy frontend to ECS** run in GitHub Actions: the image layers are pushed to ECR, a new task definition is rendered, and the ECS deployment starts.

<p align="center">
  <img src="images/cicd_pipeline.png" alt="GitHub Actions run deploying the frontend to Amazon ECS" width="520">
</p>

---

## Frontend Application

The **Airline Dynamic Pricing Model** Streamlit UI lets users pick a flight date, airline, class, departure city, and destination city. It computes the *days until flight*, filters matching flights from the dataset, and calls the `/predict` API to obtain model-based prices for each candidate flight — highlighting the cheapest option and paginating through all matches.

<p align="center">
  <img src="images/frontend_ui.png" alt="Airline Dynamic Pricing Model Streamlit interface" width="560">
</p>

---

## Testing & Validation

**Environment consistency.** Predictions from the FastAPI service running directly on the host were compared with the same service inside the Docker container using identical JSON requests — results matched with only negligible floating-point differences. The frontend container was then deployed to ECS Fargate via GitHub Actions + ECR, and identical requests through the ALB endpoint produced the same outputs as the local container.

**Dependency & configuration encapsulation.** Running the containers on a clean machine with only Docker installed required no extra package installation, confirming all Python libraries and model artifacts are baked into the images. The backend API URL is externalized via an environment variable, so the same frontend image points to local FastAPI, SageMaker, or a Hugging Face endpoint just by changing `API_URL`.

**Hugging Face integration.** The same model and scaler were deployed as a FastAPI app on a Hugging Face Docker Space exposing `/predict`. The local Streamlit frontend was pointed at `https://gangjun-airticket.hf.space/predict`, mapping its internal column names (`source_city`, `destination_city`, `departure_time`, `arrival_time`, `days_left`) to the schema expected by the HF app. End-to-end tests confirmed the laptop frontend obtains predictions from the HF endpoint consistent with the AWS-based service.

<p align="center">
  <img src="images/huggingface_integration.png" alt="Hugging Face integration: local laptop Streamlit frontend calling a Docker-based backend endpoint hosted on Hugging Face Spaces over HTTPS" width="680">
</p>

---

## Cross-Environment Portability

Two design choices make portability work:

1. **ECR as the single image registry** — both local Docker and ECS Fargate pull the *same* stored image, so environments never run different versions of the app.
2. **Configurable backend URL** — the endpoint is an environment variable rather than hardcoded, so one image serves local, AWS, and Hugging Face targets.

Together these ensured the same inputs produce matching predictions across all three environments.

---

## Evaluation & Impact

**Technical effectiveness.** The containerized solution delivers end-to-end price predictions across local development, Docker images, and cloud services. The Linear Regression model stays lightweight and interpretable; Docker guarantees consistent inference logic everywhere; FastAPI and Streamlit keep clear API/UI boundaries; and CI/CD automates building, testing, and deploying. From an MLOps view, there is now a reproducible path from training artifacts to production-like services with automated smoke tests, versioned images, and parameterized configuration.

**Reproducibility, portability, scalability.** Any collaborator can pull the same image and run it without setting up Python environments. Images run on local Docker, AWS ECS, and Hugging Face Spaces with consistent behavior, supporting multi-cloud/hybrid deployments. ECS Fargate scales frontend tasks and SageMaker scales inference capacity.

**Trade-offs.** Building, scanning, and pushing images per change increases build time versus local scripts; misconfigured ECS/SageMaker resource limits can over- or under-provision; and there is a learning curve around task definitions, IAM roles, and networking — accepted here in exchange for a more production-like path.

---

## Future Work

- **Deeper Hugging Face integration** — use the HF Hub as a model registry (load models at startup via a `MODEL_ID` env var instead of baking `model.joblib` into images); add complementary models (e.g. time-series or language models) for richer features/explanations; expose the pricing model via HF Inference Endpoints.
- **Automated retraining & extended MLOps** — logging/monitoring of request and prediction distributions; scheduled or trigger-based retraining; CI/CD-integrated retraining with automated packaging, testing, and rollback; and blue-green / canary rollouts comparing error distributions before promoting a new model.

---

## Project Structure

```
.
├── api.py                 # FastAPI backend — loads model/scaler, /predict endpoint
├── inference.py           # Centralized inference / encoding logic
├── app.py                 # Streamlit frontend
├── model.joblib           # Serialized Linear Regression model
├── scaler.joblib          # Serialized MinMaxScaler
├── Clean_Dataset.csv      # Cleaned airline dataset (lookup & filtering)
├── requirements.txt       # Single source of truth for dependencies
├── Dockerfile             # Backend / frontend image definitions
├── .github/workflows/
│   └── fe-ci-cd-ecs.yml   # GitHub Actions: build → ECR → ECS deploy
├── ecs-task-definition.json
└── images/
    ├── app_architecture.png        # App architecture diagram
    ├── ml_training_pipeline.png     # EDA & training pipeline diagram
    ├── cicd_architecture.png        # CI/CD architecture diagram
    ├── huggingface_integration.png  # Hugging Face integration diagram
    ├── cicd_pipeline.png            # GitHub Actions deploy run (screenshot)
    └── frontend_ui.png              # Streamlit interface (screenshot)
```

---

## Conclusion

This project demonstrates how an existing airline ticket pricing model can be transformed into a portable, containerized, cloud-ready application. By reviewing and enhancing the original pipeline, building Docker images for the FastAPI backend and Streamlit frontend, and validating behavior across local Docker, AWS ECS, and Hugging Face Spaces, containerization materially improves reproducibility, portability, and operational reliability — providing a solid foundation for future MLOps extensions.
