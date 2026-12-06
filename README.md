
# ML Regression — End-to-End MLOps Project

A learning-oriented machine learning engineering project demonstrating the end-to-end lifecycle of an ML model, from synthetic data generation and model training to API deployment, automated testing, and continuous integration.

The project uses a simplified injection moulding problem to predict filling time based on injection flow rate. Will extend with more complex models.

## Objectives

- Build a reproducible machine learning pipeline.
- Separate model training from inference.
- Deploy a trained model through a REST-style API.
- Implement input validation and error handling.
- Establish automated unit and integration testing.
- Automate software verification through continuous integration.
- Establish a foundation for production-grade MLOps.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| uv | Package and environment management |
| NumPy | Numerical computation and data generation |
| Scikit-learn | Model training and evaluation |
| Matplotlib | Model performance visualisation |
| Joblib | Model serialisation and persistence |
| Pydantic | Input and output validation |
| FastAPI | API development |
| Uvicorn | ASGI web server |
| HTTPX | HTTP client |
| HTTPX2 | Starlette TestClient backend |
| pytest | Automated testing |
| pytest-cov | Test coverage measurement |
| GitHub Actions | Continuous integration |

## Project Structure

```text
.
├── .github/
│   └── workflows/
│       └── ci.yml
├── app/
│   ├── main.py
│   └── client.py
├── artifacts/
│   ├── model.joblib
│   └── metadata.json
├── src/
│   ├── api/
│   │   ├── schemas.py
│   │   └── service.py
│   ├── data.py
│   ├── train.py
│   ├── predict.py
│   └── visualise.py
├── tests/
│   ├── conftest.py
│   ├── test_data.py
│   ├── test_model.py
│   ├── test_schemas.py
│   ├── test_service.py
│   └── test_api.py
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

Generated artifacts, virtual environments, and caches are excluded from version control. Package marker files are omitted from the diagram for brevity.

## System Architecture

### Training Pipeline

```mermaid
flowchart TD
    A[Synthetic Data Generation] --> B[Train/Test Split]
    B --> C[Model Training]
    C --> D[Model Evaluation]
    D --> E[Model Serialisation]
    E --> F[Model Artifact]
    D --> G[Performance Visualisation]
    D --> H[Experiment Metadata]
```

### Inference Pipeline

```mermaid
flowchart TD
    A[HTTP Client] --> B[Uvicorn]
    B --> C[FastAPI]
    C --> D[Pydantic Validation]
    D --> E[Prediction Service]
    F[Saved Model Artifact] --> E
    E --> G[Scikit-learn Inference]
    G --> H[Response Schema]
    H --> I[JSON Response]
```

The training and inference pipelines are independent. The inference service loads the trained model during application startup and reuses it for subsequent requests without retraining.

## Machine Learning Problem

The synthetic data follows the relationship:

$$
y = 20 - 0.3x + \epsilon
$$

where:

- $x$ is the injection flow rate in cm³/s.
- $y$ is the filling time in seconds.
- $\epsilon$ represents random Gaussian noise.

The input and noise distributions are:

$$
x \sim \mathcal{U}(10,50)
$$

$$
\epsilon \sim \mathcal{N}(0,0.5^2)
$$

A linear regression model learns the relationship:

$$
\hat{y} = w_0 + w_1x
$$

using Ordinary Least Squares (OLS):

$$
\min_{w_0,w_1}
\sum_{i=1}^{N}(y_i-w_0-w_1x_i)^2
$$

### Training Configuration

| Parameter | Value |
|---|---|
| Number of samples | 1,000 |
| Training split | 80% |
| Testing split | 20% |
| Random seed | 42 |
| Input domain | 10–50 cm³/s |
| Noise standard deviation | 0.5 seconds |
| Model | Linear Regression |

### Evaluation Metrics

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of determination (R²)
- Residual analysis

The theoretical population performance of the optimal predictor is approximately:

| Metric | Theoretical Value |
|---|---:|
| MAE | 0.399 s |
| RMSE | 0.500 s |
| R² | 0.980 |

Actual evaluation metrics are recorded in `artifacts/metadata.json` after training.

## Getting Started

### Prerequisites

- Git
- uv
- Python version specified in `.python-version`

### Install Dependencies

```bash
uv sync --locked
```

This creates the virtual environment and installs the dependencies specified in `uv.lock`.

### Train the Model

```bash
uv run python -m src.train
```

The training pipeline:

1. Generates reproducible synthetic data.
2. Splits data into training and testing sets.
3. Trains the regression model.
4. Evaluates predictive performance.
5. Saves the trained model.
6. Records experiment metadata.
7. Generates diagnostic plots.

Generated artifacts:

```text
artifacts/
├── model.joblib
└── metadata.json
```

### Run Standalone Inference

```bash
uv run python -m src.predict
```

This loads the saved model and performs predictions without retraining.

## API Deployment

### Start the Local Server

```bash
uv run uvicorn app.main:app --reload
```

The server is available at:

http://127.0.0.1:8000

### API Documentation

FastAPI automatically generates interactive API documentation:

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc
- OpenAPI schema: http://127.0.0.1:8000/openapi.json

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Application health check |
| POST | `/predict` | Generate a filling time prediction |

### Health Check

```bash
curl http://127.0.0.1:8000/health
```

Response:

```json
{
    "status": "healthy"
}
```

### Prediction Request

```bash
curl -X POST \
    http://127.0.0.1:8000/predict \
    -H "Content-Type: application/json" \
    -d '{"flow_rate": 30.0}'
```

Example response:

```json
{
    "predicted_fill_time": 11.0
}
```

The actual prediction depends on the trained model.

### Input Validation

The prediction endpoint enforces:

- Numerical input type.
- Flow rate between 10 and 50 cm³/s.
- Required input fields.
- Rejection of undeclared fields.
- Strict type validation.

Invalid requests return HTTP status code `422`.

### Python API Client

With the server running, execute:

```bash
uv run python -m app.client
```

The client communicates with the inference service through HTTP without directly accessing the trained model.

## Automated Testing

The project uses pytest for unit, integration, and model quality testing.

| Test Module | Responsibility |
|---|---|
| `test_data.py` | Data dimensions, validity, and reproducibility |
| `test_schemas.py` | Input validation and boundary conditions |
| `test_model.py` | Model parameters, quality, persistence, and training pipeline |
| `test_service.py` | Model loading and prediction logic |
| `test_api.py` | API endpoints and integration behaviour |
| `conftest.py` | Shared fixtures and temporary model artifacts |

### Testing Principles

- Arrange, Act, Assert (AAA).
- Deterministic test fixtures.
- Dependency injection.
- Test isolation.
- Parameterised testing.
- Boundary value testing.
- Floating-point tolerance.
- Statistical model quality thresholds.
- Application factory pattern.

Tests generate their own temporary model artifacts and do not depend on locally trained models.

### Run All Tests

```bash
uv run python -m pytest -v
```

### Run Individual Test Modules

```bash
uv run python -m pytest tests/test_api.py -v
```

### Measure Test Coverage

```bash
uv run python -m pytest \
    --cov=src \
    --cov=app.main \
    --cov-branch \
    --cov-report=term-missing
```

### Generate HTML Coverage Report

```bash
uv run python -m pytest \
    --cov=src \
    --cov=app.main \
    --cov-report=html
```

The report is generated at `htmlcov/index.html`.

## Continuous Integration

GitHub Actions automatically executes the test suite whenever code is pushed or a pull request is updated.

The workflow is defined in:

```text
.github/workflows/ci.yml
```

### CI Pipeline

```mermaid
flowchart TD
    A[Git Push / Pull Request] --> B[GitHub Actions Runner]
    B --> C[Checkout Repository]
    C --> D[Install uv and Python]
    D --> E[Install Locked Dependencies]
    E --> F[Execute pytest]
    F --> G{All Tests Passed?}
    G -->|Yes| H[CI Passed]
    G -->|No| I[CI Failed]
```

The pipeline verifies application behaviour in a clean Linux environment, independently of the local development machine.

Dependency installation uses `uv.lock` to ensure reproducibility.

### Trigger CI

```bash
git add .
git commit -m "Update project"
git push
```

Workflow results and execution logs are available in the repository's **Actions** tab.

## Engineering Principles

This project applies the following software and ML engineering principles:

- Separation of training and inference.
- Separation of concerns.
- Modular application architecture.
- Reproducible dependency management.
- Explicit API contracts.
- Runtime data validation.
- Application lifecycle management.
- Dependency injection.
- Application factory pattern.
- Automated software verification.
- Statistical model quality verification.
- Independent client-server architecture.
- Continuous integration.

## Command Reference

| Operation | Command |
|---|---|
| Synchronise dependencies | `uv sync --locked` |
| Add runtime dependency | `uv add <package>` |
| Add development dependency | `uv add --dev <package>` |
| Train model | `uv run python -m src.train` |
| Standalone inference | `uv run python -m src.predict` |
| Start API server | `uv run uvicorn app.main:app --reload` |
| Run API client | `uv run python -m app.client` |
| Run tests | `uv run python -m pytest -v` |
| Trigger CI | `git push` |

## MLOps Roadmap

### Phase 1 — Project Foundations

- [x] Python environment management with uv
- [x] Modular project structure
- [x] Reproducible synthetic data generation
- [x] Git version control

### Phase 2 — Model Development

- [x] Mathematical problem formulation
- [x] Model training
- [x] Model evaluation
- [x] Performance visualisation
- [x] Model serialisation
- [x] Experiment metadata
- [x] Independent inference

### Phase 3 — Model Serving

- [x] FastAPI application
- [x] Pydantic input and output schemas
- [x] Prediction service
- [x] Application lifespan management
- [x] Local deployment with Uvicorn
- [x] Independent HTTP client

### Phase 4 — Software Quality and CI

- [x] Unit testing
- [x] Integration testing
- [x] Model quality testing
- [x] Test fixtures and isolation
- [x] Application factory
- [x] GitHub Actions CI
- [x] Automated testing on Git push

### Phase 5 — Containerisation

- [ ] Docker fundamentals
- [ ] Dockerfile implementation
- [ ] Containerised inference service
- [ ] Multi-stage builds
- [ ] Container image optimisation
- [ ] Container testing in CI

### Phase 6 — Model Lifecycle Management

- [ ] Experiment tracking with MLflow
- [ ] Model versioning
- [ ] Model registry
- [ ] Dataset versioning
- [ ] Training configuration management

### Phase 7 — Production Deployment

- [ ] Container registry
- [ ] Continuous delivery/deployment
- [ ] Cloud infrastructure
- [ ] Deployment environments
- [ ] Scalability and load balancing
- [ ] Authentication and security

### Phase 8 — Production Monitoring

- [ ] Structured logging
- [ ] API latency monitoring
- [ ] Error rate monitoring
- [ ] Model performance monitoring
- [ ] Data and model drift detection
- [ ] Automated retraining strategy

## Current Milestone

A reproducible, modular, automatically tested machine learning inference service with a working continuous integration pipeline.

## Limitations

- The dataset is synthetic and does not represent a physically accurate injection moulding simulation.
- The model uses a single input feature.
- Input domain constraints are hardcoded.
- Model artifacts are stored locally.
- API integration tests do not exercise real network communication through Uvicorn.
- Production deployment, scalability, security, and monitoring are not yet implemented.

## Purpose

This repository serves as a practical learning environment for machine learning engineering and MLOps, with an emphasis on understanding the mathematical, software engineering, and infrastructure foundations behind production ML systems.
