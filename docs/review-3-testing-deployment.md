# Review 3: Testing, Optimization, and Deployment

## Testing and Validation

The project includes automated checks across the major subsystems:

- agent behavior and checkpointing
- environment bounds and reward flow
- scaler dry-run behavior
- Firebase offline behavior
- synthetic metrics collector behavior
- demo runner smoke test and JSON export

### Validation Commands

```bash
python -m pytest tests -v
python -m compileall rl_agent firebase_bridge cloud_functions run_demo.py
cd dashboard && npm run build
cd terraform && terraform init -backend=false && terraform validate
```

## Monitoring and Visualization

- Dashboard panels surface CPU, memory, request rate, and replica count.
- Recent decisions are shown in a scaling timeline with confidence scores.
- The dashboard supports Firebase Realtime Database subscriptions and a local demo API fallback.
- Training progress includes reward tracking and loss metrics for live demonstration.

## Optimization and Scalability

- The reward function balances cost and reliability by penalizing both over-scaling and under-scaling.
- Off-cluster retraining reduces the need to keep heavyweight ML workloads on the serving cluster.
- Terraform splits cloud resources into AWS, GCP, and Firebase modules for easier scaling and maintenance.
- The metrics collector supports synthetic mode for low-cost local development.

## Deployment Quality and Reproducibility

### Local Demo

```bash
python -m pip install -r requirements.txt
python run_demo.py
cd dashboard
npm ci
npm run dev
```

### Production-Oriented Assets

- Docker image definition for the RL service
- GitHub Actions workflow for tests, dashboard build, and cloud deployments
- Terraform modules for AWS, GCP, and Firebase
- Cloud Function source for Vertex AI retraining triggers

## Risk Analysis and Mitigation

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Model drift | scaling quality degrades over time | retraining trigger via GCS and Vertex AI |
| Thrashing | unstable replica counts | reward penalties and cooldown-oriented design |
| Missing credentials | integration paths fail locally | offline fallback in Firebase sync and synthetic metrics mode |
| IaC drift or broken deployment | poor reproducibility | Terraform validation and modular infrastructure layout |
| Monitoring blind spots | weak operational visibility | dashboard, metrics sync, health updates, and demo API |

## Evidence Files

- `tests/test_agent.py`
- `tests/test_metrics_collector.py`
- `tests/test_demo.py`
- `run_demo.py`
- `dashboard/src/hooks/useFirebase.js`
- `terraform/firebase/firebase.tf`
