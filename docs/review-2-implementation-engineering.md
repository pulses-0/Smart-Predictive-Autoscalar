# Review 2: Implementation and Engineering

## Functional Implementation

The repository implements the core autoscaling flow end to end:

- `rl_agent/environment.py`: Gymnasium environment with a 7-feature observation vector
- `rl_agent/agent.py`: PPO actor-critic model, rollout buffer, GAE, and policy updates
- `rl_agent/metrics_collector.py`: Prometheus collector plus synthetic fallback for local validation
- `rl_agent/scaler.py`: dry-run and live kubectl scaling execution
- `run_demo.py`: local end-to-end demo loop with dashboard state export

## Cloud and Hyperscaler Usage

### AWS

- EC2 hosts the k3s node and sample workload
- Prometheus runs near the workload for metrics collection
- S3 stores training data for downstream transfer and retention policies

### GCP

- Cloud Storage receives training artifacts
- Cloud Functions trigger retraining when new data lands
- Vertex AI is prepared for off-cluster model retraining

### Firebase

- Realtime Database stores decisions, health, and metrics snapshots
- Hosting serves the React dashboard

## Data, ML, and AI Workflow

### State Inputs

- CPU utilization
- Memory utilization
- Normalized request rate
- Current replica count
- Hour sine and cosine
- Day-of-week normalization

### Action Space

- `SCALE_DOWN`
- `MAINTAIN`
- `SCALE_UP`

### Reward Strategy

- Penalize SLA risk when CPU rises beyond the target band
- Penalize severe over-provisioning to reduce cost waste
- Penalize unnecessary scaling actions to reduce thrashing
- Reward operating near the target utilization window

## DevOps Practices

- Containerization: `Dockerfile`
- CI/CD workflow: `.github/workflows/deploy.yml`
- Infrastructure as code: `terraform/main.tf`
- Frontend production build: `npm run build`

## Security Implementation

- Environment-driven configuration via `.env.example`
- Firebase initialization falls back safely when credentials are absent
- S3 bucket configuration enables server-side encryption and blocks public access
- Cluster operations can run in `dry_run=True` mode before touching real infrastructure

## Engineering Evidence

- Python test suite: `python -m pytest tests -v`
- Demo runner: `python run_demo.py`
- Dashboard build: `npm run build`
- Terraform validation: `terraform init -backend=false` and `terraform validate`

## Key Code References

- `rl_agent/agent.py`
- `rl_agent/environment.py`
- `rl_agent/scaler.py`
- `firebase_bridge/sync.py`
- `dashboard/src/App.jsx`
