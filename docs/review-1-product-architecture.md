# Review 1: Product Ideation and Architecture Design

## Problem Relevance and Clarity

Modern cloud-native applications face bursty traffic patterns that make static autoscaling thresholds unreliable. Reactive rules often scale too late during demand spikes and too slowly during traffic drops, which creates two business problems:

- SLA breaches when pods remain under-provisioned during sudden load increases
- Cost waste when replicas stay over-provisioned after demand falls

This project addresses that gap with a reinforcement-learning autoscaler that learns when to scale before the worst of the load arrives.

## Product Requirements Summary

- Product name: Intelligent Predictive Autoscaler
- Goal: proactively scale Kubernetes workloads using an RL policy instead of only threshold-based rules
- Primary users: platform engineers, DevOps teams, and cloud operations teams
- Core outputs: scaling decisions, confidence scores, live metrics, and training telemetry

## Objectives

1. Predict scaling needs using a PPO-based RL agent.
2. Stream decisions and operational telemetry to a live dashboard.
3. Support hybrid cloud execution with AWS for compute, GCP for retraining, and Firebase for low-latency visibility.
4. Keep the platform reproducible through Terraform, Docker, and GitHub Actions.

## Cloud-Native Architecture

```mermaid
graph TB
    subgraph AWS["AWS"]
        EC2["EC2 k3s node"]
        PROM["Prometheus"]
        APP["web-app deployment"]
        EC2 --> APP
        PROM --> EC2
    end

    subgraph AGENT["RL Agent"]
        ENV["Gym environment"]
        PPO["PPO actor-critic"]
        SCALE["k3s scaler"]
        METRICS["metrics collector"]
        METRICS --> ENV
        ENV --> PPO
        PPO --> SCALE
    end

    subgraph GCP["Google Cloud"]
        GCS["Cloud Storage"]
        CF["Cloud Function"]
        VERTEX["Vertex AI retraining"]
        GCS --> CF --> VERTEX
    end

    subgraph FIREBASE["Firebase"]
        RTDB["Realtime Database"]
        DASH["React dashboard"]
        RTDB --> DASH
    end

    PROM --> METRICS
    SCALE --> EC2
    PPO --> RTDB
    VERTEX --> PPO
```

## Architecture Justification

- AWS EC2 with k3s provides a lightweight and inexpensive cluster for the demo deployment.
- Prometheus supplies time-series metrics that match the autoscaling problem well.
- Gymnasium plus PPO makes the decision loop explicit and testable.
- Firebase Realtime Database simplifies low-latency dashboard updates without building a separate API backend.
- GCP Vertex AI isolates heavier retraining workloads from the serving cluster.

## Agile Planning and Backlog

### Epics

1. Multi-cloud infrastructure and cluster setup
2. RL environment and policy implementation
3. Real-time metrics, sync, and dashboard visibility
4. Testing, deployment, and operational hardening

### Representative User Stories

- As a platform engineer, I want the autoscaler to infer scale-up decisions from CPU, memory, and request-rate trends so that workload spikes are handled earlier.
- As an operator, I want recent decisions and confidence scores in a dashboard so that I can explain and verify agent behavior.
- As a cloud engineer, I want Terraform modules for AWS, GCP, and Firebase so that the environment is reproducible.
- As a reviewer, I want tests and deployment commands that I can run locally so that the project evidence is verifiable.

### Sprint Plan

| Sprint | Focus | Deliverables |
| --- | --- | --- |
| Sprint 1 | Architecture and planning | PRD, architecture diagram, backlog, cloud module design |
| Sprint 2 | Core implementation | RL agent, environment, scaler, synthetic metrics collector |
| Sprint 3 | Platform integration | Firebase sync, dashboard, cloud function trigger, Terraform modules |
| Sprint 4 | Quality and review prep | tests, demo runner, validation commands, risk and deployment documentation |

## Security and Reliability Design

- Secrets are externalized through environment variables and service account files instead of being hardcoded.
- AWS and GCP infrastructure use dedicated IAM resources to support least-privilege access patterns.
- S3 storage is encrypted at rest and public access is blocked.
- The scaler supports dry-run mode so logic can be validated without mutating a cluster.
- Firebase sync gracefully degrades to offline logging when credentials are unavailable.

## Documentation and Presentation Evidence

- Architecture and problem framing: `README.md`
- Review narrative: `Mini_Project_Report.md`
- Rubric-aligned notes: `docs/review-1-product-architecture.md`
