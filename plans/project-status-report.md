# RL-Powered Kubernetes Autoscaler — Complete Project Status Report

## Executive Summary

This project is an **RL-powered Kubernetes autoscaler prototype** that uses a PPO (Proximal Policy Optimization) agent to make intelligent scaling decisions for Kubernetes deployments. The system collects metrics from Prometheus, feeds them through a trained neural network policy, and produces scaling decisions that are streamed to a React dashboard via Firebase.

**Current milestone:** The project has completed local simulation, training, dashboard, and shadow-mode controller implementation. The **immediate next step** is running the first real shadow-mode validation against a live Prometheus + Kubernetes target.

---

## System Architecture

```mermaid
graph TB
    subgraph AWS [AWS Infrastructure]
        EC2[EC2 with k3s]
        S3[S3 Training Data]
        Prom[Prometheus]
        WebApp[web-app pods]
    end

    subgraph RLAgent [RL Agent - Python]
        PPO[PPO Actor-Critic]
        Env[Gym Environment]
        Collector[Metrics Collector]
        Encoder[State Encoder]
        Scaler[K3s Scaler]
        Controller[Shadow Controller]
    end

    subgraph GCP [Google Cloud]
        GCS[Cloud Storage]
        Vertex[Vertex AI]
        CF[Cloud Function]
    end

    subgraph FBStack [Firebase]
        RTDB[Realtime Database]
        Hosting[Firebase Hosting]
        Dashboard[React Dashboard]
    end

    Prom -->|PromQL queries| Collector
    Collector -->|MetricsSnapshot| Encoder
    Encoder -->|7-dim state vector| PPO
    PPO -->|action + confidence| Controller
    Controller -->|telemetry| RTDB
    Scaler -->|kubectl read| EC2
    RTDB --> Dashboard
    S3 -->|transfer| GCS
    GCS -->|trigger| CF
    CF -->|launch| Vertex
```

---

## Component-by-Component Status

### 1. PPO Agent — `rl_agent/agent.py` ✅ COMPLETE

| Aspect | Status | Details |
|--------|--------|---------|
| Actor-Critic Network | ✅ Done | Shared-trunk architecture: 7→128→128 shared, branching to actor head with 3 actions and critic head with 1 value |
| Training Loop | ✅ Done | GAE advantage estimation, clipped surrogate loss, entropy bonus, gradient clipping |
| Inference | ✅ Done | `select_action` for stochastic sampling, `get_action_probs` for deterministic probability output |
| Checkpoint Save/Load | ✅ Done | Saves network + optimizer state dicts; loads with `weights_only=False` |
| Saved Checkpoint | ✅ Done | `checkpoints/best_model.pt` exists from prior training |
| Test Coverage | ✅ Done | 8 tests covering forward pass shapes, probability validity, action selection, buffer ops, save/load round-trip |

**Key design decisions:**
- State dimension: 7 features — `cpu_util, mem_util, rps_norm, replicas_norm, hour_sin, hour_cos, day_of_week_norm`
- Action space: 3 discrete — `SCALE_DOWN=0, MAINTAIN=1, SCALE_UP=2`
- Hidden dimension: 128, with half-size heads (64)

---

### 2. Gymnasium Environment — `rl_agent/environment.py` ✅ COMPLETE

| Aspect | Status | Details |
|--------|--------|---------|
| Observation Space | ✅ Done | Box(0,1, shape=7), matching the 7-feature state vector |
| Action Space | ✅ Done | Discrete(3) — scale down, maintain, scale up |
| Reward Function | ✅ Done | Penalizes SLA violations exponentially, over-provisioning quadratically; sweet-spot bonus; action cost; boundary penalties |
| Synthetic Load Simulation | ✅ Done | Diurnal pattern with random spikes, load factor adapts to replica count |
| Test Coverage | ✅ Done | 10 tests covering reset shape, bounds, step tuple, scaling actions, min/max bounds, termination, info dict, reward signs |

**Reward function breakdown:**
- CPU > target + 0.1 → `-2.0 * (cpu - target)²` (SLA risk)
- CPU < target × 0.3 → `-0.5 * (target*0.3 - cpu)²` (waste)
- Sweet spot → `+1.0 - |cpu - target|`
- Scaling action cost → `-0.05`
- Boundary violations → `-1.0`

---

### 3. Metrics Collector — `rl_agent/metrics_collector.py` ✅ COMPLETE

| Aspect | Status | Details |
|--------|--------|---------|
| PrometheusCollector | ✅ Done | Queries CPU, memory, RPS via PromQL with configurable queries and timeout |
| Freshness-aware collection | ✅ Done | `collect_with_freshness` validates metric age against `max_age_seconds`, with retry support |
| SyntheticCollector | ✅ Done | Diurnal pattern, random spikes, correlated CPU/memory, seeded RNG |
| Factory function | ✅ Done | `create_collector` returns appropriate collector based on `simulate` flag |
| MetricsSnapshot | ✅ Done | Dataclass with `cpu_utilization`, `memory_utilization`, `request_rate`, `timestamp` |
| Test Coverage | ✅ Done | 4 tests covering bounded metrics, consecutive sample advancement, factory for both modes |

**Default PromQL queries:**
- CPU: `1 - avg(rate(node_cpu_seconds_total{mode="idle"}[2m]))`
- Memory: `1 - (node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes)`
- RPS: `sum(rate(http_requests_total[1m]))`

---

### 4. Kubernetes Scaler — `rl_agent/scaler.py` ✅ COMPLETE

| Aspect | Status | Details |
|--------|--------|---------|
| kubectl scale command | ✅ Done | Builds and executes `kubectl scale deployment` with namespace and kubeconfig |
| Replica read | ✅ Done | `get_current_replicas` via `kubectl get deployment -o jsonpath` |
| Retry-aware replica read | ✅ Done | `get_current_replicas_with_retry` with configurable retries and delay |
| Dry-run mode | ✅ Done | Logs scaling intent without touching cluster |
| Cluster status query | ✅ Done | `get_cluster_status` returns full deployment JSON |
| Test Coverage | ✅ Done | 6 tests covering dry-run scale up/down, maintain, replica read, cluster status, command building |

**Shadow-mode safety:** The controller sets `dry_run=False` on the scaler so replica reads hit the real cluster, but the controller loop **never calls `scaler.scale()`** in shadow mode.

---

### 5. State Encoder — `rl_agent/state_encoder.py` ✅ COMPLETE

| Aspect | Status | Details |
|--------|--------|---------|
| Live state encoding | ✅ Done | Pure function producing same 7-feature vector as training environment |
| Clamping | ✅ Done | All outputs clamped to [0.0, 1.0] |
| Null-safe fallbacks | ✅ Done | `None` metrics → sensible defaults (0.5 CPU, 0.5 mem, 0.25 RPS) |
| Timezone support | ✅ Done | Uses `zoneinfo` for non-UTC time features |
| Validation | ✅ Done | `validate_state_vector` checks shape, dtype, NaN, bounds |
| Test Coverage | ✅ Done | 14 tests covering shape, dtype, CPU/mem/RPS bounds, replica normalization, time features, None fallback, validation |

---

### 6. Configuration — `rl_agent/config.py` ✅ COMPLETE

| Config Class | Key Settings |
|-------------|-------------|
| `AgentConfig` | lr=3e-4, gamma=0.99, GAE lambda=0.95, clip=0.2, entropy=0.01, state_dim=7, action_dim=3, hidden=128 |
| `EnvironmentConfig` | min_replicas=1, max_replicas=20, target_cpu=0.65, target_mem=0.70, cooldown=60s |
| `InfraConfig` | Reads `PROMETHEUS_URL`, `TARGET_DEPLOYMENT`, `TARGET_NAMESPACE`, `KUBECONFIG` from env |
| `FirebaseConfig` | Reads `FIREBASE_SA_PATH`, `FIREBASE_DB_URL`, `FIREBASE_PROJECT_ID` from env |
| `ControllerConfig` | mode=shadow, interval=15s, metrics_max_age=30s, confidence_threshold=0.35, cooldown=60s, max_failures=3 |

All configs use `python-dotenv` and fall back to sensible defaults.

---

### 7. Live Controller — `rl_agent/controller.py` ✅ COMPLETE (code), ⏳ PENDING (validation)

| Aspect | Status | Details |
|--------|--------|---------|
| CLI argument parsing | ✅ Done | `--mode`, `--simulate`, `--checkpoint`, `--interval`, `--cooldown`, `--confidence`, `--log-level` |
| Config building | ✅ Done | CLI args override env vars override defaults |
| Checkpoint loading | ✅ Done | Fatal exit if missing; loads into PPOAgent |
| Collector initialization | ✅ Done | Prometheus by default, synthetic only with `--simulate` |
| Scaler initialization | ✅ Done | `dry_run=False` for real replica reads; shadow safety enforced by loop logic |
| Firebase initialization | ✅ Done | Offline-safe fallback |
| Control loop | ✅ Done | Signal handling (SIGTERM/SIGINT), iteration timing, graceful shutdown |
| Metrics collection | ✅ Done | Freshness-aware with retry; stale metrics rejected; consecutive failure tracking |
| Replica reading | ✅ Done | Retry-aware; drift detection logging; fallback to last known |
| State encoding + inference | ✅ Done | Encodes live state, validates vector, runs deterministic argmax inference |
| Suppression rules | ✅ Done | 5 rules: degraded mode, cooldown, low confidence, oscillation detection, MAINTAIN passthrough |
| Telemetry emission | ✅ Done | Pushes decision, metrics, and health to Firebase with full payload |
| Decision logging | ✅ Done | Structured logging with suppression reasons |
| Shadow-mode safety | ✅ Done | `scaler.scale()` is **never called** in the shadow loop path |
| Test Coverage | ✅ Done | 16 tests covering all suppression rules, replica computation, shadow-mode safety, startup, metrics fallback, cooldown, config building, freshness/retry usage, drift detection |

**Suppression rule priority:**
1. MAINTAIN actions pass through unsuppressed
2. Active oscillation suppression counter
3. Degraded mode (consecutive failures ≥ threshold)
4. Cooldown active
5. Low confidence (< 0.35)
6. New oscillation detection (opposite actions)

---

### 8. Firebase Bridge — `firebase_bridge/sync.py` ✅ COMPLETE

| Aspect | Status | Details |
|--------|--------|---------|
| Firebase Admin SDK init | ✅ Done | Lazy, idempotent initialization |
| Offline fallback | ✅ Done | Logs locally when Firebase is not configured |
| push_decision | ✅ Done | Pushes to `/autoscaler/decisions` with auto-timestamps |
| update_health | ✅ Done | Sets `/autoscaler/health` with heartbeat |
| push_metrics | ✅ Done | Pushes to `/autoscaler/metrics` |
| cleanup_old_decisions | ✅ Done | Removes old entries beyond `max_keep` threshold |
| Test Coverage | ✅ Done | 6 tests covering offline init, push/update/cleanup in offline mode, timestamp injection |

---

### 9. Demo Runner — `run_demo.py` ✅ COMPLETE

| Aspect | Status | Details |
|--------|--------|---------|
| Training loop | ✅ Done | Runs episodes with live state updates |
| API server | ✅ Done | HTTP server at port 8888 with CORS, serves `/api/state` |
| Dashboard data file | ✅ Done | Writes `dashboard/public/demo-data.json` |
| Firebase integration | ✅ Done | Pushes decisions/metrics/health in offline mode |
| Test Coverage | ✅ Done | 1 smoke test verifying dashboard state file output |

---

### 10. React Dashboard — `dashboard/` ✅ COMPLETE

| Aspect | Status | Details |
|--------|--------|---------|
| Framework | ✅ Done | React 18 + Vite 5 |
| Data source fallback chain | ✅ Done | Firebase RTDB → Demo API (localhost:8888) → Self-generated simulation |
| Components | ✅ Done | MetricsPanel, AgentBrain, ScalingTimeline, TrainingStats, ArchitectureDiagram |
| Firebase hook | ✅ Done | `useFirebase` with real-time listeners on decisions, metrics, health |
| Source indicator | ✅ Done | Header badge shows "Live from Firebase" / "Connected to Agent" / "Simulation Mode" |

---

### 11. Cloud Functions — `cloud_functions/main.py` 🔧 SCAFFOLDED

| Aspect | Status | Details |
|--------|--------|---------|
| GCS trigger | 🔧 Scaffolded | Filters for `training-data/*.jsonl` files |
| Vertex AI job launch | 🔧 Scaffolded | Creates `CustomContainerTrainingJob` with async execution |
| Health check | 🔧 Scaffolded | HTTP endpoint returning project/region info |
| **Not deployed** | ❌ | No container image `gcr.io/{project}/rl-trainer:latest` exists; no GCS bucket configured |

---

### 12. Terraform IaC — `terraform/` 🔧 PARTIALLY DEPLOYED

| Module | Status | Details |
|--------|--------|---------|
| AWS module | ✅ Active | EC2 with k3s + Prometheus bootstrap, VPC, S3, IAM |
| GCP module | 🔧 Scaffolded | Cloud Functions, GCS, IAM, Vertex AI — all defined but **commented out** in root module |
| Firebase module | 🔧 Scaffolded | Firebase project config — **commented out** in root module |
| State file | ⚠️ Present | `terraform.tfstate` and `.tfstate.backup` exist locally — **sensitive, do not push** |
| SSH key | ⚠️ Present | `rl-key.pem` exists locally — **sensitive, do not push** |

---

### 13. Docker — `Dockerfile` ✅ COMPLETE

| Aspect | Status | Details |
|--------|--------|---------|
| Base image | ✅ Done | `python:3.11-slim` |
| kubectl | ✅ Done | Installs latest stable kubectl |
| Dependencies | ✅ Done | Installs from `requirements.txt` |
| Default entrypoint | ✅ Done | Runs training in simulation mode |
| **Not tested for controller mode** | ⏳ | Entrypoint is training; no controller CMD variant |

---

### 14. Test Suite — `tests/` ✅ COMPLETE

| Test File | Tests | Coverage Area |
|-----------|-------|---------------|
| `test_agent.py` | 8 | ActorCritic network, PPOAgent actions/probs/update/save-load, RolloutBuffer |
| `test_environment.py` | 10 | Env reset, bounds, step, scaling, min/max, termination, info, rewards |
| `test_metrics_collector.py` | 4 | Synthetic bounds, sample advancement, factory for both modes |
| `test_scaler.py` | 6 | Dry-run scale up/down/maintain, replica read, cluster status, command build |
| `test_state_encoder.py` | 14 | Shape, dtype, all feature bounds, normalization, time features, None fallback, validation |
| `test_firebase_sync.py` | 6 | Offline init, push/update/cleanup, timestamp injection |
| `test_controller.py` | 16 | All suppression rules, replica computation, shadow safety, startup, metrics fallback, cooldown, config, freshness/retry, drift |
| `test_demo.py` | 1 | Demo runner smoke test |
| **Total** | **65** | |

---

## Maturity Matrix

```
Component                    Code    Tests   Local Run   Live Validated
─────────────────────────────────────────────────────────────────────────
PPO Agent                    ✅       ✅       ✅           N/A
Gym Environment              ✅       ✅       ✅           N/A
Metrics Collector            ✅       ✅       ✅ synth     ❌ Prometheus
State Encoder                ✅       ✅       ✅           ❌ live
K3s Scaler                   ✅       ✅       ✅ dry-run   ❌ real cluster
Controller                   ✅       ✅       ✅ simulate  ❌ real shadow
Firebase Bridge              ✅       ✅       ✅ offline   ❌ online
Demo Runner                  ✅       ✅       ✅           N/A
Dashboard                    ✅       —        ✅           ❌ Firebase live
Cloud Functions              🔧       —        ❌           ❌
Terraform AWS                ✅       —        ✅ applied   ⚠️ state exists
Terraform GCP/Firebase       🔧       —        ❌           ❌
Docker                       ✅       —        ❌           ❌
```

---

## What Is Fully Done

1. **PPO training pipeline** — Agent trains in simulation, produces checkpoints, converges on reward
2. **Gymnasium environment** — Realistic autoscaling simulator with diurnal patterns and spike injection
3. **Synthetic metrics** — Seeded, reproducible, bounded metric generation
4. **State encoder** — Standalone, pure-function encoder matching training feature space exactly
5. **Scaler abstraction** — kubectl-based scaling with dry-run and retry support
6. **Shadow-mode controller** — Full control loop with 5 suppression rules, freshness-aware metrics, retry-aware replica reads, drift detection, graceful shutdown
7. **Firebase sync** — Online/offline dual-mode with decision/metrics/health push
8. **Demo runner** — Training + API server + dashboard data file generation
9. **React dashboard** — 3-tier fallback data source, 5 visualization components
10. **Test suite** — 65 tests across 8 files covering all Python modules
11. **Saved checkpoint** — `checkpoints/best_model.pt` ready for inference
12. **Shadow-mode validation runbook** — Step-by-step preflight and validation guide
13. **AWS Terraform** — EC2 + k3s + Prometheus bootstrap, VPC, S3, IAM (applied)
14. **Docker image definition** — Ready for build

---

## What Is Partially Done

1. **Live controller runtime** — Code is complete and tested, but has never been run against a real Prometheus + Kubernetes target. The validation runbook exists but blockers remain (no `.env` file, no live environment variables set).

2. **Terraform GCP/Firebase modules** — IaC is defined in `terraform/gcp/` and `terraform/firebase/` but commented out in the root module. Not applied.

3. **Cloud Function** — Code exists but depends on a container image and GCS bucket that do not exist yet.

---

## What Is Not Done Yet

### Near-term (next milestone)

| Item | Description | Blocker |
|------|-------------|---------|
| **Shadow-mode validation run** | Run controller against real Prometheus + k8s | Need `PROMETHEUS_URL`, `KUBECONFIG`, `TARGET_DEPLOYMENT`, `TARGET_NAMESPACE` |
| **Environment file** | Create `.env` with real credentials | Manual step — requires live infra access |
| **Preflight verification** | Run Prometheus reachability + kubectl get deployment | Depends on env vars |

### Medium-term

| Item | Description |
|------|-------------|
| **Dry-run mode** | Controller emits formal scaling intents without executing them |
| **Active scaling mode** | Controller actually calls `scaler.scale()` with safety guards |
| **Docker controller entrypoint** | Add CMD variant for controller mode in Dockerfile |
| **GCP Terraform activation** | Uncomment and apply GCP + Firebase modules |
| **Cloud Function deployment** | Build trainer container, deploy function, configure GCS trigger |
| **Vertex AI retraining pipeline** | End-to-end: data upload → GCS trigger → Vertex job → model promotion |

### Long-term

| Item | Description |
|------|-------------|
| **Production hardening** | Health check endpoints, structured JSON logging, metrics export |
| **HPA conflict detection** | Detect and handle existing HPA on target deployment |
| **Multi-deployment support** | Scale multiple deployments from one controller |
| **Model A/B testing** | Run two policies in parallel, compare decisions |
| **Alerting integration** | PagerDuty/Slack alerts on degraded mode or repeated failures |
| **Dashboard Firebase live mode** | Test with real Firebase credentials and live data |
| **CI/CD pipeline** | GitHub Actions for test, build, deploy |
| **End-to-end proof** | Full cycle: train → deploy → shadow → dry-run → active → observe |

---

## File Inventory

### Core Python Modules

| File | Lines | Purpose |
|------|-------|---------|
| `rl_agent/agent.py` | 323 | PPO actor-critic model, training loop, inference, checkpoint I/O |
| `rl_agent/environment.py` | 163 | Gymnasium autoscaling simulator |
| `rl_agent/metrics_collector.py` | 184 | Prometheus + synthetic metrics collection |
| `rl_agent/scaler.py` | 199 | Kubernetes scaling adapter with retry |
| `rl_agent/state_encoder.py` | 103 | Live inference state encoder with validation |
| `rl_agent/controller.py` | 527 | Shadow-mode control loop with suppression |
| `rl_agent/config.py` | 93 | All configuration dataclasses |
| `firebase_bridge/sync.py` | 179 | Firebase RTDB sync with offline fallback |
| `run_demo.py` | 280 | Demo composition root with API server |
| `cloud_functions/main.py` | 87 | GCS-triggered Vertex AI retraining launcher |

### Dashboard

| File | Purpose |
|------|---------|
| `dashboard/src/App.jsx` | Main layout composing all panels |
| `dashboard/src/hooks/useFirebase.js` | 3-tier data source hook |
| `dashboard/src/components/MetricsPanel.jsx` | CPU/mem/RPS gauges |
| `dashboard/src/components/AgentBrain.jsx` | Action probability visualization |
| `dashboard/src/components/ScalingTimeline.jsx` | Decision history timeline |
| `dashboard/src/components/TrainingStats.jsx` | Training progress display |
| `dashboard/src/components/ArchitectureDiagram.jsx` | System architecture visual |

### Infrastructure

| File | Purpose |
|------|---------|
| `terraform/main.tf` | Root module — AWS active, GCP/Firebase commented |
| `terraform/aws/ec2.tf` | EC2 + k3s + Prometheus bootstrap |
| `terraform/aws/vpc.tf` | VPC + subnet + security group |
| `terraform/aws/s3.tf` | Training data bucket |
| `terraform/aws/iam.tf` | EC2 instance profile |
| `terraform/gcp/*.tf` | GCS, Cloud Functions, Vertex AI, IAM — scaffolded |
| `terraform/firebase/firebase.tf` | Firebase project config — scaffolded |
| `Dockerfile` | Python 3.11 + kubectl + training entrypoint |

### Tests

| File | Test Count |
|------|-----------|
| `tests/test_agent.py` | 8 |
| `tests/test_environment.py` | 10 |
| `tests/test_metrics_collector.py` | 4 |
| `tests/test_scaler.py` | 6 |
| `tests/test_state_encoder.py` | 14 |
| `tests/test_firebase_sync.py` | 6 |
| `tests/test_controller.py` | 16 |
| `tests/test_demo.py` | 1 |

---

## Critical Path to Next Milestone

The next real milestone is **shadow-mode validation against a live environment**. The critical path is:

```mermaid
graph LR
    A[Set env vars] --> B[Preflight: Prometheus reachable]
    A --> C[Preflight: kubectl works]
    B --> D[Synthetic smoke run]
    C --> D
    D --> E[Real shadow-mode run]
    E --> F[Observe: no scaling occurs]
    E --> G[Observe: real metrics consumed]
    E --> H[Observe: real replicas read]
    F --> I[Shadow validation PASS]
    G --> I
    H --> I
    I --> J[Move to dry-run mode]
```

**Blockers on this machine:**
- No `.env` file exists
- `PROMETHEUS_URL` is unset
- `KUBECONFIG` is unset
- `TARGET_DEPLOYMENT` is unset
- `TARGET_NAMESPACE` is unset
- Firebase environment variables are unset

---

## Security Notes

The following files are present in the workspace and must **never be pushed to a public repository**:

- `terraform/terraform.tfstate` — contains AWS resource IDs and metadata
- `terraform/terraform.tfstate.backup` — backup of the above
- `terraform/rl-key.pem` — SSH private key for EC2 access
- `.gitignore` correctly excludes `*.tfstate*`, `*.pem`, and `*service-account*.json`

---

## How to Run Everything

| Task | Command |
|------|---------|
| Install Python deps | `pip install -r requirements.txt` |
| Train agent | `python -m rl_agent.agent --simulate --episodes 50` |
| Run tests | `python -m pytest tests -q` |
| Run demo | `python run_demo.py` |
| Start dashboard | `cd dashboard && npm install && npm run dev` |
| Shadow controller - synthetic | `python -m rl_agent.controller --simulate --checkpoint checkpoints/best_model.pt` |
| Shadow controller - real | `python -m rl_agent.controller --checkpoint checkpoints/best_model.pt` |
| Build Docker image | `docker build -t rl-autoscaler .` |
| Deploy infra | `cd terraform && terraform init && terraform apply` |
