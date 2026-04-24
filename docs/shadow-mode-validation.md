# Shadow Mode Validation Runbook

This runbook covers the next project step after Phase 1 controller implementation:
running the live controller in `shadow` mode against a real environment.

## Goal

Validate that the controller can:

- read real metrics from Prometheus
- read real replica counts from Kubernetes
- encode state and run inference
- apply suppression logic safely
- emit telemetry
- never change cluster state

## Scope

This is a `shadow`-mode validation only.

The controller must:

- use real Prometheus metrics by default
- optionally use synthetic metrics when `--simulate` is passed
- read real replica counts when kube access is available
- never call real scaling in shadow mode

This runbook does not enable:

- dry-run execution
- active scaling
- model promotion
- Vertex retraining

## Prerequisites

You need a reachable target environment with:

- a Prometheus instance
- a Kubernetes deployment to observe
- a kubeconfig with read access to the target deployment
- an existing model checkpoint at `checkpoints/best_model.pt`

Optional:

- Firebase credentials if you want remote dashboard telemetry

## Required Runtime Inputs

Set these before the real shadow-mode run:

- `PROMETHEUS_URL`
- `TARGET_DEPLOYMENT`
- `TARGET_NAMESPACE`
- `KUBECONFIG`

Optional:

- `FIREBASE_DB_URL`
- `FIREBASE_SA_PATH`
- `FIREBASE_PROJECT_ID`

## Preflight Checklist

### 1. Controller baseline

Run:

```powershell
python -m pytest tests -q
python -m rl_agent.controller --help
```

Expected:

- tests pass
- controller CLI help prints successfully

### 2. Checkpoint exists

Run:

```powershell
Get-Item checkpoints\best_model.pt
```

Expected:

- checkpoint file exists

### 3. Prometheus reachability

Run:

```powershell
Invoke-WebRequest "$env:PROMETHEUS_URL/api/v1/query?query=up" | Select-Object -ExpandProperty StatusCode
```

Expected:

- HTTP `200`

### 4. Kubernetes reachability

Run:

```powershell
kubectl --kubeconfig "$env:KUBECONFIG" get deployment "$env:TARGET_DEPLOYMENT" -n "$env:TARGET_NAMESPACE"
```

Expected:

- deployment details returned successfully

### 5. Confirm shadow-mode safety

Run:

```powershell
Select-String -Path rl_agent\controller.py -Pattern "scale\("
```

Expected:

- no live scaling call in the shadow-mode loop path

### 6. Optional Firebase telemetry check

If Firebase is configured, confirm the controller has valid credentials and DB URL.

## Local Smoke Commands

### Synthetic smoke run

```powershell
python -m rl_agent.controller --simulate --checkpoint checkpoints/best_model.pt --interval 5
```

Use this to validate:

- startup
- checkpoint loading
- control loop stability
- clean shutdown

### Real shadow-mode run

```powershell
python -m rl_agent.controller --checkpoint checkpoints/best_model.pt --interval 15
```

Use this only after Prometheus and kube preflight checks pass.

## What To Observe During Shadow Mode

For at least one validation session, verify:

- the process stays alive
- no scaling occurs
- real replica counts are read
- decisions are logged
- suppression happens when needed
- no repeated startup/shutdown loop occurs

If Firebase is configured, verify:

- `/autoscaler/health` updates
- `/autoscaler/metrics` receives snapshots
- `/autoscaler/decisions` receives events

## Success Criteria

Shadow-mode validation is successful when all of the following hold:

- controller starts with the intended checkpoint
- Prometheus metrics are consumed without falling back to synthetic mode
- real replica counts are observed from the target deployment
- no cluster mutation occurs
- telemetry updates are visible locally or in Firebase
- no recurring fatal errors appear during the validation window

## Current Known Blockers On This Machine

At the time this runbook was created, the local workspace had:

- no `.env` file
- `PROMETHEUS_URL` unset
- `KUBECONFIG` unset
- `TARGET_DEPLOYMENT` unset
- `TARGET_NAMESPACE` unset
- Firebase environment variables unset

This means a real shadow-mode validation run cannot start from this machine until those values are provided.

## Immediate Next Actions

1. Provide live environment values for Prometheus, kubeconfig, deployment, and namespace.
2. Run the Prometheus and Kubernetes preflight commands above.
3. Start the controller in real shadow mode.
4. Observe controller logs and telemetry for one validation session.
5. Only after a stable shadow run should the project move to dry-run mode.
