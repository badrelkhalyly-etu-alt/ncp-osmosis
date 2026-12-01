# Reproducibility guide

All commands run from the root of the cloned repository (§1). All results are **exploratory**.

Re-running a study overwrites its result files in `results/<study>/`. To compare a re-run with the archived results, run it on a copy of the repository.

## 1. Obtain the repository
Clone the repository and work from its root directory:
```bash
git clone https://github.com/badrelkhalyly-etu-alt/ncp-osmosis.git
cd ncp-osmosis
git checkout v1.0.0        # optional: the archived release described in the article
```
- **Requirements:** Git and Python 3.12 or later; Docker is needed only for the tests and the Kubernetes validation (§5–§6).
- **Without Git:** download the ZIP archive from the GitHub page (*Code → Download ZIP*) and extract it.
- **Google Colab:** the notebooks in `notebooks/` clone the repository automatically in their first cell (links in `README.md`).
- **Not in the repository:** the prediction files of the physical prediction benchmark (344 MB) and the digital-twin checkpoints exceed the repository size limits; they are available from the corresponding author on reasonable request (§7). All archived results needed to verify the reported numbers and figures are in the repository.

## 2. Environment
| Purpose | Specification |
|---|---|
| Regenerating the reported numbers and figures | `requirements/colab.txt`: numpy 2.4.3, scipy 1.17.1, matplotlib 3.10.8 |
| Full environment used for the archived results (Windows 11, CPU only, Python 3.14.10) | `requirements/environment_2026-11-30.txt` (adds torch 2.11.0, pandas, pyarrow, paho-mqtt, scikit-learn, simpy, pytest) |
| External tools | Docker 29.9.3, Eclipse Mosquitto 2.0.20 (container image), Kubernetes v1.36.1 via kind (Docker Desktop), containerd 2.3.1 |

`ncp_paths.py` makes all packages importable from a fresh clone; `pip install -e .` is an alternative.

## 3. Verify the reported numbers and figures (no experiment is run)
```bash
python -m pip install -r requirements/colab.txt
python scripts/reproduce_and_compare.py
```
The script:
- re-computes 81 numbers reported in the article from the archived results (`scripts/verify_claims.py` → `results/claim_verification.{json,txt}`);
- regenerates all data figures (`scripts/make_figures.py` → `figures/`);
- compares both with the committed versions.

**Criterion:** identical claims and identical plotted data (`figures/figure_data.json`, relative tolerance 1e-9). Figure PDFs may differ byte-wise between platforms because of the FreeType build; raster differences are reported.

**Verified environments:**
- Windows reference workstation;
- a fresh clone in a Linux container (Python 3.12) — `results/reproduction/`.

**Not verified:** Google Colab. The same check runs in `notebooks/Scientific_Figures.ipynb` and in the CI workflow (`.github/workflows/reproduce.yml`); neither has been run on Colab or GitHub yet.

## 4. Re-running the studies
| Study | Commands | Results | Approx. time |
|---|---|---|---|
| Dataset generation and validation (576 trajectories) | `python scripts/generate_datasets.py`; `python scripts/validate_datasets.py --profile full` | `datasets/generated/` (not in git; verified by hashes); `results/dataset_validation/` | ~1 h |
| Physical simulation validation | `python scripts/validate_physics.py` | `results/physics_validation/` | minutes |
| Physical prediction benchmark (11 predictors, 32 cells) | `python experiments/prediction_benchmark/run_benchmark.py --profile full`; `python experiments/prediction_benchmark/decision_benchmark.py --rule v1` (and `--rule v2`); `python experiments/prediction_benchmark/summarize.py` | `results/prediction_benchmark/` | ~1.7 h (8 processes) |
| Conformal coverage assessment | `python experiments/prediction_benchmark/coverage_audit.py` | `results/risk_aware_placement/coverage_audit.*` | minutes |
| Risk-aware placement evaluation (static instances) | `python experiments/placement_evaluation/static_instances.py` | `results/risk_aware_placement/static/` | ~1 min |
| Distributed coordination evaluation (multi-epoch reservation) | `python experiments/coordination_evaluation/multi_epoch_reservation.py` | `results/risk_aware_placement/dynamic/` | ~11 min |
| Digital-twin predictors | `python scripts/train_dt_predictors.py --regime B` | `digital_twins/models/dt/` (checkpoints not in git; manifest with SHA-256) | minutes |
| Closed-loop evaluation (105 runs) | `python experiments/closed_loop_evaluation/run_closed_loop.py --duration 600`; `python experiments/closed_loop_evaluation/summarize.py` | `results/closed_loop_evaluation/` | hours |
| Mechanism-level analysis | `python experiments/closed_loop_evaluation/mechanism_shadow_runs.py`; `python experiments/closed_loop_evaluation/mechanism_existing_traces.py`; `python experiments/closed_loop_evaluation/mechanism_analysis.py` | `results/mechanism_analysis/` | hours |
| Kubernetes deployment validation | see §5 | `results/kubernetes_validation/` | ~30 min |
| Local versus remote control evaluation (720 runs) | `python experiments/control_evaluation/tune.py`; `python experiments/control_evaluation/pilot.py`; `python experiments/control_evaluation/analyze.py` | `results/control_evaluation/` | ~2.1 h (3 workers) |
| Timing-model assessment (read-only re-analysis) | `python experiments/timing_replication/timing_model_assessment.py` | `results/control_evaluation/timing_audit.*` | seconds |
| Timing replication (protocol in `docs/timing_replication_protocol.pdf`) | `python experiments/timing_replication/harness_validation.py`; `python experiments/timing_replication/run_replication.py`; `python experiments/timing_replication/analyze.py` | `results/timing_replication/` | ~50 min (4 workers; calibration on 1 worker) |

Protocols and assessments:
- `docs/control_evaluation_protocol.pdf`: the pre-specified protocol and its two amendments.
- `docs/timing_model_assessment.pdf`: the methodological audit that invalidated one pilot comparison.
- `docs/timing_replication_protocol.pdf` and `docs/timing_replication_report.pdf`.

## 5. Kubernetes deployment validation
**Cluster:**
- Docker Desktop with Kubernetes enabled (kind provisioning), 1 control plane and 7 workers.
- Label the tiers:
  ```bash
  kubectl label node desktop-worker desktop-worker2 desktop-worker3 ncp/tier=edge
  kubectl label node desktop-worker4 desktop-worker5 ncp/tier=fog
  ```

**Image and run:**
```bash
docker build -t ncp-osmosis/node-agent:0.2 -f docker/agents/Dockerfile .
bash experiments/kubernetes_validation/load_image.sh       # imports the image into each kind node (no registry)
kubectl apply -f kubernetes/ncp-osmosis.yaml
python experiments/kubernetes_validation/run_measurements.py
```

**Notes:**
- Inter-tier latency is injected, and tiers are logical (node labels on one workstation).
- In Git Bash, prefix `kubectl exec` commands with `MSYS_NO_PATHCONV=1`.
- Clean up with `kubectl delete ns ncp-osmosis` and `kubectl label node <n> ncp/tier-`.

## 6. Tests
```bash
docker compose up -d        # Mosquitto on 127.0.0.1:18830 (override with NCP_MQTT_PORT)
python -m pytest tests -q
```
- **Opt-in test:** the broker-restart test requires `NCP_ALLOW_BROKER_RESTART=1`.
- **Container test (`tests/test_containers.py`):** needs the Docker Compose node containers.
  - It failed intermittently under heavy host load in the past, but passed 5/5 in isolation and within the full suite (163 passed, 1 skipped).
  - **Plausible causes:** a single-sample latency assertion with a 100 ms margin (observed margins down to 104 ms), and no clean-up of ledger holdings when the test fails.

## 7. Known limitations and missing artefacts
- **Emulation:** plants are software-emulated; network delay and loss are simulated or injected; the Kubernetes tiers are logical, on one workstation.
- **Assumed timing:** the edge computation slowdown `sigma_edge` is an **assumption**, not a measurement on embedded hardware.
- **Timing models:** the local-versus-remote control pilot used a load-sensitive timing model; its comparison against the local MPC is invalid and is superseded by the timing replication (`docs/timing_model_assessment.pdf`). The replication uses a deterministic 95th-percentile timing model, which does not represent the full distribution of execution-time variability. Its sensitivity analysis B was calibrated on a host loaded by an unrelated workload.
- **Hybrid controller:** C06 was not validated before the pilot and performed poorly. This is an implementation limitation, not evidence against hybrid architectures.
- **Missing weights:** the model weights of the physical prediction benchmark were **not preserved**. Its predictions (344 MB, SHA-256 in `results/prediction_benchmark/full/predictions_SHA256SUMS.txt`) and the digital-twin checkpoints are not in git; they are available from the corresponding author on reasonable request.
- **Non-determinism:** CPU training of neural predictors is not bit-reproducible (a 1.6 % RMSE difference was observed on retraining). On Windows, `time.process_time()` has a 15.6 ms resolution.

## 8. Archived evidence and identifiers
- **Raw results and execution logs** under `results/` are byte-identical copies of the original records; only directory and file names were made descriptive. Some original logs contain the internal study codes used during development, of the form `GATE n`, and identifiers such as `v1`, `v2`. They are left unchanged to preserve the evidence.
- **Invalid or superseded attempts** are kept and labelled, for example:
  - `results/closed_loop_evaluation_superseded_run/`;
  - `results/mechanism_analysis/invalid_object_order/`;
  - `results/kubernetes_validation/*attempt*`.
- **Execution dates:** all experiments were executed in November 2026; each result directory keeps its original time stamps and logs. The timing-replication protocol and code were committed to the original repository before execution.
