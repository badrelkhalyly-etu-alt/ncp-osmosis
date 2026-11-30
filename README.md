# NCP-Osmosis: a reproducible testbed for evaluating predictive osmotic computing in cyber-physical IoT systems

NCP-Osmosis is an experimental research framework for evaluating whether **predictive osmotic computing** pays off in cyber-physical IoT systems. Predictive osmotic computing means forecast-driven placement and relocation of microservices across physical edge, virtual edge and virtual fog tiers.

It accompanies the article *When Does Osmotic Computing Pay Off? A Reproducible Evaluation of Predictive Offloading, Game-Theoretic Coordination, and Digital Twin Orchestration in Cyber-Physical IoT Systems*, currently in preparation for the *Journal of Grid Computing*.

The framework combines:
- software-emulated physical processes with a non-migratable local safety layer;
- digital twins with predictor-agnostic forecasting;
- forecast-driven admissibility;
- a risk-aware potential game with coordinated exchanges;
- consensus-based reservation;
- MQTT messaging;
- Kubernetes deployment;
- a local-versus-remote control study.

Every mechanism is evaluated against strong, simple baselines. All results are **exploratory**. Positive, negative, inconclusive and conditional findings are reported, together with methodological corrections and superseded runs.

## Main findings (bounded to the evaluated systems and conditions)
- **Prediction.** Under fixed training budgets, physics-informed neural predictors had higher error than recurrent and feed-forward networks in all 32 benchmark cells.
- **Placement.** Coordinated exchanges closed most of the optimality gap on synthetic instances but produced no closed-loop difference. Under contention, priority re-allocation served critical services faster.
- **Reservation.** Predictive reservation performed like static slack. Consensus added communication overhead without measurable benefit.
- **Kubernetes** (single-host kind cluster). A planned relocation interrupted remote control for a median of 3.78 s. After deletion of the owner pod, a hot standby restored control in 1.64 s, against 3.65 s with rescheduling.
- **Control, slow loop.** On an HVAC loop, remote model predictive control gave no benefit over a local MPC.
- **Control, fast loop.** On a tank loop, a corrective timing replication found a 15.6 % reduction in tracking error relative to a local MPC (95 % CI 11.7–19.5 %), below the pre-specified 20 % threshold. A 40.5 % reduction appeared only in a sensitivity analysis in which a calibration taken on a loaded host limited the local controller to a five-step horizon. The edge slowdown factor is an assumption, not a hardware measurement.

## Repository structure
| Path | Content |
|---|---|
| `simulators/physical_world` | Physical-process emulators (water tank, HVAC zone, DC motor, thermal process), sensors, dataset generator |
| `simulators/physical_edge` | Physical Edge: local controllers, non-migratable safety filter, fencing |
| `simulators/virtual_edge_fog` | Virtual edge and fog nodes (one package, parameterised by tier) |
| `digital_twins` | Digital-twin engine and trained digital-twin model manifest |
| `prediction` | Predictors P01–P11 (persistence, ridge, MLP, GRU, filters, grey box, ODE, PINN, PINN ensemble, oracle), conformal calibration |
| `placement` | Admissibility rules and predictive reservation |
| `game_theory` | Risk-aware potential game, coordinated exchanges, transactions, baselines |
| `consensus` | Metropolis average consensus |
| `control` | PI, Kalman filters, tank and HVAC MPC, edge-semantics and timing harnesses |
| `communication` | MQTT transport and message envelope |
| `orchestration` | Multi-agent protocols (resource agents, two-phase commit, distributed game), closed-loop orchestrator, container services |
| `experiments/<study>` | Experiment and analysis scripts per study |
| `results/<study>` | Archived results, execution logs, superseded and invalid attempts |
| `figures` | Data figures generated from archived results, with plotted data (`figure_data.json`) and input hashes |
| `notebooks` | Eight analysis notebooks (Colab-ready) |
| `proofs` | Formal placement model, proofs, formalization audit (PDF) |
| `docs` | Architecture, MQTT topics, control-evaluation protocol, timing-model assessment, timing-replication protocol and report (PDF) |
| `datasets` | Dataset card (PDF) and data dictionary; data are regenerated deterministically |
| `docker`, `kubernetes` | Container image and Kubernetes manifests |
| `tests` | Unit, integration and real-broker tests |
| `scripts` | Dataset generation, claim verification, figure generation, reproduction check |

## Quick start
```bash
python -m pip install -r requirements/colab.txt   # pinned analysis environment
python scripts/reproduce_and_compare.py           # regenerate all verified numbers and figures, compare with committed
```
For the full environment, the experiment commands, the Kubernetes set-up and the known limitations, see [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

Notebooks (open in Google Colab and set `REPO_URL` in the first cell; not yet executed on Colab):
- `Physical_Process_Simulation`
- `Physical_Prediction_Benchmark`
- `Game_Theoretic_Placement`
- `Distributed_Coordination`
- `Closed_Loop_Evaluation`
- `Local_Remote_Control_Comparison`
- `Statistical_Analysis`
- `Scientific_Figures`

## Provenance
This repository is a curated publication release derived from the private research repository in which the work was developed.
- The original development history, including time-stamped protocol registrations and the original execution environment, is preserved in a private archive.
- Raw results and execution logs are included **verbatim**.
- Derived analysis summaries are regenerated by the scripts in this repository and are numerically identical to the original outputs.

## Licence and citation
Code: Apache-2.0 (`LICENSE`). Please cite the article once published and the archived software release (see `CITATION.cff`).
