# Chemical Plant Digital Twin (Column 4 / TEP / TUM Validation)

A commissioning-ready Industrial IoT (IIoT) + Machine Learning digital twin architecture designed for a chemical distillation column (**Columna 4**, currently shut down), bench-tested with ESP32 industrial sensors and evaluated offline across **three clearly separated validation tiers**.

> **Safety & Scope Notice:** All controller outputs are strictly **advisory** and gated by hard process/sensor safety interlocks. Because Columna 4 is currently closed, **no live plant deployment has occurred yet** — see the Validation Scope Matrix below for exactly what each experiment validates and does *not* validate.


## Project photos and operator interface

| Distillation plant | Sensor electronics assembly |
| :---: | :---: |
| <img src="assets/plant-overview.jpg" alt="Elevated view of the plant and distillation equipment" width="420"> | <img src="assets/esp32-assembly.jpg" alt="Soldering electronics for the distillation plant project" width="420"> |

![Columna 4 operator dashboard showing the distillation process and instrumentation](assets/hmi-screenshot.jpg)

*Columna 4 operator interface. The screenshot shows the dashboard layout during development.*

---

## Validation Scope Matrix (What Each Tier Does & Does Not Prove)

| Tier / Artifact | Data Source | What It Validates | What It Does **NOT** Validate |
| :--- | :--- | :--- | :--- |
| **Benchtop ESP32 Hardware** ([`esp32 code/`](esp32%20code/)) | 346 real benchtop packets in `planta_destilacion.db` (`JSN-SR04T`, `YF-B10-S`) + 4 `.ino` sketches | ESP32 WiFi/MQTT firmware, SQLite historian, empirical ultrasonic `0.0` echo dropouts | Live hot-column sensor calibration, long-term plant EMI/fouling, or closed-loop operation |
| **Columna 4 MESH Simulator** ([`columna4_mesh.py`](src/digital_twin/columna4_mesh.py)) | Synthetic 12-stage ODE calibrated to [`Columna 4.pdf`](Columna%204.pdf) | Soft-sensor software pipeline, ISA-101 HMI integration, and **Sim-to-Sim plant-model-mismatch** adaptation | Real Columna 4 plant accuracy (requires live Day-1 plant & lab-assay data once reopened) |
| **TEP Simulation Benchmark** ([`stripper_data.csv`](TEP/stripper_data.csv), [`stripper_faulty_test.csv`](TEP/stripper_faulty_test.csv)) | Standard chemical-engineering simulation (75 fault-free + 200 faulty runs) | 10-step conformal interval calibration, receding-horizon MPC rollout, stripper-only EWMA/CUSUM detection | Real physical sensor noise, real plant dynamics, or Columna 4 chemistry |
| **Real Physical Plant Data (TUM)** (Zenodo `10.5281/zenodo.17628963`) | 100% real experimental continuous distillation column (sensors + lab GC) | Offline forecasting, CQR coverage, unsupervised anomaly limits, and PINN vs. Black-Box generalization on real plant physics | Your ESP32 hardware nodes, MQTT ingestion, or live HMI in an operating plant |

---

## Engineering Implementation Tracker

| Subsystem | Description | Status | Module / Artifact |
| :--- | :--- | :--- | :--- |
| **1. ESP32 Firmware & Hygiene** | 4 ESP32 nodes (`PT100/MAX31865`, `ADS1115`, `JSN-SR04T`, `YF-B10-S`), scrubbed credentials (`secrets.h.example`), unified `column4/*` MQTT schema | Done | [`esp32 code/`](esp32%20code/) |
| **2. TEP 1-Step Ablation (GRU vs. PI-GRU)** | Leakage-free run-level split (`Persistence` vs. `Lagged Ridge` vs. `GRU` vs. `PI-GRU`) on clean & noisy streams | Done | [`artifacts/metadata.json`](artifacts/metadata.json) |
| **3. TEP 10-Step Quantile GRU + CQR** | Conditional Seq2Seq Quantile GRU (`t+1..t+10`, 30 min) with non-crossing `[q10, q50, q90]` & Split-Conformal 80% calibration | Done | [`src/digital_twin/models.py`](src/digital_twin/models.py), [`artifacts/multistep_metadata.json`](artifacts/multistep_metadata.json) |
| **4. TEP 20-Mode Fault Detection** | Online **EWMA + Two-Sided CUSUM** on standardized GRU residuals across all 20 TEP fault modes | Done | [`src/digital_twin/fault_detection.py`](src/digital_twin/fault_detection.py), [`artifacts/fault_benchmark.json`](artifacts/fault_benchmark.json) |
| **5. Receding-Horizon MPC Advisor** | Differentiable 3-block neural MPC (`H=10`) minimizing setpoint error + CQR band-breach risk + valve slew under hard interlocks | Done | [`src/digital_twin/mpc.py`](src/digital_twin/mpc.py) |
| **6. IIoT Signal Conditioning & Noise Bench** | MAD outlier rejection, `0.0` ultrasonic dropout filter, slew limiter, 1D Kalman filters, per-node watchdogs | Done | [`src/digital_twin/signal_processing.py`](src/digital_twin/signal_processing.py), [`artifacts/noise_benchmark.json`](artifacts/noise_benchmark.json) |
| **7. Columna 4 MESH Engine & Soft-Sensor** | Dynamic MeOH/Water ODE (`Columna 4.pdf`) + multi-task soft-sensor (`x_D`, `x_B`, 10-zone `T(z)`) + Sim-to-Sim fouling adaptation | Done | [`src/digital_twin/columna4_mesh.py`](src/digital_twin/columna4_mesh.py), [`soft_sensor.py`](src/digital_twin/soft_sensor.py), [`commissioning.py`](src/digital_twin/commissioning.py) |
| **8. Real Physical Plant Validation (TUM)** | Offline OP-invariant forecasting, anomaly detection, and Black-Box vs. MESH-PINN ablation on real TUM data | Done | [`src/digital_twin/tum_benchmark.py`](src/digital_twin/tum_benchmark.py), [`tum_mesh_pinn.py`](src/digital_twin/tum_mesh_pinn.py) |
| **9. Operator HMIs (ISA-101 Web + SSH TUI)** | Light-theme ANSI/ISA-101 High-Performance Web HMI (`Column 1–7`, monochrome PFD, analog bars) + lightweight Textual SSH TUI | Done | [`src/digital_twin/web_hmi.py`](src/digital_twin/web_hmi.py), [`tui.py`](src/digital_twin/tui.py) |

---

## Verified Experimental Results (Exact Artifact Metrics)

### Summary of Physics-Informed ML Findings (Honest Ablation Across All 3 Tiers)
Physics-informed constraints are **not** a universal win across tasks:
* **Where PINN / physics priors helped:** Enforcing structural axial monotonicity + smooth thermal diffusion cut unseen operating-point internal temperature error on **real TUM plant data** by **25.5%** (`8.831 °C → 6.577 °C` RMSE). Pretraining on Columna 4's MESH ODE before few-shot adaptation cut **Sim-to-Sim fouled-plant** error by **95.2%–97.8%** vs. training from scratch on 3h of data.
* **Where PINN did NOT help:** Adding a reduced linear energy penalty on TEP gave no gain over plain GRU (`0.03176 °C` vs. `0.03135 °C`). On real TUM lab GC n-Butanol purity, forcing exact equilibrium NRTL bubble-point VLE made predictions 35× more thermodynamically consistent (`0.1087 → 0.0031` residual) but **slightly worsened raw GC MAE** (`4.385 → 4.651 wt%`) because real packed beds operate away from ideal equilibrium near the n-Butanol/Water heteroazeotrope.

---

### 1. TEP Multi-Step Forecasting & Conformal Calibration ([`multistep_metadata.json`](artifacts/multistep_metadata.json))
Evaluated on **75 held-out independent 25-hour TEP runs** (35,325 windows, lookback = 20 samples / 60 min):

| Model | `t+1` (3m) RMSE | `t+5` (15m) RMSE | `t+10` (30m) RMSE | Avg All RMSE |
| :--- | ---: | ---: | ---: | ---: |
| Persistence | 0.04952 °C | 0.13746 °C | 0.21804 °C | 0.15050 °C |
| Lagged Ridge | 0.03055 °C | 0.05439 °C | 0.06950 °C | 0.05638 °C |
| **Seq2Seq Quantile GRU (q50)** | **0.03104 °C** | **0.05464 °C** | **0.06936 °C** | **0.05651 °C** |
| Seq2Seq QGRU (Open-Loop, Held Valves) | 0.03213 °C | 0.08686 °C | 0.17557 °C | 0.10996 °C |

* **80% Split-Conformal Coverage (Held-Out Test):** `79.79%` (`t+1`, width `0.080 °C`), `79.61%` (`t+5`, width `0.139 °C`), `79.92%` (`t+10`, width `0.178 °C`), **`79.83%` overall**.
* *(1-step ablation in [`artifacts/metadata.json`](artifacts/metadata.json): Plain GRU `0.03135 °C` vs. PI-GRU `0.03176 °C` clean; under `+0.15 °C` Gaussian noise, Plain GRU `0.15514 °C` beat Lagged Ridge `0.17509 °C` and PI-GRU `0.16027 °C`.)*

### 2. TEP 20-Mode Fault Detection — Stripper Sensors Only ([`fault_benchmark.json`](artifacts/fault_benchmark.json))
Calibrated strictly on fault-free validation residuals (`σ = 0.031 °C`), evaluated on **200 faulty runs** (20 fault modes × 10 runs, fault onset at sample 160):
* **Aggregate Across All 20 Fault Modes:** **Mean FDR = `64.69%`** | **Pre-Onset Mean FAR = `0.36%`** | **Mean Detection Delay (detected runs) = `293.3 min`**.
* **Breakdown by Physical Observability:**
  * **11 Stripper-Observable Faults (`>90%` FDR):** `IDV_07` (`100.0%`, 3.0 min), `IDV_01` (`99.4%`, 17.1 min), `IDV_12` (`99.4%`, 18.0 min), `IDV_16` (`98.4%`), `IDV_10` (`97.4%`), `IDV_06` (`96.5%`), `IDV_18` (`94.1%`), `IDV_13` (`93.4%`), `IDV_05` (`93.0%`, 6.0 min), `IDV_02` (`90.9%`), `IDV_08` (`96.3%`); plus `IDV_20` (`89.4%`).
  * **5 Unobservable / Upstream Reactor-Only Faults (`<2%` FDR):** `IDV_03` (`0.2%`), `IDV_04` (`0.2%`), `IDV_09` (`0.2%`), `IDV_14` (`0.1%`), `IDV_15` (`1.1%`) — expected when monitoring stripper-only sensors without reactor instrumentation.

### 3. Simulated ESP32 Hardware Noise & Kalman+MAD Conditioning ([`noise_benchmark.json`](artifacts/noise_benchmark.json))
Injected datasheet + empirical `planta_destilacion.db` noise (including 12% JSN-SR04T `0.0` ultrasonic echo dropouts) onto 20 held-out TEP runs:

| Telemetry Stream | `t+1` RMSE (°C) | `t+10` RMSE (°C) | Fault-Free FAR |
| :--- | ---: | ---: | ---: |
| Clean TEP Reference | 0.03099 | 0.06793 | 0.21% |
| Raw Noisy ESP32 Stream | 0.14407 | 0.09827 | 96.30% |
| **Kalman + MAD Conditioned Stream** | **0.07924 (-45%)** | **0.08038** | **18.10% (-81%)** |

### 4. Columna 4 MESH Calibration & Sim-to-Sim Plant-Model Mismatch ([`commissioning_benchmark.json`](artifacts/commissioning_benchmark.json))
Calibrated to [`Columna 4.pdf`](Columna%204.pdf) Page 2 (`0.508 m × 16.76 m`, `1.35 psig`, `1,587.5 kg/hr` 30/70 MeOH/Water): `D = 577.0 kg/hr` (PDF: `569.7`), `x_D = 80.8 wt%` (PDF: `80.0%`), `x_B = 1.0 wt%` (PDF: `2.0%`).

**Sim-to-Sim Plant-Model Mismatch Benchmark** (perturbed MESH ODE with 18% packing fouling, 28 kW ambient heat loss, higher ΔP, and injected ESP32 noise/dropouts — *synthetic surrogate, not live plant data*; 3h adaptation window → 7 unseen shifts):

| Strategy | Unmeasured `x_D` MAE (wt%) | Unmeasured `x_B` MAE (wt%) | 10-Zone Axial `T(z)` RMSE (°C) |
| :--- | ---: | ---: | ---: |
| From-Scratch GRU (3h fouled-sim data only) | 8.0190 | 8.1889 | 2.0391 |
| Zero-Shot MESH-PINN (blueprint ODE only) | 1.2294 | 0.5688 | 1.1970 |
| **Adapted MESH-PINN (MESH Pretrain + 3h)** | **0.3824 (-95.2%)** | **0.1776 (-97.8%)** | **0.5553 (-72.8%)** |

### 5. Real Physical Plant Validation — TUM Continuous Distillation ([`tum_real_plant_benchmark.json`](artifacts/tum_real_plant_benchmark.json), [`tum_mesh_pinn_ablation.json`](artifacts/tum_mesh_pinn_ablation.json))
Offline validation on **100% real experimental continuous distillation data** (TUM Campus Straubing, Zenodo `10.5281/zenodo.17628963`):

| Real Plant Scenario | Persist `t+10` | Ridge `t+10` | **QGRU `t+10`** | 80% CQR Cov | Pooled Anomaly ROC-AUC / F1 / FAR | Per-Run Observable AUC Range |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **Scenario A (Water, 61k rows)** | 0.773 °C | 0.718 °C | **0.687 °C** | 87.1% | **AUC 0.456** · F1 0.339 · FAR 11.9% | `0.81–0.94` (`OP001`, `003`, `007/1`) |
| **Scenario B (n-Butanol/Water)** | 3.298 °C | 5.475 °C | **3.313 °C** | 90.1% | **AUC 0.583** · F1 0.141 · FAR 4.0% | `0.75–0.81` (`OP002`, `004`, `005`) |

*Why pooled AUC is much lower than per-run thermal/hydraulic AUC:* TUM's `Label (common/all)` includes silent discrete valve/controller faults (`OP004`, `005`, `006` in Scenario A) that produce minimal signature in continuous T/P/flow residuals alone—showing that production plant monitoring needs PLC discrete valve-status tags alongside continuous sensors.

**Unseen Operating-Point MESH-PINN Ablation on Real TUM Scenario B (`OP001, 006, 007` → unseen `OP002..005`):**
* **Internal Axial Temperatures (`T210..T202`):** Low-data 15%: Black-Box `7.932 °C` → **MESH-PINN `7.190 °C` (-9.4%)**; Full-data 100%: Black-Box `8.831 °C` → **MESH-PINN `6.577 °C` (-25.5%)**.
* **Real Lab GC n-Butanol Purity (5-seed avg):** Black-Box **`4.385 wt%` MAE** (VLE resid `0.1087`) vs. NRTL MESH-PINN `4.651 wt%` MAE (VLE resid `0.0031`, 35× lower).

---

## Data Reproduction (Not Committed to Git)

Large raw and generated datasets (`data/`, `TEP/TEP data/*.RData`, `TEP/stripper_faulty_test.csv`, and `*.pt` checkpoints) are excluded via [`.gitignore`](.gitignore):
* **Columna 4 MESH shifts (`data/columna4/`)**: regenerated automatically by `python scripts/run_columna4_pipeline.py`.
* **TEP faulty test set (`TEP/stripper_faulty_test.csv`)**: extracted from the standard Rieth et al. (2017) `TEP_Faulty_Testing.RData` via `python scripts/extract_tep_faulty.py`.
* **TUM Real Continuous Distillation dataset (`data/tum_distillation/`)**: download `ContinuousDistillationData.zip` from Zenodo (`https://doi.org/10.5281/zenodo.17628963`) and extract into `data/tum_distillation/`.

---

## Commands

```bash
# 1. Run Columna 4 MESH physics generation + Soft-Sensor ablation + Sim-to-Sim commissioning
python scripts/run_columna4_pipeline.py

# 2. Validate offline models on REAL physical TUM Continuous Distillation Plant data
python scripts/run_tum_benchmark.py

# 3. Train 10-step Seq2Seq Quantile GRU + CQR calibration on TEP benchmark
python scripts/run_train.py

# 4. Extract & benchmark all 20 TEP fault modes (EWMA + CUSUM)
python scripts/extract_tep_faulty.py
python scripts/run_fault_benchmark.py

# 5. Benchmark ESP32 hardware noise & Kalman+MAD conditioning
python scripts/run_noise_benchmark.py

# 6. Launch ANSI/ISA-101 Web HMI & Validation Explorer (http://127.0.0.1:8050)
python scripts/run_hmi.py

# 7. Launch lightweight SSH/Edge Textual Operator Console or standalone MQTT historian
python scripts/run_tui.py --mode replay
python scripts/run_historian.py --broker localhost --port 1883
```

See [`papers/references.md`](papers/references.md) for the academic literature motivating the distillation modeling and control architecture.
