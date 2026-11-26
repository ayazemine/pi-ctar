# PI-CTAR: Carbon- and Thermal-Aware Routing of DNN Inference

Official data, simulation archive, and code repository for the manuscript:

> **Emine Ayaz**, *"Carbon- and thermal-aware routing of DNN inference between a thermally constrained edge server and the cloud with a robust control barrier function"*, submitted to *Sustainable Computing: Informatics and Systems* (Elsevier).

- **Repository URL:** [https://github.com/ayazemine/pi-ctar](https://github.com/ayazemine/pi-ctar)
- **Author:** Emine Ayaz (Department of Computer Engineering, Bitlis Eren University, Bitlis, Türkiye — `ecengil@beu.edu.tr`, ORCID: `0000-0003-4313-8694`)

---

## Repository Structure

This repository is organised into three self-contained top-level directories:

- **[`dataset/`](./dataset/README.md)** — All empirical hardware measurements (1 Hz RTX 3090 calibration and OOD validation telemetry), calibrated model profiles, processed hourly carbon-intensity and request-arrival traces, pre-registered tuned parameters, and summary result tables obtained in this study.
- **[`simulation/`](./simulation/README.md)** — Compressed raw per-run simulation JSON payloads (`.tar.xz` archives, ~96.7 MB total, compressing ~1.88 GB of raw 1-minute time-series trajectories and per-run outputs across all 4,240 pre-registered hold-out runs).
- **[`code/`](./code/README.md)** — Complete Python implementation of the **PI-CTAR** router, two-node grey-box thermal calibration, robust discrete-time Control Barrier Function (CBF) safety filter, ten baselines, offline MILP/LP Oracles, multi-GPU fault-tolerant orchestrator, and statistical export scripts.
- **[`PREREGISTRATION.md`](./PREREGISTRATION.md)** — Pre-registered evaluation protocol and SHA-256 digests frozen prior to running the hold-out confirmatory experiments (days 5–7).

---

## Quick Links

1. **Empirical Telemetry & Summary Tables:** see [`dataset/README.md`](./dataset/README.md)
2. **Compressed Raw Simulation Archives:** see [`simulation/README.md`](./simulation/README.md)
3. **Code Architecture & Reproduction Guide:** see [`code/README.md`](./code/README.md)
