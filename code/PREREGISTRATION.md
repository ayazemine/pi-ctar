# Pre-registration of the confirmatory evaluation (hold-out days 5–7)

Written on 2026-11-25, **before** any simulation on the hold-out days was run. All definitions below are
frozen. The SHA-256 digests at the end pin the exact configuration, method code, evaluation code and tuned
parameters. Any later change must be reported as a deviation.

## Why a hold-out set
Days 1–3 were used to evaluate a first full run. After that run, the evaluation protocol was revised:
- a stricter safety definition,
- a third scenario for the carbon-noise test,
- a robustness-matched Oracle reference.

Days 1–3 are therefore **development data** (archived in `runs_archive/full_dev_days1-3_2026-11-25`). They are
not used for any confirmatory claim. Days 5–7 have never been used for anything.

## Data splits (day indices from 2024-01-01 UTC; pairwise disjoint, checked at start-up)
| split | days | use |
|---|---|---|
| tune | 4 | random-search tuning of every tunable method, same budget (12 configurations), ID regime |
| development | 0–3 | method development (no claims) |
| **hold-out** | **5, 6, 7** | **this confirmatory evaluation** |

## Method (frozen)
The proposed controller is `PICTAR` (printed as "PI-CTAR"). It combines:
- a calibrated grey-box RC thermal model with a junction offset,
- a robust discrete CBF with margin δ = 5.25 K (calibrated on real RTX 3090 telemetry),
- Lyapunov drift-plus-penalty routing with early exits,
- fixed parameters tuned on day 4 (no online outer optimisation).

No change was made to the method after the development run.

## Matrix
- **Scenarios:**
  - edgeTR_cloudFR
  - edgeFR_cloudTR
  - edgeTR_cloudDE (new: comparable grids)
- **Workloads:** ResNet-50/ImageNet and BERT/SST-2.
- **Regimes:**
  - ID
  - OOD (+10 K ambient, cooling failure)
- **Seeds:** 100–109.
- **Baselines:** LocalOnly, CloudOnly, FLOP-Static, Latency-Greedy, Carbon-Only, Plain-MLP, MPC, PPO, Clover-like and
  GreenScale-like.
- **References:**
  - Offline Oracle (LP relaxation, future knowledge).
  - Offline Oracle with the die limit T_crit − δ ("robust Oracle"). It decomposes the gap into the price of
    robustness and online suboptimality.
- **Ablations:** without CBF, with outer DE, without early exit.
- **Carbon-noise test:**
  - σ ∈ {0.05, 0.15, 0.25} on the real-time and forecast carbon signal.
  - Scenarios: edgeTR_cloudDE (informative: carbon order flips) and edgeFR_cloudTR (control: never flips).
  - Workload and regime: ResNet, ID.
  - Methods: proposed, Carbon-Only, FLOP-Static, MPC, Clover-like.

## Metrics (as computed by `simulate.py`)
- **Primary:** net gCO₂ per request. It includes cloud PUE 1.15, marginal network energy 1e-4 kWh/GB and controller
  energy.
- **Safety:** fraction of controller steps with die temperature T > T_crit = 80 °C.
- **QoS:**
  - SLA violation rate (200 ms), target ≤ 5 %;
  - accuracy loss, constraint ≤ 2 pp;
  - decision time.

## Pre-registered analyses
1. **Main claim.** Compare the proposed method with the lowest-carbon *safe* baseline. A baseline is safe if its
   T > T_crit time is ≤ 0.1 % and its SLA violation is ≤ 5 %. The comparison is made per
   (scenario, workload, regime), with paired seeds, a two-sided Wilcoxon signed-rank test, Holm correction and
   Cliff's δ.
2. **Threshold robustness.** The same comparison for safety thresholds 0 %, 0.1 %, 1 % and 5 %
   (`table_safety_thresholds.tex`). All four columns are reported. A claim is called *threshold-robust* only if it
   holds in every column.
3. **Safety.** The proposed method's T > T_crit time per cell, reported for every cell.
4. **Gap decomposition.** Oracle → robust Oracle (price of robustness) and robust Oracle → proposed (online
   suboptimality).
5. **Noise.** Carbon versus σ per method, on edgeTR_cloudDE and on edgeFR_cloudTR.
6. **Sensitivity (secondary).** Attributional network energy 3e-3 kWh/GB (`configs/sens_network_attributional.yaml`),
   on the same hold-out days.

All results are reported, whatever their sign. Cells where the proposed method loses are reported as losses.

## Frozen artefacts (SHA-256)
<!-- filled in by tools/prereg_hash.py immediately before the hold-out run is started -->
Frozen at 2026-11-25 12:15:41 (local time).

| file | sha256 |
|---|---|
| `configs/experiments.yaml` | `6c5bb1b8b1acb4c0f6e1bb7d9077a169ad8251d1f319493738653a954afcb33d` |
| `configs/sens_network_attributional.yaml` | `ae7134562549357982de96f6ef5a6a5163dc3d26f27ed39d5512bac821ce9ddd` |
| `configs/calibration.json` | `98c2faf4bee61bb8681ffd7ab5aff1ea938e8a268bdae32af47455c6da927168` |
| `configs/accuracy_profiles.json` | `023a7220f3d93b30086d84055c1386ea042455c819cfb39c4653a640fb2701e7` |
| `data/carbon_tr.csv` | `02b02d4fd84c78528e349a81e224847b06409af864a06ae83a8e41a7b998b455` |
| `data/carbon_fr.csv` | `169ca58e15b0b99f90e391281904cab32d1026e4a293d58f98b95d9993926981` |
| `data/carbon_de.csv` | `1135cf8377c21f0630e7b27c0ec528461df5ff7eb8699984e4f50f8a8be46cc6` |
| `data/workload_trace.csv` | `f875e6511c9a3250ffc49482ad80e79d67365f9e996f0b4dedf5ba1077dc601f` |
| `routers/pi_ctar.py` | `950e7d1bf2bef456fecc46c61b3daea09c3d3a6cc127ba4487f1daad3c9a6c33` |
| `routers/cbf_safety_filter.py` | `bb9299aaf1169329b8428a711bfb8e48a88c5b717808069375693674c7d5d758` |
| `routers/base.py` | `1f1a5c15e1ea76617aaa34eb0010281c325a45b4b28b84749b36e39322393447` |
| `env/thermal_rc.py` | `8af049b4cfbc541bf1989434b27461e7df3bcdd71e36a6d6ad42a4baacefd5ac` |
| `env/workload_carbon.py` | `80f304090e8a200cb8ecb3315650fcb35b730c6709119d90ab6e0aedb94ea51e` |
| `env/factory.py` | `a0d2cd62d362ee71fd8b0da499bca4a3051effea623c7d19db471540317a8803` |
| `simulate.py` | `04d8628bd4d9e130aaaeeafe9e934c36b24a4cabb61d1e84764219f6315facd6` |
| `baselines/offline_oracle_milp.py` | `097f71ab9df032427ec5d0e878b23f1c0f5c6c8fa374cc5018b85730448a5ebc` |
| `analyze_and_export.py` | `f15ec2e856d65fdd733e094d819a9828a45c694315c42206660f1e44942dfbff` |
| `runs/artifacts/tuned/Clover__edgeFR_cloudTR__bert.json` | `a1c5aff712a9ed963cb2ddda0ddf119a8b269f705b0738da4b4ddca8fd3b0fda` |
| `runs/artifacts/tuned/Clover__edgeFR_cloudTR__resnet.json` | `275d8760441ab7edc75a060e250b942bfe5748ffad6dd86ac5643c63a0e1c0cd` |
| `runs/artifacts/tuned/Clover__edgeTR_cloudDE__bert.json` | `853550af5f351f565b8e3826057e9bfbb9be0a100562e9a944e8a8fa77ce841f` |
| `runs/artifacts/tuned/Clover__edgeTR_cloudDE__resnet.json` | `cce904165aa7465f8d764f5bc8e2fa6d16d6e27bbeb22256d283a97b3fad4485` |
| `runs/artifacts/tuned/Clover__edgeTR_cloudFR__bert.json` | `a714b234e053b8f10306b8009c538ff07132f6b2065a6c5e156e24435a341ccd` |
| `runs/artifacts/tuned/Clover__edgeTR_cloudFR__resnet.json` | `974b42b636bc7ec080c965f1f3bf971ab39bf33691ccc9a0d91b1c941b9ad1d5` |
| `runs/artifacts/tuned/GreenScale__edgeFR_cloudTR__bert.json` | `a6447fbb239a49f74a89b0f5912951e6f955d8ae6de4625025cbb08d8bea53ea` |
| `runs/artifacts/tuned/GreenScale__edgeFR_cloudTR__resnet.json` | `450ab6ab84ecb39eed55eb82017ab6872851c4e79d7692cb68ef7d6a40b42730` |
| `runs/artifacts/tuned/GreenScale__edgeTR_cloudDE__bert.json` | `f6bd2fa22d5d9fdc9c69e49fc86bc4641921cb154b52016e7d5b9e4265605996` |
| `runs/artifacts/tuned/GreenScale__edgeTR_cloudDE__resnet.json` | `638fdf0e47b031369301a68ab8554fb9f54cdddf0e3964865a85a8b849228ede` |
| `runs/artifacts/tuned/GreenScale__edgeTR_cloudFR__bert.json` | `3b1909a1e540dd6848de1af7f26dfca7e43806a19ceef8498c8f3cbb631871cb` |
| `runs/artifacts/tuned/GreenScale__edgeTR_cloudFR__resnet.json` | `5e411a95399469aa47742976880ddccdf51621654f006e57ce9c4f60fe664d2a` |
| `runs/artifacts/tuned/MPC__edgeFR_cloudTR__bert.json` | `aaf4cf42b54cc7a03235c6466b92fcbc3d2da8222a68c7c7f6066432bdcc5c66` |
| `runs/artifacts/tuned/MPC__edgeFR_cloudTR__resnet.json` | `fa976e5bafb860c96018a5c9f4148ca062b00d32ac5f986380958550e0339e24` |
| `runs/artifacts/tuned/MPC__edgeTR_cloudDE__bert.json` | `8bf295a8c8c55a27eea9cd06526d6ead0aaa9be2e878d745ac81895e6a921050` |
| `runs/artifacts/tuned/MPC__edgeTR_cloudDE__resnet.json` | `9dc89952d84a33937c72fb4e8ddf9c01fa1d79ef6c5a1a1052954e985e88364a` |
| `runs/artifacts/tuned/MPC__edgeTR_cloudFR__bert.json` | `33fa54b72450909ab2836e2263ee1113ecf4f87a41d8fb0f3134f2432b431bde` |
| `runs/artifacts/tuned/MPC__edgeTR_cloudFR__resnet.json` | `894356f9b08e3daa7425f471926f1302a9ae382bc17e48755252d706560f22ad` |
| `runs/artifacts/tuned/PPO__edgeFR_cloudTR__bert.json` | `f3fca32847414a14d876a6206bd97aa5d61c6a8c93191a9e67b7703ef265e0f2` |
| `runs/artifacts/tuned/PPO__edgeFR_cloudTR__resnet.json` | `f2da6fbc6035f10c01bda7711718bed11ecc9db27390f2e23d8bc47e8ff0540c` |
| `runs/artifacts/tuned/PPO__edgeTR_cloudDE__bert.json` | `98ba98f2d4858f02cfd444ab49ec12d32fad55156d2be7b5870c6c8dfe155847` |
| `runs/artifacts/tuned/PPO__edgeTR_cloudDE__resnet.json` | `ddb8f5732a8a0adf86f8e8b376ab073b1c531604e15585ab08c12e31a6172a7a` |
| `runs/artifacts/tuned/PPO__edgeTR_cloudFR__bert.json` | `e1ace51cba621b6f1b70e0202d76b1848f35554abfb84038417a60a603a7af13` |
| `runs/artifacts/tuned/PPO__edgeTR_cloudFR__resnet.json` | `4736fdc3e72bc6146c425e23bb04f4ccf7e34101f49c31fa8546a5c7b631d30c` |
| `runs/artifacts/tuned/PlainMLP__edgeFR_cloudTR__bert.json` | `b7cee557a587c39f72e8eebc152f1198068329b4df88ab8fba3c111354f0f28d` |
| `runs/artifacts/tuned/PlainMLP__edgeFR_cloudTR__resnet.json` | `059e50a58c9ef22b961e9952a508f2988468c53cdc6a8ce67b9c07ab64e3579d` |
| `runs/artifacts/tuned/PlainMLP__edgeTR_cloudDE__bert.json` | `f4593748fb6014b1c41306d79b9fe432be865c0087198feaea3774d0934716da` |
| `runs/artifacts/tuned/PlainMLP__edgeTR_cloudDE__resnet.json` | `e1d86a13794b1e2ef6bf1858a340629abec3ddead9265721c3bf3e292e5a9de1` |
| `runs/artifacts/tuned/PlainMLP__edgeTR_cloudFR__bert.json` | `90484673bbb39255c951fea12bcb85f304f2e648e43a5335e6b04dca1724ce58` |
| `runs/artifacts/tuned/PlainMLP__edgeTR_cloudFR__resnet.json` | `12a3bbdcdb971a30c13d2331c06a008636dfddaae1a5d64552acaf860d58af6c` |
| `runs/artifacts/tuned/PICTAR__edgeFR_cloudTR__bert.json` | `78b4e7d74534d2b78d1373a9ff301009d95226469869f752b8cc0127255d5678` |
| `runs/artifacts/tuned/PICTAR__edgeFR_cloudTR__resnet.json` | `49b8ca61a63b4ac9639754faee8612f61d21489768958074ddac8e572bc7bec2` |
| `runs/artifacts/tuned/PICTAR__edgeTR_cloudDE__bert.json` | `03bdabb487f4276e4447218178274eb8ff5e99262337ef83aa6a1962d3a9cc0b` |
| `runs/artifacts/tuned/PICTAR__edgeTR_cloudDE__resnet.json` | `15ea8e2a033e00ef1a1b6bbf67e31b2771a3b1b4457b4c6d3d640f9cde471b77` |
| `runs/artifacts/tuned/PICTAR__edgeTR_cloudFR__bert.json` | `f4c40d33062dd8ee36a34ed5856c37cec37cf9b163dbab6d926c87617fe1fd6b` |
| `runs/artifacts/tuned/PICTAR__edgeTR_cloudFR__resnet.json` | `4fc6de6e05988578fb6d4c6df59a198ba84af7f9e9975d60204b0a73bbfb956f` |
