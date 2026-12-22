# Data Card

## 1. Recovered Unlabeled Telemetry (`filtered_sensor_data.csv`)

- **Recovery source:** Git commit `6aefcacb8cda94e65bdf0d37ccb7d51b239bca7c` (`data/filtered_sensor_data.csv`), previously removed from `HEAD` in commit `9bd222b9506710a874139871a8ed94804306de33`.
- **Local workspace path (gitignored):** `data/raw/filtered_sensor_data.csv`
- **SHA-256:** `3026b15e4c1129e530909b64d945a57827fa9cfff76227d73f5eb527c7aa681d`
- **Size:** 4,894 rows × 16 columns (`timestamp` + 15 continuous numeric sensor features).
- **Labels:** **None.** The labeled file referenced in legacy notebooks (`filtered_sensor_data_with_labels.csv`) is **missing** from the repository and git history.
- **Temporal span:** Unix timestamps `1501822123.031318` to `1501822150.302952` (≈ `27.2716 s`, August 2017). Strictly monotonic, 0 duplicates, **irregularly sampled** (`Δt`: min `1.45 ms`, mean `5.57 ms`, max `48.05 ms`).
- **Missingness / quality:** 0 missing values, 0 non-finite values, 0 duplicate rows.
- **Features:**
  - `imu_angular_velocity.{x,y,z}` (unit unverified)
  - `imu_linear_acceleration.{x,y,z}` (unit unverified)
  - `gps_latitude` (`42.305970–42.306339`), `gps_longitude` (`-83.244833 to -83.243217`), `gps_altitude` (`155.52–156.93`)
  - `pose_pose.position.{x,y,z}` (`x`: `1294.55–1336.60`, `y`: `-1777.54 to -1645.09`, `z`: `-6.72 to -5.58`)
  - `vel_vector.{x,y,z}` (`x`: `-0.02–2.58`, `y`: `0.05–8.18`, `z`: `-0.23–0.26`)
- **Provenance & license status:** **Unknown.** The repository contains no original dataset citation, collection protocol, simulation/real-world confirmation, coordinate frame specification, or redistribution license. Accordingly, `data/raw/filtered_sensor_data.csv` is **not re-committed** to `HEAD` on `research-artifact-v2`.

## 2. Deterministic Synthetic Benchmark (`synthetic_telemetry.csv`)

- **Purpose:** End-to-end supervised pipeline verification, CI smoke testing, and figure traceability. **Not real autonomous-system telemetry.**
- **Generator:** `src/synthetic.py` via `scripts/generate_synthetic.py --output data/raw/synthetic_telemetry.csv --num-rows 3000 --n-features 6 --seed 202604`
- **SHA-256:** `9e09ab05561a8fed40faed6befa427b234976934a5a194e8139cacb85c4c8f30`
- **Size:** 3,000 rows × 8 columns (`timestamp`, `sensor_0..sensor_5`, binary `label`), uniform `Δt = 0.05 s`, overall row prevalence `0.1100`.
- **Partition layout (chronological 60/20/20):**
  - `train` (`[0, 1800)`): normal sinusoidal/harmonic signals + Gaussian noise (`σ=0.08`) only.
  - `val` (`[1800, 2400)`): normal + 2 injected episodes (spike at 65%, drift at 73%). Window prevalence: `0.3913` (`9/23`).
  - `test` (`[2400, 3000)`): normal + 3 injected episodes (spike at 84%, drift at 90%, variance burst at 95.5%). Window prevalence: `0.5652` (`13/23`).
- **License:** Generated deterministically by repository code (MIT License).
