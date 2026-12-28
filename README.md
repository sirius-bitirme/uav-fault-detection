# UAV Fault Detection System

Graduation project: AI-assisted real-time condition monitoring and early fault detection for UAV avionics.

The system reads the sensors of a drone once per second. For every measurement it

- rates how healthy the drone is with a health index (HI) between 0 and 100,
- predicts which fault has started and raises an alarm,
- finds the root cause if there are several faults, i.e. which fault triggered which.

Root cause analysis runs during the flight and, more thoroughly, after it.

The labelled training data is the only knowledge the models get. Fault codes and names, the links between faults, and which physical indicator fits which fault are not written in the code; they are learned.

> **Note:** There is no real flight data yet, so the models are trained on synthetic data generated from physical relations. The results below show that the pipeline works, not that it succeeds on a real drone. Once real data is available, the models will be retrained with the same code.

## Contents

- [Project structure](#project-structure)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Data set](#data-set)
- [Model pipeline](#model-pipeline)
- [Root cause analysis](#root-cause-analysis)
- [Real-time operation](#real-time-operation)
- [Retraining with real flights](#retraining-with-real-flights)
- [Results](#results)
- [Limitations and next steps](#limitations-and-next-steps)
- [Development](#development)

## Project structure

Scripts to run are in the root folder; everything they share is in the `fault_detection` package.

```
├── train.py                    Train all models and evaluate them on the locked test set
├── monitor.py                  Real-time monitoring (STM32, virtual sensor or recording)
├── root_cause_report.py        Post-flight root cause report, fleet statistics and trend
│
│   Only needed while there is no real data (simulation):
├── generate_dataset.py         Generate the labelled training data
├── generate_recording.py       Generate an unlabelled flight with a chosen fault
├── validate_root_cause.py      Validate the model on simulated flights it has never seen
├── validate_sensor_freeze.py   Freeze every sensor at many moments and measure the detection delay
├── validate_post_flight_freeze.py  Compare post-flight report and live monitoring with frozen sensors
│
├── fault_detection/
│   ├── paths.py                File locations
│   ├── dataset.py              Loading, splitting by flight, sliding-window features
│   ├── regression.py           Step 1: healthy-behaviour regression
│   ├── health_index.py         Step 2: Mahalanobis distance and health index
│   ├── classifier.py           Step 3: one calibrated Random Forest per fault
│   ├── sensor_freeze.py        Step 4: frozen sensor rule (F04)
│   ├── sensor_mask.py          Fault detection without the frozen sensors
│   ├── thermal.py              Step 5: exponential thermal model
│   ├── alarm.py                Step 6: alarm state machine
│   ├── root_cause.py           Step 7: signatures, CUSUM, Granger and rule-based root cause
│   ├── physical_fdi.py         Step 7: physical indicators and trend across flights
│   ├── dbn.py                  Step 7: dynamic Bayesian network
│   ├── pcmci.py                Step 7: causal graph between sensors (PCMCI+)
│   ├── live_root_cause.py      Step 7 during the flight, second by second
│   ├── flight_analysis.py      Step 7 after the flight, and fleet statistics
│   ├── live_monitor.py         Raw sensor line -> decision, combines all steps
│   ├── model_bundle.py         All trained models in one file, with their valid range
│   ├── text_report.py          Report that is printed and saved
│   └── virtual_sensor.py       Simulated drone that replaces the STM32
│
├── data/
│   ├── synthetic_flights_v5.csv   Labelled training data (141 flights, 95,650 rows)
│   └── maintenance_advice.csv     Advice shown to the operator (never used for decisions)
├── outputs/                    Written by train.py, root_cause_report.py and validate_root_cause.py
│   └── live_run_logs/          Console output of six 15 and 20 minute test runs
├── recordings/                 Written by monitor.py and generate_recording.py
└── tests/
```

## Installation

Python 3.10 or newer is required.

```bash
python -m pip install -r requirements.txt
```

If the `python` command does not work on Windows, use `py`. `pyserial` is only needed to read from a real STM32 board. The trained model file takes about 150 MB of disk space, and every archived version the same again.

## Quick start

```bash
# 1. Train the models and evaluate them on the locked test set (about a minute)
python train.py

# 2. Monitor a flight of the virtual sensor in real time, 50 times faster
python monitor.py --speed 50
```

`train.py` prints its report and writes to `outputs/`:

| File | Content |
|---|---|
| `models.joblib` | The trained models, used by all other scripts (not in the repository) |
| `report.txt` | Copy of the printed evaluation |
| `test_results.csv` | HI, probabilities and alarm state for every second of the test flights |
| `archive/` | Previous model versions |

The scripts find their files from any working directory. `--help` lists the options of every script.

## Data set

### Columns

| Column | Meaning |
|---|---|
| `timestamp` | Time of the measurement, one row per second |
| `flight_id` | Flight number |
| `temperature_C` | Motor surface temperature from the thermal camera (°C) |
| `vibration_g` | Vibration RMS (g) |
| `current_A` | Battery current (A) |
| `voltage_V` | Battery voltage, 4S LiPo (V) |
| `sound_dB` | Sound level (dB) |
| `fault_1` … `fault_4` | Is that fault present in this second (0/1)? Several can be present at once |
| `healthy` | 1: no fault, 0: at least one fault |
| `fault_class` | Code of the oldest fault present (0 if none) |
| `fault_name` | Names of the faults present (`A+B`, `Normal` if none) |

Adding a fifth fault only takes a `fault_5` column and its name; the code does not change. Files in the older format with only `fault_class` can be read as well.

In real data, label the second in which each fault **starts** and set all later rows to 1. The root cause analysis learns from these start times which fault follows which.

### Faults

| Code | Fault | Effect on the sensors |
|---|---|---|
| 1 | Battery internal resistance increase | Voltage drops more under load and fluctuates, current rises |
| 2 | Thermal stress in ESC and motor | Temperature approaches a higher final value, current rises smoothly |
| 3 | Propeller imbalance | Vibration grows to about three times its level and fluctuates, sound rises |
| 4 | Phase resistance asymmetry | Current ripple grows, moderate heating, slightly more vibration and sound |

Some faults look alike in their mean values: 2 and 4 both heat the motor. The models therefore also look at the standard deviation.

### How the synthetic data was made

`virtual_sensor.py` simulates the physics of a healthy flight and the trace of every fault. `generate_dataset.py` flies 141 flights with it: 30 healthy, 9 per single fault and 15 for each of 5 chains in which one fault triggers another. The models never see either file, only the CSV. The list of simulated chains is used only to check what the models learned.

- **Duration** varies between 8 and 15 minutes, and a flight ends early when the voltage reaches 14.0 V. With equal durations "end of the flight" and "fault" could not be told apart.
- **Throttle** is constant. Even so the voltage falls, the current rises and the motor heats up, which the regression learns as a function of flight time.
- **Initial charge** is 100% in 40% of the flights and 60–100% otherwise. It is not written to the CSV because it is unknown in a real flight too. The models infer it from the mean voltage of the first 5 seconds (V0). With V0 the voltage residual of healthy flights has a standard deviation of 0.034 V instead of 0.37 V (sensor noise: 0.03 V).

**Recommendation for real flights:** fly until the battery reaches 14.0 V instead of for a fixed time, and spread the healthy flights over 4–5 charge levels (100, 90, 80, 70, 60%). The models interpolate between the levels they have seen but cannot go beyond them.

## Model pipeline

The architecture is a hybrid of statistics (regression, Mahalanobis, exponential model), machine learning (Random Forest) and rules (frozen sensor).

```
sensor line
   │
   ├─► F04 rule ───────────── sensor frozen? warning + left out of all steps below
   │
   ├─► Regression ─────────── residual r = measurement − healthy expectation
   │        │
   │        ▼
   │   Last 20 s ──────────── mean and standard deviation
   │        ├─► Mahalanobis ──── distance from normal D² → HI (0–100)
   │        └─► Random Forest ── probability of every fault
   │
   ├─► Thermal model ──────── seconds until the temperature limit
   ▼
Alarm state machine

Residuals ─► physical FDI       ┐
          ─► signatures + CUSUM ┴► agreement ─► DBN ─► root cause, chain, probability, advice
```

1. **Healthy-behaviour regression.** Learns what every sensor should read, given flight time, initial temperature and initial voltage. Training residuals are computed out of fold, so they are not unrealistically small.
2. **Health index.** Measures how far the residual features are from healthy data, D² = (r − µ)ᵀ Σ⁻¹ (r − µ), with a Ledoit-Wolf covariance. HI is linear in log D²: 100 covers 99% of the healthy calibration data, 0 is the median of the most severe faults. It uses healthy data only, so it also detects faults it has never seen.
3. **Random Forest.** One binary model per fault, so two faults can be reported at once. Probabilities are calibrated with isotonic regression, and thresholds are chosen on the calibration set.
4. **Frozen sensor rule.** A channel that stops changing, or a clock that does not advance, raises `SENSOR FROZEN` with the sensor and the second it froze. How long a value must stay the same is measured per sensor on healthy flights (noise and resolution, `data/freeze_limits.json`): 7 s for the sound, 5 s for the others.
   - The warning is independent of the alarm state, so a locked red alarm does not hide it. It does not latch: it clears after 20 fresh readings, because then the sensor is used again. The event stays in the log and in the recording (`frozen_sensors`, `sensor_warning`).
   - The models continue with the remaining sensors; they are not retrained. Faults whose signature is mostly in the frozen sensor are not named meanwhile: battery without voltage, propeller without vibration, thermal stress and phase asymmetry without temperature.
   - `root_cause_report.py` finds the freeze in the recorded sensor values with the same rule and leaves the sensor out from its first frozen second on. The report names the sensor, the second and the faults that could not be judged. `frozen_sensors`, `sensor_warning` and the `sim_` columns of the recording are not read.
   - With another data set or a real sensor, refresh the limits with `python -m fault_detection.sensor_freeze` (`train.py` does it too).
5. **Thermal model.** Fits T(t) = T∞ − A·e^(−t/τ) to the last 180 seconds and computes the time left until the limit (`T_LIMIT_C`). Needs no training data.
6. **Alarm state machine.** Requires persistence (5 s for yellow, 30 s for red) and uses hysteresis to clear. The Random Forest cannot raise an alarm while HI is 100. Priority: physically critical > lock > data quality > model decision.

| State | Meaning |
|---|---|
| `NORMAL` | No deviation |
| `YELLOW` | A fault is persistently probable, or the temperature limit is getting close |
| `RED` | Temperature limit exceeded or a fault lasted 30 seconds; stays locked |
| `UNKNOWN` | Clearly not healthy, but no known fault explains it |
| `INVALID` | Frozen sensor and no fault visible in the others, or no usable data at all (frozen clock) |
| `OUT_OF_RANGE` | Outside the training range, the models do not decide |

**Evaluation rules.** Data is split by flight, not by row: 83 training, 29 calibration and 29 locked test flights, stratified by the kind of flight. Rows of one flight are nearly identical, so a row-wise split would inflate the results. The test set is used once, at the end. Macro F1 is reported with a 95% confidence interval from a bootstrap over flights.

## Root cause analysis

It answers: which sensor does the anomaly come from, which faults are active, and which one is the cause of the others? The Random Forest cannot answer the last question. It sees a 20-second window, knows nothing about the order of events, and can only recognise mixtures similar to those in its training data. The root cause analysis works on the residuals instead.

| Method | What it does | Why it was chosen |
|---|---|---|
| Mahalanobis contributions | Shares D² among the sensors: "70% of the anomaly is temperature" | Needs no labels, also works for unknown faults |
| Fault signatures (NNLS) | Writes the residual as a non-negative sum of fault signatures, z ≈ w₁S₁ + … + w₄S₄ | Effects are roughly additive, so unseen mixtures are separated too |
| CUSUM change point | Estimates when every fault started | Finds the real start in hindsight, which gives the order of the faults |
| Granger test | Does the past of A explain the rise of B? Tested in both directions | Correlation has no direction and is misled by common trends |
| Explained ratio (R²) | How much of the residual the known signatures explain | Prevents giving an unknown fault a known name |
| Physical FDI | Resistance rise ΔR, equilibrium temperature T∞, current ripple, vibration ratio | A second kind of evidence, based on physics |
| Dynamic Bayesian network | Tracks "present/absent" and "first fault" in 5 s steps from signature weights and FDI flags | Gives a probability P(root cause = A) instead of a rule score |
| PCMCI+ | Directed links between sensor residuals, conditioned on the others | Removes false links that a pairwise test would find |
| Fleet statistics | Do two faults occur together, and which one starts first? | A repeated order over many flights is statistical evidence |
| Mann-Kendall and Sen slope | Is an indicator rising from flight to flight? | Catches degradation too slow to see within one flight |

The DBN learns its observation model (which fault produces which weights and flags) and its transition model (which fault triggers which) from the training data. A fault starts at a spontaneous rate λ plus a rate γ for every fault already present; the chain probability is γ / (γ + λ). The priors assume no links. The rule-based decision and the Granger test are kept for comparison, and the report shows both.

**Links learned from the training data.** A link is significant if B started while A was present more often than its spontaneous rate explains (Poisson test, p < 0.05), in at least 2 flights.

| Cause | Effect | Flights | p | Mean delay |
|---|---|---|---|---|
| Battery resistance | Thermal stress | 9 | 1.5·10⁻⁵ | 197 s |
| Phase asymmetry | Thermal stress | 9 | 2.9·10⁻⁴ | 188 s |
| Propeller imbalance | Thermal stress | 9 | 4.1·10⁻³ | 222 s |
| Propeller imbalance | Phase asymmetry | 9 | 4.2·10⁻³ | 272 s |
| Thermal stress | Phase asymmetry | 9 | 5.1·10⁻³ | 192 s |

These are exactly the 5 chains of the simulated world, with no false link.

**Learned match between indicators and faults:** R (resistance) – battery; T (temperature) – thermal stress and phase asymmetry; V (vibration) – propeller; D (current ripple) – phase asymmetry.

### Decision levels

| Level | Condition | Result |
|---|---|---|
| Early suspicion | CUSUM significant, effect still small | Shown and recorded, no alarm |
| Confirmed fault | CUSUM significant, mean weight of the last 30 s ≥ 0.25, deviation explainable | Enters the root cause analysis |
| Unknown anomaly | At least 80% of the last 30 s anomalous, median explained ratio < 0.6 | No fault name, the dominant sensor is reported |

An unknown anomaly also withdraws a name the Random Forest has already given; a red lock stays for safety. In its first seconds a known fault can look unexplained too, so the decision uses a 30-second window. An unknown fault may therefore carry a known name for some tens of seconds.

If a physical flag supports the signature, the confidence is high, otherwise medium. A flag that lasts 60 seconds without any trace in the signatures is reported as a model mismatch (missing signature or sensor drift).

**Rule-based decision** for two faults A and B: (1) A started at least 15 s earlier, (2) Granger supports only A → B, (3) the link was learned in training. Three pieces of evidence give high confidence, two medium. Otherwise the report says "independent faults or a common external cause".

### Usage

```bash
# During the flight: monitor.py prints the root cause by itself
python monitor.py --fault 4 --secondary 2 --speed 50

# After the flight: one recording, or a whole folder with fleet statistics
python generate_recording.py --fault 4 --secondary 2 --output chain.csv
python root_cause_report.py chain.csv
python root_cause_report.py recordings

# A fault that is not in the training data: must be reported as unknown
python monitor.py --fault 5 --speed 50

# One flight of a slowly ageing battery (repeat with a rising level to test the trend)
python generate_recording.py --fault 0 --ageing 1:0.02 --output ageing/flight_03.csv
python root_cause_report.py recordings/ageing

# Validation on 62 unseen simulated flights and several special cases (several minutes)
python validate_root_cause.py
```

Reports are written to `outputs/root_cause/`. The indicators of every reported flight are collected in `outputs/fleet_history.csv`; the trend is tested from 6 flights on. Flights are ordered by file name.

### Validation results

62 simulated flights the models have never seen, 8–15 minutes long, starting at 60–100% charge. "Unseen" is bearing wear, which is not in the training data; correct means it was reported as unknown and given no known name.

| Measure | Chain (30) | Single (20) | Healthy (6) | Unseen (6) |
|---|---|---|---|---|
| Root cause correct, rules | 28/30 | 20/20 | 6/6 | 6/6 |
| Root cause correct, DBN after the flight | 26/30 | 20/20 | 6/6 | 6/6 |
| Root cause correct, DBN + 30 approved flights | 30/30 | 20/20 | 6/6 | 6/6 |
| Root cause correct, real time | 30/30 | 20/20 | 6/6 | 6/6 |
| Active faults correct, rules | 28/30 | 20/20 | 6/6 | |
| Active faults correct, DBN | 26/30 | 20/20 | 6/6 | |
| Confirmed faults supported by physical FDI | 60/60 | 20/20 | | |
| False mismatch or false "unknown" | 0/30 | 0/20 | 0/6 | |

- **Speed:** the chain is reported 139 s (DBN) and 146 s (rules) after the second fault starts (median).
- **DBN errors:** in four chains the DBN mistook leakage between two signatures for a third fault.
- **DBN confidence:** probabilities are close to 0 or 1 on simulated data. With real data, calibrate `LIKELIHOOD_EXPONENT` in `dbn.py`.
- **Data needed for links:** with 5 flights per chain no link was significant; with 10 and variable durations two stayed at p ≈ 0.055. Hence 15 flights per chain.
- **PCMCI+:** the exact graph of a known process was found in 48 of 50 runs. In the 62 flights it reported 11 links, all false, because the simulated sensors have no dynamic links.
- **Trend:** slow battery ageing is currently *not* detected, see [Limitations](#limitations-and-next-steps). Healthy flights show no false trend.

## Real-time operation

```bash
python monitor.py                                        # virtual sensor, hidden random fault
python monitor.py --fault 3 --speed 50                   # a specific fault (1–4)
python monitor.py --freeze-sensor random                 # a random sensor freezes at a random second
python monitor.py --freeze-sensor current_A --freeze-at 200 --seed 7   # fixed and repeatable
python monitor.py --charge 0.7 --fault 1                 # take off with 70% charge
python monitor.py --duration 1100                        # longer than any training flight
python monitor.py --source serial --port COM3            # real STM32 (Linux: /dev/ttyACM0)
python monitor.py --source file --file propeller.csv --speed 50     # replay a recording
```

The monitor processes one line at a time, as it arrives, and only uses sensor values. A message is printed as soon as the state changes. Every flight is saved to `recordings/flight_<date>.csv` with the raw values and all decisions. Simulated flights also store their truth in the `sim_` columns (faults, frozen sensor and second, charge, seed), so the summary at the end also works when the recording is replayed in the dashboard.

A frozen sensor freezes at a random second between 30 s after take-off and 60 s before the end unless `--freeze-at` is given. `validate_sensor_freeze.py` freezes every sensor in many moments of healthy, faulty and chained flights and prints the detection delays. `validate_post_flight_freeze.py` does the same for the post-flight report and compares it with the live result.

To test without knowing the answer, create a recording with `generate_recording.py --fault random`. The truth is written to a separate `<name>_answer.txt`.

### STM32 data format

The board sends one line per second at 115200 baud:

```
t_us,temperature_C,vibration_g,current_A,voltage_V,sound_dB
```

`t_us` is its microsecond counter, which also reveals a frozen clock. The virtual sensor sends exactly the same line, so nothing changes in the code when the board is connected.

### Outside the training range

The regression depends on flight time, so it cannot be trusted beyond what it has seen: a model trained on 600 s flights reported an unknown fault at second 866 of a healthy flight. The models therefore stop deciding and the state becomes `OUT_OF_RANGE`

- when the flight lasts longer than the longest training flight that started at the same voltage or lower (flights with less charge are shorter in training too), or
- for the whole flight, when V0 lies more than 0.05 V outside the range seen in training.

Physical rules stay active: the temperature limit still gives red, a frozen sensor is still reported, and a red lock is kept. `root_cause_report.py` analyses only the part of the flight inside the range and says so.

In validation, two healthy 1104 s flights gave no alarm inside the range and `OUT_OF_RANGE` for the last 220 s; a propeller fault was named correctly and stayed red. Healthy flights starting at 100, 80, 65 and 62% charge gave no alarm. Battery (65%), propeller (70%) and thermal (75%) faults were named correctly, although phase asymmetry was also named during the thermal one. Flights starting at 45% were out of range as intended.

## Retraining with real flights

```bash
python train.py new_flights.csv
```

- If the file has an `approved` column, only flights whose rows are all `approved = 1` are used, meaning the fault was confirmed physically during maintenance. Predictions of the model are never used as labels.
- Regression, HI and FDI baselines learn from healthy rows only; signatures from rows with a single fault.
- `data/approved_fault_records.csv` (optional; columns `flight, duration_s, fault, onset_s`, with `fault = 0` for a flight without a fault) adds maintenance records to the fault links.
- The previous model is archived. If the new macro F1 is more than 0.02 lower, the current model stays and the new one is saved as `models_candidate.joblib`; `--force` deploys it anyway, e.g. when the test sets differ.
- `data/maintenance_advice.csv` (`fault_code, risk, advice`) is only shown to the operator.
- Physical limits such as `T_LIMIT_C` never change automatically; they are engineering decisions.

`virtual_sensor.py`, `generate_dataset.py`, `generate_recording.py` and `validate_root_cause.py` are not needed with real data.

## Results

Locked test set: 29 flights, 23 of them with faults (15 chained). Every fault is evaluated separately.

| Measure | Result | Target |
|---|---|---|
| Macro F1, four faults | 0.909 | ≥ 0.85 |
| Macro F1, 95% confidence interval | 0.89 – 0.92 | |
| Recall per fault | 0.82 – 0.90 | ≥ 0.80 |
| Precision per fault | 0.91 – 0.99 | |
| Healthy / faulty accuracy | 0.923 | |
| Brier score | 0.022 – 0.042 | small |
| First named alarm names the first fault | 20 / 23 flights | |
| Delay from fault start to alarm | 19 – 188 s | |
| False alarms | 0 in 2.25 h, 95% upper limit ≈ 1.3/h | ≤ 1/h |
| Thermal warning before the limit | 39 – 167 s | |
| Frozen sensor detected after | 6 s (sound), 4 s (other channels), 1 s (clock) | |
| Post-flight root cause with a frozen sensor (simulated) | 235 / 240 flights, same as live in 239 | |
| HI vs time since fault start | Spearman −0.81 | negative |

All three wrong names mistook thermal stress for phase asymmetry; both heat the motor. Mean HI is 100 in healthy rows, 48–83 with one fault and 10–33 with two. The most important features make physical sense: voltage residual for the battery, temperature residual for thermal stress, vibration and sound for the propeller, temperature and vibration for phase asymmetry.

## Limitations and next steps

- **Synthetic data.** Noise, mounting differences and overlapping faults will lower the results on a real drone. A model trained on synthetic data gives no meaningful results there.
- **Battery ageing looks like low charge.** V0 is measured under load, so a resistance that is high from the start lowers it and is mistaken for less charge. Faults that start in flight are not affected. Solution: also measure the voltage before the motors start, which separates charge from resistance.
- **False alarm rate.** Showing "≤ 1 per hour" statistically takes at least 3 hours of independent healthy test data.
- **Additive effects.** The signatures assume that fault effects roughly add up, which is exactly true in the simulation but not guaranteed in reality.
- **Granger test.** Simulated sensor noise is independent, which makes this test weak here. Real dynamics such as thermal lag should make it more informative.
- **Links are statistical.** Two independent faults that happen to follow each other often enough would look like a link, so learned links need an engineering review.
- **ΔR is only an indicator.** The simulated battery fault lowers the voltage directly instead of raising the resistance, so `MIN_RESISTANCE_RISE_OHM` must be tuned on real data. The same holds for the other effect sizes and the trend limits in `physical_fdi.py`.
- **Frozen temperature.** The temperature limit cannot protect the motor while the temperature sensor is frozen; the last thermal decision is kept.
- **Drifting sensors** are not detected directly; they may cause a mismatch warning or resemble a fault.
- **PCMCI+** uses a simplified implementation unless tigramite is installed. The tigramite path has not been tested.
- **1 Hz data.** Frequency features (1P band, FFT) are not possible; window mean and deviation are used instead.

Next: record healthy flights with real sensors, then controlled single and chained faults; label and retrain; set `T_LIMIT_C` for the real motor; tune the thresholds listed above; measure the unloaded battery voltage before take-off; add a consistency check for drifting sensors; estimate the remaining useful life from the HI trend.

## Development

```bash
python -m pip install -r requirements-dev.txt
python -m pytest        # trains a small model once, takes less than a minute
ruff check .
```
