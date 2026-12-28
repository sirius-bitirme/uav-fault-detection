"""
Train all models, evaluate them once on the locked test set and save them.

    python train.py                     (data/synthetic_flights_v5.csv)
    python train.py other.csv           (another labelled file)
    python train.py other.csv --force   (replace the current model even if the new one is worse)

Writes models.joblib, report.txt and test_results.csv to outputs/.

The labelled data is the only knowledge the models get: fault codes and names, the links between
faults and which physical indicator fits which fault are all learned from it.

Rules for learning from real flights
- If the data has an "approved" column, only flights whose rows are all approved = 1 are used, i.e. the
  fault was confirmed physically during maintenance. Model predictions are never used as labels.
- Regression, HI and FDI baselines use healthy rows only; signatures use single-fault rows only.
- data/approved_fault_records.csv (optional; columns flight, duration_s, fault, onset_s; fault = 0 for
  a flight without a fault) adds maintenance records to the fault transitions of the DBN.
- The previous model is moved to outputs/archive/. If the new macro F1 is more than MAX_F1_DROP
  lower, the current model stays and the new one is saved as models_candidate.joblib.
"""

import argparse
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss, classification_report, f1_score

from fault_detection.alarm import RED, UNKNOWN, YELLOW, replay_alarms
from fault_detection.classifier import FaultClassifier
from fault_detection.dataset import (
    SENSORS,
    fault_codes_in,
    label_matrix,
    load_dataset,
    read_fault_names,
    split_by_flight,
    window_features,
)
from fault_detection.dbn import (
    DynamicBayesNet,
    FlightRecord,
    any_per_step,
    mean_per_step,
    records_from_labels,
    step_starts,
)
from fault_detection.health_index import HealthIndex
from fault_detection.model_bundle import ModelBundle
from fault_detection.paths import APPROVED_RECORDS_PATH, DATASET_PATH, MODEL_PATH, OUTPUT_DIR
from fault_detection.physical_fdi import FLAGS, PhysicalFDI
from fault_detection.regression import RESIDUAL_COLUMNS, HealthyRegression, out_of_fold_residuals
from fault_detection.root_cause import RootCauseModel
from fault_detection.sensor_freeze import TIME_CHANNEL, freeze_flags, inject_freeze, save_freeze_limits
from fault_detection.text_report import TextReport
from fault_detection.thermal import T_LIMIT_C, thermal_warning_rows
from fault_detection.virtual_sensor import EARLIEST_RANDOM_FREEZE_S, RANDOM_FREEZE_BEFORE_END_S

INITIAL_VOLTAGE_MARGIN = 0.05     # V; measurement uncertainty of the initial voltage
MAX_F1_DROP = 0.02
SEVERE_WINDOW_S = 60              # the end of a flight is where a fault is most severe
BOOTSTRAP_ROUNDS = 500


@dataclass
class DataSplit:
    """One of the training, calibration and test sets with everything derived from it."""
    rows: pd.DataFrame
    labels: np.ndarray                  # (rows, faults)
    residuals: pd.DataFrame
    residual_features: pd.DataFrame
    features: pd.DataFrame              # classifier input
    is_valid: np.ndarray                # False for the first rows, before the window is filled

    @property
    def is_healthy(self) -> np.ndarray:
        return (self.rows["healthy"] == 1).values


def make_split(rows: pd.DataFrame, residuals: pd.DataFrame, fault_codes: list[int]) -> DataSplit:
    residual_features = window_features(pd.concat([rows[["flight_id"]], residuals], axis=1), RESIDUAL_COLUMNS)
    # live_monitor.FEATURE_COLUMNS relies on this order.
    features = pd.concat([window_features(rows, SENSORS), residual_features, rows[["flight_time_s"]]], axis=1)
    return DataSplit(rows, label_matrix(rows, fault_codes), residuals, residual_features, features,
                     is_valid=features.notna().all(axis=1).values)


# ---------------------------------------------------------------- training
def keep_approved_flights(df: pd.DataFrame, report: TextReport) -> pd.DataFrame:
    if "approved" not in df.columns:
        return df
    is_approved = df.groupby("flight_id")["approved"].transform("min") == 1
    report.write(f"{df.loc[~is_approved, 'flight_id'].nunique()} unapproved flights were excluded from training.")
    return df[is_approved].copy()


def train(df: pd.DataFrame, report: TextReport, n_trees: int = 300) -> tuple[ModelBundle, DataSplit]:
    """Fit every model on the training and calibration flights. The returned test split is untouched."""
    codes = fault_codes_in(df)
    names = read_fault_names(df, codes)
    report.write("Faults read from the data: " + ", ".join(f"{code}: {name}" for code, name in names.items()))
    training_ids, calibration_ids, test_ids = split_by_flight(df)
    training_rows, calibration_rows, test_rows = (
        df[df["flight_id"].isin(ids)] for ids in (training_ids, calibration_ids, test_ids))
    report.write(f"Number of flights  training {len(training_ids)}, "
                 f"calibration {len(calibration_ids)}, test {len(test_ids)}")
    voltage_range, training_flights = training_range(training_rows, report)

    regression = HealthyRegression().fit(training_rows[training_rows["healthy"] == 1])
    training = make_split(training_rows, out_of_fold_residuals(training_rows), codes)
    calibration = make_split(calibration_rows, regression.residuals(calibration_rows), codes)
    test = make_split(test_rows, regression.residuals(test_rows), codes)

    health_index = fit_health_index(training, calibration)
    report.write(f"HI limits  healthy = {health_index.healthy_limit:.1f}, severe = {health_index.severe_limit:.1f}")

    valid = training.is_valid
    classifier = FaultClassifier(codes, n_trees).fit(training.features[valid], training.labels[valid])
    classifier.calibrate(calibration.features[calibration.is_valid], calibration.labels[calibration.is_valid])
    report.write("Thresholds (chosen on the calibration set): "
                 + ", ".join(f"{code}: {value:.2f}" for code, value in classifier.thresholds.items()))

    valid_features = training.residual_features[valid]
    standardized = pd.DataFrame(health_index.standardize(valid_features), columns=valid_features.columns)
    root_cause = RootCauseModel(names).fit(standardized, training.labels[valid], training.rows["flight_id"].values[valid])
    report.write("Root cause signatures extracted. Weight noise in healthy data (99.5th percentile): "
                 + ", ".join(f"{code}: {noise:.3f}" for code, noise in zip(codes, root_cause.healthy_weight_noise)))

    is_healthy_flight = (training.rows.groupby("flight_id")["healthy"].transform("min") == 1).values
    fdi = PhysicalFDI().fit(training.rows[is_healthy_flight], training.residuals[is_healthy_flight])
    report.write(f"Physical FDI baselines: current std {fdi.current_std:.3f} A, vibration {fdi.vibration_mean:.3f} g, "
                 f"T_inf {fdi.equilibrium_mean:.1f} C (std {fdi.equilibrium_std:.2f})")

    dbn = fit_dbn(training, codes, health_index, root_cause, fdi, report)
    root_cause.links = dbn.links
    report_learned_links(dbn, names, report)
    bundle = ModelBundle(regression, health_index, classifier, root_cause, fdi, dbn,
                         initial_voltage_range=voltage_range, training_flights=training_flights)
    return bundle, test


def training_range(training_rows: pd.DataFrame,
                   report: TextReport) -> tuple[tuple[float, float], list[tuple[float, float]]]:
    """Initial voltages and durations seen in training; outside of them the models do not decide."""
    flights = training_rows.groupby("flight_id")
    durations = flights["flight_time_s"].max()
    voltages = flights["initial_voltage_V"].first()
    low = float(voltages.min()) - INITIAL_VOLTAGE_MARGIN
    high = float(voltages.max()) + INITIAL_VOLTAGE_MARGIN
    report.write(f"Training flight durations: {durations.min():.0f} - {durations.max():.0f} s. "
                 f"In longer flights no decision is made after second {durations.max():.0f}.",
                 f"Training initial voltages: {voltages.min():.2f} - {voltages.max():.2f} V. "
                 f"No decision is made for flights starting outside {low:.2f} - {high:.2f} V.")
    return (low, high), list(zip(voltages.astype(float).tolist(), durations.astype(float).tolist()))


def fit_health_index(training: DataSplit, calibration: DataSplit) -> HealthIndex:
    model = HealthIndex().fit(training.residual_features[training.is_valid & training.is_healthy])
    elapsed = calibration.rows["flight_time_s"]
    flight_end = calibration.rows.groupby("flight_id")["flight_time_s"].transform("max")
    is_severe = ~calibration.is_healthy & (elapsed >= flight_end - SEVERE_WINDOW_S).values
    return model.calibrate(calibration.residual_features[calibration.is_valid & calibration.is_healthy],
                           calibration.residual_features[calibration.is_valid & is_severe])


def fit_dbn(training: DataSplit, codes: list[int], health_index: HealthIndex, root_cause: RootCauseModel,
            fdi: PhysicalFDI, report: TextReport) -> DynamicBayesNet:
    """Observation model from signature weights and FDI flags, transitions from the labels."""
    weights = root_cause.weights(health_index.standardize(training.residual_features.fillna(0)))
    flags = fdi.flags(fdi.indicators(training.rows, training.residuals))
    flag_matrix = np.column_stack([flags[flag] for flag in FLAGS])
    elapsed = training.rows["flight_time_s"].values
    step_weights, step_flags, step_labels = [], [], []
    for rows in training.rows.groupby("flight_id").indices.values():
        starts, counts = step_starts(elapsed[rows])
        step_weights.append(mean_per_step(weights[rows], starts, counts))
        step_flags.append(any_per_step(flag_matrix[rows], starts))
        step_labels.append(any_per_step(training.labels[rows], starts))
    dbn = DynamicBayesNet(codes).fit_observations(np.vstack(step_weights), np.vstack(step_flags),
                                                  np.vstack(step_labels))
    records = records_from_labels(training.rows, codes)
    if APPROVED_RECORDS_PATH.exists():
        approved = read_approved_records(APPROVED_RECORDS_PATH)
        records += approved
        report.write(f"{len(approved)} flight records approved during maintenance were added to the training records.")
    return dbn.learn_transitions(records)


def read_approved_records(path: Path) -> list[FlightRecord]:
    """Maintenance records: one row per confirmed fault, or one row with fault = 0 for a healthy flight."""
    return [{"duration_s": float(flight["duration_s"].iloc[0]),
             "onsets": {int(row.fault): float(row.onset_s) for row in flight.itertuples() if row.fault}}
            for _, flight in pd.read_csv(path).groupby("flight")]


def report_learned_links(dbn: DynamicBayesNet, names: dict[int, str], report: TextReport) -> None:
    report.write("", "=== Fault links learned from the data (DBN, Poisson test) ===")
    for (cause, effect), link in sorted(dbn.links.items(), key=lambda item: item[1]["p"]):
        report.write(f"  {names[cause]:36s} -> {names[effect]:36s} {link['flights']} flights, p = {link['p']:.1e}, "
                     f"rate x{link['rate_ratio']:.0f}, mean delay {link['mean_delay_s']:.0f} s")
    if not dbn.links:
        report.write("  No significant link found.")
    report.write("Learned indicator -> fault compatibility (q >= 0.1): "
                 + ", ".join(f"{flag}: {sorted(faults)}" for flag, faults in dbn.compatible_faults().items()))
    report.write("Fault -> FDI flag probabilities (R, T, V, D):")
    for code, probabilities in zip(dbn.fault_codes, dbn.flag_probability):
        report.write(f"  {names[code]:36s} " + "  ".join(f"{flag}: {q:.2f}" for flag, q in zip(FLAGS, probabilities)))


# ---------------------------------------------------------------- evaluation on the locked test set
def evaluate(bundle: ModelBundle, test: DataSplit, report: TextReport) -> tuple[pd.DataFrame, float]:
    """Returns the per-second results (the columns of test_results.csv) and the macro F1."""
    results = test.rows.copy()
    probabilities = bundle.classifier.probabilities(test.features.fillna(0))
    results["HI"] = np.where(test.is_valid, bundle.health_index.score(test.residual_features.fillna(0)), 100.0)
    macro_f1 = report_classification(bundle, test, probabilities, report)
    report_health_index(results, test.is_valid, report)

    results["thermal_warning"] = thermal_warnings(results)
    report_thermal_lead_time(results, report)

    is_invalid = freeze_flags(results)["invalid"]
    results["state"], results["alarm_fault"] = "", 0
    for _, flight in results.groupby("flight_id"):
        states, alarm_codes = replay_alarms(flight.assign(invalid=is_invalid),
                                            probabilities[results.index.get_indexer(flight.index)],
                                            bundle.classifier.thresholds, bundle.fault_codes)
        results.loc[flight.index, "state"] = states
        results.loc[flight.index, "alarm_fault"] = alarm_codes
    report_first_alarms(results, bundle.fault_names, report)
    report_false_alarms(results[results["healthy"] == 1], report)
    report_freeze_test(results, int(is_invalid.sum()), report)

    report.write("", "=== Most important features per fault ===")
    for code, name in bundle.fault_names.items():
        report.write(f"{name}: {bundle.classifier.top_features(list(test.features.columns), code)}")
    for i, code in enumerate(bundle.fault_codes):
        results[f"P_{code}"] = probabilities[:, i].round(3)
    return results, macro_f1


def report_classification(bundle: ModelBundle, test: DataSplit, probabilities: np.ndarray, report: TextReport) -> float:
    names = list(bundle.fault_names.values())
    actual = test.labels[test.is_valid]
    probabilities = probabilities[test.is_valid]
    predicted = probabilities >= bundle.classifier.threshold_array()
    report.write("", "=== Row-wise classification, every fault separately (locked test set) ===",
                 classification_report(actual, predicted, target_names=names, digits=3, zero_division=0))
    health_accuracy = (actual.any(axis=1) == predicted.any(axis=1)).mean()
    report.write(f"Healthy / faulty accuracy: {health_accuracy:.3f}")
    for i, name in enumerate(names):
        report.write(f"Brier {name}: {brier_score_loss(actual[:, i].astype(int), probabilities[:, i]):.4f}")

    # Rows of a flight are not independent, so whole flights are resampled.
    rng = np.random.default_rng(0)
    flight_ids = test.rows["flight_id"].values[test.is_valid]
    rows_of = {flight_id: np.where(flight_ids == flight_id)[0] for flight_id in np.unique(flight_ids)}
    ids = np.array(list(rows_of))
    scores = []
    for _ in range(BOOTSTRAP_ROUNDS):
        sample = np.concatenate([rows_of[flight_id] for flight_id in rng.choice(ids, len(ids), replace=True)])
        scores.append(f1_score(actual[sample], predicted[sample], average="macro", zero_division=0))
    low, high = np.percentile(scores, [2.5, 97.5])
    report.write(f"Macro F1 95% confidence interval (flight bootstrap): {low:.3f} - {high:.3f}")
    return f1_score(actual, predicted, average="macro", zero_division=0)


def report_health_index(results: pd.DataFrame, is_valid: np.ndarray, report: TextReport) -> None:
    valid = results[is_valid]
    report.write("", "=== Health index ===", valid.groupby("fault_name")["HI"].mean().round(1).to_string())
    faulty = valid[valid["healthy"] == 0]
    seconds_since_onset = faulty.groupby("flight_id").cumcount()
    rho = spearmanr(seconds_since_onset, faulty["HI"]).statistic
    report.write(f"Spearman correlation of HI and time since fault onset: {rho:.2f} (should be negative)")


def thermal_warnings(results: pd.DataFrame) -> pd.Series:
    """Thermal warning per row; every check stays valid until the next one, 10 s later."""
    is_warning = pd.Series(False, index=results.index)
    for _, flight in results.groupby("flight_id"):
        is_warning.loc[thermal_warning_rows(flight)] = True
    return is_warning.groupby(results["flight_id"]).transform(lambda s: s.rolling(10, min_periods=1).max()).astype(bool)


def report_thermal_lead_time(results: pd.DataFrame, report: TextReport) -> None:
    report.write("", "=== Exponential thermal model: warning time before the limit ===")
    for flight_id, flight in results.groupby("flight_id"):
        exceeded = flight.loc[flight["temperature_C"] >= T_LIMIT_C, "flight_time_s"].min()
        warned = flight.loc[flight["thermal_warning"], "flight_time_s"].min()
        if np.isfinite(exceeded):
            report.write(f"Flight {flight_id:3d}: first thermal warning at {warned:.0f} s, {T_LIMIT_C:.0f} C exceeded at "
                         f"{exceeded:.0f} s -> {exceeded - warned:.0f} s early")


def report_first_alarms(results: pd.DataFrame, names: dict[int, str], report: TextReport) -> None:
    report.write("", "=== Event-based results (faulty flights): did the first named alarm find the first fault? ===")
    for flight_id, flight in results.groupby("flight_id"):
        faulty = flight[flight["healthy"] == 0]
        if faulty.empty:
            continue
        actual = int(faulty["fault_class"].iloc[0])
        named = flight[flight["state"].isin([YELLOW, RED]) & (flight["alarm_fault"] > 0)]
        predicted = int(named["alarm_fault"].iloc[0]) if len(named) else 0
        delay = named["flight_time_s"].iloc[0] - faulty["flight_time_s"].min() if len(named) else np.nan
        verdict = "correct" if predicted == actual else f"wrong ({names.get(predicted, 'none')})"
        report.write(f"Flight {flight_id:3d} {flight['fault_name'].iloc[-1]:68s} delay {delay:5.0f} s | {verdict} | "
                     f"final state {flight['state'].iloc[-1]}")


def report_false_alarms(healthy: pd.DataFrame, report: TextReport) -> None:
    events = 0
    for _, flight in healthy.groupby("flight_id"):
        is_alarm = flight["state"].isin([YELLOW, RED, UNKNOWN]).values
        events += int(is_alarm[0]) + int((~is_alarm[:-1] & is_alarm[1:]).sum())
    hours = len(healthy) / 3600
    upper_limit = (3 if events == 0 else events + 2 * np.sqrt(events)) / hours      # rule of three
    report.write("", f"False alarms: {events} events / {hours:.2f} hours of healthy data, "
                 f"95% upper limit approx. {upper_limit:.2f}/hour")


def report_freeze_test(results: pd.DataFrame, false_invalid_rows: int, report: TextReport) -> None:
    report.write("", "=== F04 synthetic freeze test ===",
                 f"False INVALID rows in the original test data: {false_invalid_rows}")
    healthy_flights = [flight for _, flight in results.groupby("flight_id") if flight["healthy"].min() == 1]
    rng = np.random.default_rng(0)
    for channel in [*SENSORS, TIME_CHANNEL]:
        delays = []
        for flight in healthy_flights:
            latest = int(flight["flight_time_s"].max()) - RANDOM_FREEZE_BEFORE_END_S
            start_s = int(rng.integers(EARLIEST_RANDOM_FREEZE_S, latest + 1))
            frozen, start = inject_freeze(flight, channel, start_s)
            is_invalid = freeze_flags(frozen)["invalid"]
            detected = frozen.index[is_invalid & (frozen.index >= start)]
            delays.append(frozen.loc[detected[0], "flight_time_s"] - start_s if len(detected) else np.nan)
        report.write(f"{channel:13s} detected {np.isfinite(delays).sum()}/{len(delays)}, "
                     f"delay {np.nanmean(delays):.0f} s")


# ---------------------------------------------------------------- deployment
def deploy(bundle: ModelBundle, force: bool, report: TextReport) -> None:
    """Archive the current model and replace it, unless the new one is clearly worse."""
    # Saved under another name first, so a failed write (e.g. a full disk) never costs the current model.
    candidate_path = MODEL_PATH.with_name("models_candidate.joblib")
    bundle.save(candidate_path)
    if MODEL_PATH.exists():
        current = ModelBundle.load(MODEL_PATH)
        if bundle.macro_f1 < current.macro_f1 - MAX_F1_DROP and not force:
            report.write(f"WARNING: new model macro F1 {bundle.macro_f1:.3f}, current model {current.macro_f1:.3f}. "
                         f"The current model was kept and the new one saved as {candidate_path.name}. The comparison "
                         f"can be misleading if the test sets differ; run with --force to deploy it anyway.")
            return
        archive_dir = MODEL_PATH.with_name("archive")
        archive_dir.mkdir(exist_ok=True)
        shutil.move(MODEL_PATH, archive_dir / f"models_{current.version}.joblib")
    candidate_path.replace(MODEL_PATH)
    report.write(f"Model version {bundle.version} saved (macro F1 {bundle.macro_f1:.3f}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the fault detection models.")
    parser.add_argument("dataset", nargs="?", type=Path, default=DATASET_PATH, help="labelled flight CSV")
    parser.add_argument("--force", action="store_true", help="deploy the new model even if its macro F1 is lower")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)
    report = TextReport()
    df = keep_approved_flights(load_dataset(args.dataset), report)
    save_freeze_limits(df)
    bundle, test = train(df, report)
    results, macro_f1 = evaluate(bundle, test, report)
    bundle.dataset, bundle.macro_f1 = str(args.dataset), round(float(macro_f1), 4)
    bundle.version = datetime.now().strftime("%Y%m%d_%H%M%S")
    deploy(bundle, args.force, report)
    results.to_csv(OUTPUT_DIR / "test_results.csv", index=False)
    report.save(OUTPUT_DIR / "report.txt")


if __name__ == "__main__":
    main()
