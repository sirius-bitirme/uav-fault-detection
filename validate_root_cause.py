"""
Validate the complete model on simulated flights it has never seen (takes several minutes).

    python validate_root_cause.py

- 62 flights: 6 per simulated chain, 5 per single fault (no false chain allowed), 6 healthy ones and 6
  with a fault that is not part of the training data (must be reported as unknown)
- learned links compared with the real chains of the simulated world
- rule-based decision vs DBN vs DBN that also learned from 30 separate "approved" flights
- trend across flights, flights outside the training range, different initial charges
- PCMCI+ on a process whose causal graph is known

The simulated chains only generate test flights and serve as ground truth; the model never gets them.
Results are written to outputs/root_cause/.
"""

import copy

import numpy as np
import pandas as pd

from fault_detection.alarm import OUT_OF_RANGE, RED, UNKNOWN, YELLOW
from fault_detection.dataset import SENSORS, build_flight_frame, load_dataset, split_by_flight
from fault_detection.dbn import DynamicBayesNet, any_per_step, mean_per_step, records_from_labels, step_starts
from fault_detection.flight_analysis import (
    FlightAnalysis,
    analyze_flight,
    fleet_statistics,
    standardized_features,
)
from fault_detection.live_monitor import LiveMonitor
from fault_detection.live_root_cause import LiveRootCause
from fault_detection.model_bundle import ModelBundle
from fault_detection.paths import DATASET_PATH, ROOT_CAUSE_DIR
from fault_detection.pcmci import recovers_known_process
from fault_detection.physical_fdi import FLAGS, MIN_TREND_FLIGHTS, analyze_trend, summarize_flight
from fault_detection.text_report import TextReport
from fault_detection.virtual_sensor import SIMULATED_CHAINS, UNSEEN_FAULT, VirtualSensor, cutoff_time

RNG = np.random.default_rng(31)
DURATIONS = RNG.integers(480, 901, size=200)        # 8 - 15 minutes, like the training data
CHARGES = RNG.uniform(0.6, 1.0, size=200)

TEST_PLAN = ([chain for chain in SIMULATED_CHAINS for _ in range(6)]
             + [(fault, None) for fault in [1, 2, 3, 4] for _ in range(5)]
             + [(0, None)] * 6 + [(UNSEEN_FAULT, None)] * 6)

N_APPROVED_FLIGHTS = 30
N_TREND_FLIGHTS = 12
AGEING_PER_FLIGHT = 0.01
LONG_FLIGHTS = [(0, 9001), (0, 9002), (3, 9003)]                            # (fault, seed)
CHARGE_FLIGHTS = [(0, 1.0, 9101), (0, 0.8, 9102), (0, 0.65, 9103), (0, 0.62, 9104), (1, 0.65, 9105),
                  (3, 0.7, 9106), (2, 0.75, 9107), (0, 0.45, 9108), (1, 0.45, 9109)]    # (fault, charge, seed)


def random_flight(index: int, fault: int, secondary_fault: int | None, seed: int) -> VirtualSensor:
    """A flight with the duration and charge drawn for this index, ending at the voltage cutoff."""
    charge = float(CHARGES[index])
    duration = min(int(DURATIONS[index]), cutoff_time(charge))
    return VirtualSensor(fault, duration, seed=seed, secondary_fault=secondary_fault, initial_charge=charge)


def record_flight(sensor: VirtualSensor) -> pd.DataFrame:
    values = np.array([line.split(",") for line in sensor.lines()], float)
    return build_flight_frame(values[:, 0] / 1e6, values[:, 1:])


def learn_from_approved_flights(bundle: ModelBundle) -> DynamicBayesNet:
    """The DBN after learning from the training flights plus N_APPROVED_FLIGHTS separate ones."""
    df = load_dataset(DATASET_PATH)
    training_ids, _, _ = split_by_flight(df)
    records = records_from_labels(df[df["flight_id"].isin(training_ids)], bundle.fault_codes)
    first_seed = 5000
    rng = np.random.default_rng(first_seed)
    for i in range(N_APPROVED_FLIGHTS):
        kind = rng.choice(["chain", "single", "healthy"], p=[0.5, 0.3, 0.2])
        fault, secondary_fault = 0, None
        if kind == "chain":
            fault, secondary_fault = SIMULATED_CHAINS[int(rng.integers(len(SIMULATED_CHAINS)))]
        elif kind == "single":
            fault = int(rng.integers(1, 5))
        sensor = random_flight(100 + i, fault, secondary_fault, first_seed + i)
        records.append({"duration_s": sensor.duration_s, "onsets": sensor.onsets()})
    return copy.deepcopy(bundle.dbn).learn_transitions(records)


# ---------------------------------------------------------------- unseen flights
def replay_live(bundle: ModelBundle, df: pd.DataFrame, standardized: np.ndarray,
                residuals: np.ndarray) -> tuple[LiveRootCause, list[dict]]:
    """Feed the flight to the live tracker second by second."""
    tracker = LiveRootCause(bundle)
    decisions = []
    for i, (t, measured) in enumerate(zip(df["flight_time_s"].values, df[SENSORS].values)):
        row = tracker.step(t, standardized[i:i + 1], measured, residuals[i])
        decisions.append({"t": t, "dbn": row["root_cause"], "rules": row["rule_root"],
                          "n_active": len(tracker.dbn_active)})
    return tracker, decisions


def chain_decision_delay(decisions: list[dict], method: str, sensor: VirtualSensor) -> float:
    """Seconds from the start of the secondary fault until the correct chain was reported."""
    if not sensor.secondary_fault:
        return np.nan
    return next((d["t"] - sensor.secondary_onset_s for d in decisions
                 if d[method] == sensor.fault and d["n_active"] >= 2), np.nan)


def evaluate_flight(index: int, bundle: ModelBundle, approved_dbn: DynamicBayesNet) -> tuple[dict, FlightAnalysis]:
    """Results of one flight of TEST_PLAN (a row of validation_results.csv) and its analysis."""
    fault, secondary_fault = TEST_PLAN[index]
    sensor = random_flight(index, fault, secondary_fault, seed=1000 + index)
    df = record_flight(sensor)
    analysis = analyze_flight(df, bundle)
    residuals = bundle.regression.residuals(df)
    standardized = standardized_features(df, residuals, bundle.health_index).values
    tracker, decisions = replay_live(bundle, df, standardized, residuals.values)

    starts, counts = step_starts(df["flight_time_s"].values)
    flags = analysis.history[[f"fdi_{flag}" for flag in FLAGS]].values
    smoothed = approved_dbn.smooth(mean_per_step(bundle.root_cause.weights(standardized), starts, counts),
                                   any_per_step(flags, starts))
    _, p_root_approved = approved_dbn.summarize(smoothed[-1])

    is_unseen, live_root = fault == UNSEEN_FAULT, decisions[-1]["dbn"]
    if is_unseen:
        kind, expected = "unseen", set()
        rules_correct = analysis.chain is None and analysis.unknown is not None
        dbn_correct = analysis.unknown is not None
        live_correct = tracker.unknown_since is not None and live_root is None
    else:
        kind = "chain" if secondary_fault else "single" if fault else "healthy"
        expected = {code for code in (fault, secondary_fault) if code}
        rules_root = analysis.chain.root if analysis.chain else 0
        rules_correct = rules_root == fault and analysis.unknown is None
        dbn_correct = analysis.dbn.root == (fault or None) and set(analysis.dbn.active) == expected
        live_correct = live_root == (fault or None) and tracker.unknown_since is None

    p_root = np.array(list(analysis.dbn.p_root.values()))
    truth = np.array([code == fault for code in bundle.fault_codes], float)
    labels = [label for code, label in analysis.confidence.items() if code in expected]
    return {
        "kind": kind, "primary": fault, "secondary": secondary_fault or 0,
        "rules_active_correct": set(analysis.onsets) == expected,
        "rules_root_correct": rules_correct,
        "dbn_active_correct": is_unseen or set(analysis.dbn.active) == expected,
        "dbn_root_correct": dbn_correct,
        "dbn_fleet_root_correct": not expected or bundle.fault_codes[int(np.argmax(p_root_approved))] == fault,
        "live_root_correct": live_correct,
        "brier_training": float(((p_root - truth) ** 2).sum()) if expected else np.nan,
        "brier_fleet": float(((p_root_approved - truth) ** 2).sum()) if expected else np.nan,
        "fdi_supported": sum("high" in label for label in labels), "confirmed": len(labels),
        "false_mismatch": bool(analysis.mismatches) and not is_unseen,
        "false_unknown": analysis.unknown is not None and not is_unseen,
        "live_dbn_decision_s": chain_decision_delay(decisions, "dbn", sensor),
        "live_rules_decision_s": chain_decision_delay(decisions, "rules", sensor),
        "pcmci_links": len(analysis.causal_links),
    }, analysis


def report_links(bundle: ModelBundle, approved_dbn: DynamicBayesNet, report: TextReport) -> None:
    names, actual = bundle.fault_names, set(SIMULATED_CHAINS)
    for source, links in [("training data", bundle.root_cause.links),
                          ("training + 30 approved flights", approved_dbn.links)]:
        found = set(links)
        report.write(f"\nLinks learned from the data ({source}): {len(found & actual)}/{len(actual)} real chains "
                     f"found, {len(found - actual)} false links")
        for (cause, effect), link in sorted(links.items(), key=lambda item: item[1]["p"]):
            verdict = "real" if (cause, effect) in actual else "FALSE"
            report.write(f"  {names[cause]:36s} -> {names[effect]:36s} {link['flights']:2d} flights, "
                         f"p = {link['p']:.1e}  [{verdict}]")
        for cause, effect in sorted(actual - found):
            report.write(f"  missed: {names[cause]} -> {names[effect]}")


def report_accuracy(results: pd.DataFrame, report: TextReport) -> None:
    for kind, group in results.groupby("kind", sort=False):
        n, total = len(group), group.sum(numeric_only=True)
        report.write(f"\n{kind} flights ({n}):",
                     f"  Root cause correct  rules {total.rules_root_correct:.0f}/{n} | DBN {total.dbn_root_correct:.0f}/{n}"
                     f" | DBN + approved flights {total.dbn_fleet_root_correct:.0f}/{n}"
                     f" | real time {total.live_root_correct:.0f}/{n}")
        if kind != "unseen":
            report.write(f"  Active faults       rules {total.rules_active_correct:.0f}/{n} | "
                         f"DBN {total.dbn_active_correct:.0f}/{n}",
                         f"  False mismatch {total.false_mismatch:.0f}/{n} | "
                         f"false unknown {total.false_unknown:.0f}/{n}")
        if kind in ("single", "chain"):
            report.write(f"  Physical FDI support: {total.fdi_supported:.0f}/{total.confirmed:.0f} confirmed faults",
                         f"  Brier P(root)       training data {group.brier_training.mean():.3f} | "
                         f"+ approved flights {group.brier_fleet.mean():.3f}")
        if kind == "chain":
            report.write(f"  Real-time chain decision after the secondary fault starts (median): "
                         f"DBN {group.live_dbn_decision_s.median():.0f} s, "
                         f"rules {group.live_rules_decision_s.median():.0f} s")


def report_chain_probabilities(bundle: ModelBundle, approved_dbn: DynamicBayesNet, report: TextReport) -> None:
    names = bundle.fault_names
    report.write("\nChain probability (real chains): training data -> training + 30 approved flights")
    for cause, effect in SIMULATED_CHAINS:
        report.write(f"  {names[cause]:36s} -> {names[effect]:36s} {bundle.dbn.chain_probability(cause, effect):.2f}"
                     f" -> {approved_dbn.chain_probability(cause, effect):.2f}")


# ---------------------------------------------------------------- trend, training range, PCMCI+
def report_trend(bundle: ModelBundle, report: TextReport) -> None:
    report.write("\n=== Trend across flights (Mann-Kendall) ===")
    random_charges = CHARGES[150:150 + N_TREND_FLIGHTS]
    full_charges = np.ones(N_TREND_FLIGHTS)
    for title, ageing_step, charges in [
            ("12 flights, ageing battery, always fully charged", AGEING_PER_FLIGHT, full_charges),
            ("12 flights, ageing battery, varying charge", AGEING_PER_FLIGHT, random_charges),
            ("12 healthy flights, varying charge", 0.0, random_charges)]:
        summaries = []
        for i, charge in enumerate(charges):
            ageing = (1, ageing_step * i) if ageing_step else None
            df = record_flight(VirtualSensor(0, seed=8000 + i, ageing=ageing, initial_charge=charge))
            summaries.append(summarize_flight(bundle.fdi.indicators(df, bundle.regression.residuals(df))))
        history = pd.DataFrame(summaries)
        trend = analyze_trend(history).set_index("indicator")
        rising = trend.index[trend["is_rising"]]
        text = f"  {title}: rising indicators: {', '.join(rising) or 'none'}"
        first_detection = next((n for n in range(MIN_TREND_FLIGHTS, N_TREND_FLIGHTS + 1)
                                if analyze_trend(history.head(n)).set_index("indicator").loc["dR_ohm", "is_rising"]), None)
        if first_detection:
            text += f" | resistance rise first significant at flight {first_detection}"
        report.write(text)
        if "dR_ohm" in rising:
            resistance = trend.loc["dR_ohm"]
            report.write(f"    +{1000 * resistance['slope_per_flight']:.2f} mOhm per flight, about "
                         f"{resistance['flights_to_limit']:.0f} flights to the limit of 0.03 Ohm")


def monitor_flight(bundle: ModelBundle, sensor: VirtualSensor) -> pd.DataFrame:
    monitor = LiveMonitor(bundle)
    return pd.DataFrame([monitor.process(line) for line in sensor.lines()])


def describe_flight(fault: int, bundle: ModelBundle) -> str:
    return bundle.fault_names[fault] if fault else "healthy"


def named_alarms(rows: pd.DataFrame, bundle: ModelBundle) -> list[str] | str:
    codes = rows.loc[rows["state"].isin([YELLOW, RED]) & (rows["fault_code"] > 0), "fault_code"].unique()
    return sorted(bundle.fault_names[code] for code in codes) or "none"


def long_flight_summary(bundle: ModelBundle, fault: int, seed: int) -> str:
    """A flight 25% longer than any training flight: right inside the range, no decision outside."""
    duration = int(round(bundle.max_duration_s * 1.25))
    rows = monitor_flight(bundle, VirtualSensor(fault, duration, seed=seed))
    is_inside = rows["t_s"] <= bundle.max_duration_s
    inside, outside = rows[is_inside], rows.loc[~is_inside, "state"]
    states = ", ".join(f"{state} {count} s" for state, count in outside.value_counts().sort_index().items())
    return (f"  {describe_flight(fault, bundle):36s} in range: UNKNOWN {(inside['state'] == UNKNOWN).sum()} s, "
            f"named alarms {named_alarms(inside, bundle)} | out of range {len(outside)} s: {states}")


def charge_summary(bundle: ModelBundle, fault: int, charge: float, seed: int) -> str:
    duration = min(800, cutoff_time(charge))
    rows = monitor_flight(bundle, VirtualSensor(fault, duration, seed=seed, initial_charge=charge))
    return (f"  {100 * charge:3.0f}% {describe_flight(fault, bundle):36s} {duration:4d} s | "
            f"named alarms {named_alarms(rows, bundle)} | UNKNOWN {(rows['state'] == UNKNOWN).sum()} s | "
            f"OUT_OF_RANGE {(rows['state'] == OUT_OF_RANGE).sum()} s")


def main() -> None:
    bundle = ModelBundle.load()
    approved_dbn = learn_from_approved_flights(bundle)
    report = TextReport()
    report.write("=== Root cause analysis validation: complete model ===")
    report_links(bundle, approved_dbn, report)

    rows, analyses = zip(*(evaluate_flight(i, bundle, approved_dbn) for i in range(len(TEST_PLAN))))
    results = pd.DataFrame(rows)
    report_accuracy(results, report)
    report_chain_probabilities(bundle, approved_dbn, report)
    report_trend(bundle, report)

    longest = bundle.max_duration_s
    report.write(f"\n=== Rule for flights outside the training range: {int(round(longest * 1.25))} s flights "
                 f"(longest training flight {longest:.0f} s) ===")
    for fault, seed in LONG_FLIGHTS:
        report.write(long_flight_summary(bundle, fault, seed))
    low, high = bundle.initial_voltage_range
    report.write(f"\n=== Initial battery charge (initial voltage in training {low:.2f} - {high:.2f} V) ===")
    for fault, charge, seed in CHARGE_FLIGHTS:
        report.write(charge_summary(bundle, fault, charge, seed))

    n_recovered = sum(recovers_known_process(seed) for seed in range(50))
    report.write(f"\n=== PCMCI+ on a known process: exact graph recovered in {n_recovered}/50 runs ===",
                 f"Sensor links found in the simulated flights: {results['pcmci_links'].sum()} "
                 f"(the virtual sensor has no dynamic links between sensors)",
                 f"\n=== Fleet statistics ({len(analyses)} flights) ===",
                 fleet_statistics(list(analyses), bundle).to_string(index=False))

    ROOT_CAUSE_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(ROOT_CAUSE_DIR / "validation_results.csv", index=False)
    report.save(ROOT_CAUSE_DIR / "validation_report.txt")


if __name__ == "__main__":
    main()
