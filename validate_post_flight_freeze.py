"""
Freeze every sensor at random moments and compare the post-flight analysis with the live monitoring.

    python validate_post_flight_freeze.py                (8 flights of each kind, 2 random moments per sensor)
    python validate_post_flight_freeze.py --flights 4    (faster)

Uses the flights of validate_sensor_freeze.py: healthy, one fault, chained faults. Both sides only get
the raw sensor lines; what the simulator knows is used to check the results and nowhere else.

A true fault is "hidden" if it started after the freeze and cannot be judged without the sensor. Nobody
can name it then: the correct result is the true root cause among the visible faults, or none.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

import validate_sensor_freeze
from fault_detection.dataset import SENSORS, build_flight_frame
from fault_detection.flight_analysis import FlightAnalysis, analyze_flight
from fault_detection.live_monitor import LiveMonitor, parse_line
from fault_detection.model_bundle import ModelBundle
from fault_detection.sensor_freeze import freeze_warning, load_freeze_limits
from fault_detection.sensor_mask import SensorMask
from fault_detection.virtual_sensor import EARLIEST_RANDOM_FREEZE_S, RANDOM_FREEZE_BEFORE_END_S, VirtualSensor
from validate_sensor_freeze import DURATION_S, FIRST_SEED, KINDS, copy_monitor, load_bundle

MAX_ONSET_ERROR_S = 3


def analyze_lines(lines: list[str], bundle: ModelBundle) -> FlightAnalysis:
    parsed = [parse_line(line) for line in lines]
    return analyze_flight(build_flight_frame(np.array([t_us for t_us, _ in parsed]) / 1e6,
                                             np.array([values for _, values in parsed])), bundle)


def visible_root(sensor: VirtualSensor, channel: str | None, start: float, bundle: ModelBundle) -> tuple[int | None, bool]:
    """The root cause that can be known, and whether a true fault is hidden by the frozen sensor."""
    onsets = sensor.onsets()
    judged = SensorMask(bundle, (channel,)).is_judged if channel else np.ones(len(bundle.fault_codes), bool)
    visible = [code for code, onset in onsets.items() if judged[bundle.fault_codes.index(code)] or onset < start]
    return min(visible, key=onsets.get, default=None), len(visible) < len(onsets)


def is_freeze_found(analysis: FlightAnalysis, channel: str | None, start: float) -> bool:
    """Exactly the true freeze. Readings before it can equal the frozen value by chance, so it may seem earlier."""
    if channel is None:
        return not analysis.freezes
    return ([(freeze.channel, freeze.end_s) for freeze in analysis.freezes] == [(channel, None)]
            and 0 <= start - round(analysis.freezes[0].start_s) <= MAX_ONSET_ERROR_S)


def examine_flight(job: tuple[str, int, int | None, int], n_random: int) -> list[dict]:
    """One row for the flight without a freeze and one for every freeze."""
    bundle = validate_sensor_freeze._bundle
    kind, fault, secondary, seed = job

    def simulate(channel: str | None = None, start: int | None = None) -> VirtualSensor:
        return VirtualSensor(fault, DURATION_S, channel, start, seed, secondary)

    def compare(monitor: LiveMonitor, sensor: VirtualSensor, first: int) -> dict:
        lines = list(sensor.lines())
        for line in lines[first:]:
            row = monitor.process(line)
        analysis = analyze_lines(lines, bundle)
        channel, start = sensor.freeze_channel, sensor.freeze_start_s
        root, is_hidden = visible_root(sensor, channel, start, bundle)
        names = [bundle.fault_names[code] for code in analysis.not_judged]
        return {"kind": kind, "fault": fault, "secondary": secondary, "seed": seed, "sensor": channel or "no freeze",
                "start_s": start, "expected_root": root, "is_hidden": is_hidden,
                "root": analysis.dbn.root, "live_root": row["root_cause"],
                "is_root_correct": analysis.dbn.root == root and analysis.unknown is None,
                "is_live_root_correct": row["root_cause"] == root,
                "is_same_root": analysis.dbn.root == row["root_cause"],
                "is_same_confirmed": set(analysis.onsets) == set(monitor.root_cause.confirmed),
                "is_freeze_correct": is_freeze_found(analysis, channel, start),
                "is_same_warning": freeze_warning(analysis.freezes, names) == row["sensor_warning"],
                "false_faults": len(set(analysis.onsets) - set(sensor.onsets())),
                "is_unknown": analysis.unknown is not None}

    rng = np.random.default_rng([seed, 3])
    latest = DURATION_S - RANDOM_FREEZE_BEFORE_END_S
    starts = {channel: rng.integers(EARLIEST_RANDOM_FREEZE_S, latest + 1, n_random).tolist() for channel in SENSORS}
    needed = {start for moments in starts.values() for start in moments}
    monitor, snapshots = LiveMonitor(bundle), {}
    for t, line in enumerate(simulate().lines()):
        if t in needed:
            snapshots[t] = copy_monitor(monitor)
        if t > max(needed):
            break
        monitor.process(line)
    rows = [compare(monitor, simulate(), t)]
    return rows + [compare(copy_monitor(snapshots[start]), simulate(channel, start), start)
                   for channel, moments in starts.items() for start in moments]


def run(n_flights: int, n_random: int, n_workers: int, initializer=load_bundle) -> pd.DataFrame:
    jobs = [(kind, *faults[i % len(faults)], FIRST_SEED + i) for i in range(n_flights) for kind, faults in KINDS.items()]
    with ProcessPoolExecutor(n_workers, initializer=initializer) as pool:
        flights = list(pool.map(partial(examine_flight, n_random=n_random), jobs))
    return pd.DataFrame([row for rows in flights for row in rows])


def summarize(results: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    checks = ["is_freeze_correct", "is_same_warning", "is_root_correct", "is_live_root_correct", "is_same_root",
              "is_same_confirmed", "is_hidden", "is_unknown"]
    groups = results.groupby(by, sort=False)
    return groups[checks].sum().assign(false_faults=groups["false_faults"].sum()).rename(
        columns=lambda name: name.removeprefix("is_")).assign(flights=groups.size())


def print_report(results: pd.DataFrame) -> None:
    with pd.option_context("display.width", 200, "display.max_rows", None, "display.max_columns", None):
        print(summarize(results, ["sensor", "kind"]).to_string(), "", sep="\n")
        frozen = results[results["sensor"] != "no freeze"]
        print("=== All freezes ===", summarize(frozen, "kind").to_string(), "", sep="\n")
        wrong = results[~(results["is_root_correct"] & results["is_same_root"])]
        print(f"=== Root cause wrong or different: {len(wrong)} ===")
        print(wrong[["kind", "fault", "secondary", "seed", "sensor", "start_s", "expected_root", "root",
                     "live_root"]].to_string(index=False))
    slowest = max(limit.window_s for limit in load_freeze_limits().values())
    print(f"\n(live reports a freeze after at most {slowest - 1} s; the report marks it from its first second)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare live monitoring and post-flight analysis with frozen sensors.")
    parser.add_argument("--flights", type=int, default=8, help="flights of each kind")
    parser.add_argument("--random", type=int, default=2, help="random moments per flight and sensor")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                        help="parallel processes; each one loads the models (about 1 GB)")
    args = parser.parse_args()
    print_report(run(args.flights, args.random, args.workers))


if __name__ == "__main__":
    main()
