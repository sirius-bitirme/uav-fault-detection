"""
Freeze every sensor at many moments of simulated flights and measure how fast it is reported.

    python validate_sensor_freeze.py                  (8 flights of each kind, 3 random moments per sensor)
    python validate_sensor_freeze.py --flights 4      (faster)

Kinds of flights: healthy, one fault, chained faults. Every flight first runs without a freeze. That run
shows when the yellow and the red alarm come, and it is the check for false warnings. The monitor
is then copied at every moment of interest and continues with one frozen sensor, so everything before
the freeze is identical and only the seconds until the detection are calculated again.

Results per freeze
  detected       the warning names this sensor; the delay counts from the first frozen second
  not measurable the flight ended before the sensor could repeat its value often enough
  missed         enough readings, but no warning
"""

import argparse
import copy
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from fault_detection.alarm import RED, YELLOW
from fault_detection.dataset import SENSORS
from fault_detection.live_monitor import LiveMonitor
from fault_detection.model_bundle import ModelBundle
from fault_detection.sensor_freeze import load_freeze_limits
from fault_detection.virtual_sensor import EARLIEST_RANDOM_FREEZE_S, RANDOM_FREEZE_BEFORE_END_S, VirtualSensor

DURATION_S = 600
FIRST_SEED = 20_000             # never used for training or tuning
KINDS = {
    "healthy": [(0, None)],
    "one fault": [(1, None), (2, None), (3, None), (4, None)],
    "chain": [(4, 2), (3, 1), (1, 2), (3, 2), (3, 4), (2, 4)],
}
RANDOM_MOMENT = "random"
MOMENTS = ["5 s", "15 s", "30 s", "before the fault", "during yellow", "after red", "30 s before end",
           "10 s before end", "3 s before end", RANDOM_MOMENT]
DETECTED, NOT_MEASURABLE, MISSED = "detected", "not measurable", "missed"
MAX_WAIT_S = 60                 # a freeze not reported by then counts as missed

_bundle: ModelBundle | None = None


def load_bundle() -> None:
    global _bundle
    _bundle = ModelBundle.load()


def copy_monitor(monitor: LiveMonitor) -> LiveMonitor:
    """Copy the state of the flight; the trained models are shared."""
    bundle = monitor.bundle
    shared = [bundle, *vars(bundle).values()]
    return copy.deepcopy(monitor, {id(part): part for part in shared})


def moments_of_flight(sensor: VirtualSensor, states: list[str], n_random: int, seed: int) -> list[tuple[str, int]]:
    """(name, second) of every freeze; moments that do not exist in this flight are left out."""
    moments = [("5 s", 5), ("15 s", 15), ("30 s", 30), ("30 s before end", DURATION_S - 30),
               ("10 s before end", DURATION_S - 10), ("3 s before end", DURATION_S - 3)]
    if sensor.fault:
        moments.append(("before the fault", int(sensor.fault_onset_s) - 10))
    if YELLOW in states:
        moments.append(("during yellow", states.index(YELLOW) + 3))
    if RED in states and states.index(RED) + 10 < DURATION_S:
        moments.append(("after red", states.index(RED) + 10))
    rng = np.random.default_rng([seed, 2])
    latest = DURATION_S - RANDOM_FREEZE_BEFORE_END_S
    return moments + [(RANDOM_MOMENT, int(t)) for t in rng.integers(EARLIEST_RANDOM_FREEZE_S, latest + 1, n_random)]


def freeze_and_watch(monitor: LiveMonitor, lines: list[str], channel: str, start: int) -> tuple[str, float, str, str]:
    """Result, delay, alarm state at the end of the observation, other sensors reported by mistake."""
    others: set[str] = set()
    row = {}
    for line in lines[start:start + MAX_WAIT_S]:
        row = monitor.process(line)
        reported = set(filter(None, row["frozen_sensors"].split(", ")))
        others |= reported - {channel}
        if channel in reported:
            return DETECTED, round(row["t_s"]) - start, row["state"], ", ".join(others)
    is_too_late = len(lines) - start < load_freeze_limits()[channel].window_s
    return NOT_MEASURABLE if is_too_late else MISSED, np.nan, row["state"], ", ".join(others)


def examine_flight(job: tuple[str, int, int | None, int], n_random: int) -> tuple[list[dict], int]:
    """All freezes of one flight, and the number of false warnings in the flight without a freeze."""
    kind, fault, secondary, seed = job

    def simulate(channel: str | None = None, start: int | None = None) -> VirtualSensor:
        return VirtualSensor(fault, DURATION_S, channel, start, seed, secondary)
    sensor = simulate()
    lines = list(sensor.lines())
    monitor, states, false_warnings = LiveMonitor(_bundle), [], 0
    snapshots = []
    for line in lines:
        snapshots.append(copy_monitor(monitor))
        row = monitor.process(line)
        states.append(row["state"])
        false_warnings += bool(row["frozen_sensors"])

    results = []
    for channel in SENSORS:
        for number, (moment, start) in enumerate(moments_of_flight(sensor, states, n_random, seed)):
            frozen_lines = list(simulate(channel, start).lines())
            assert frozen_lines[:start + 1] == lines[:start + 1]
            result, delay, state, others = freeze_and_watch(copy_monitor(snapshots[start]), frozen_lines, channel, start)
            results.append({"kind": kind, "fault": fault, "secondary": secondary, "seed": seed, "sensor": channel,
                            "moment": moment, "start_s": start, "state_before": states[start], "state": state,
                            "result": result, "delay_s": delay, "others": others})
    return results, false_warnings


def summarize(results: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    groups = results.groupby(by, sort=False)
    counts = groups["result"].value_counts().unstack(fill_value=0).reindex(
        columns=[DETECTED, MISSED, NOT_MEASURABLE], fill_value=0)
    table = counts.assign(trials=groups.size(), mean_delay_s=groups["delay_s"].mean().round(2),
                          worst_delay_s=groups["delay_s"].max())
    return table[["trials", DETECTED, MISSED, NOT_MEASURABLE, "mean_delay_s", "worst_delay_s"]]


def run(n_flights: int, n_random: int, n_workers: int, initializer=load_bundle) -> tuple[pd.DataFrame, int]:
    jobs = [(kind, *faults[i % len(faults)], FIRST_SEED + i) for i in range(n_flights) for kind, faults in KINDS.items()]
    with ProcessPoolExecutor(n_workers, initializer=initializer) as pool:
        flights = list(pool.map(partial(examine_flight, n_random=n_random), jobs))
    results = pd.DataFrame([result for freezes, _ in flights for result in freezes])
    return results, sum(false_warnings for _, false_warnings in flights)


def print_report(results: pd.DataFrame, false_warnings: int, n_flights: int) -> None:
    results = results.assign(moment=pd.Categorical(results["moment"], MOMENTS, ordered=True)).sort_values(
        "moment", kind="stable")
    with pd.option_context("display.width", 160, "display.max_rows", None, "display.max_columns", None):
        print("=== Every sensor and kind of flight ===", summarize(results, ["sensor", "kind"]), "", sep="\n")
        print("=== Moment of the freeze ===", summarize(results.astype({"moment": str}), "moment"), "", sep="\n")
        random = results[results["moment"] == RANDOM_MOMENT]
        print("=== Random moments only ===", summarize(random, ["sensor", "kind"]), "", sep="\n")
        for result in (MISSED, NOT_MEASURABLE):
            rows = results[results["result"] == result]
            print(f"=== {result}: {len(rows)} ===")
            if len(rows):
                print(rows.groupby(["sensor", "start_s"]).size().rename("trials").to_string())
    hours = len(KINDS) * n_flights * DURATION_S / 3600
    print(f"\nWrong sensor reported: {(results['others'] != '').sum()} of {len(results)}")
    print(f"False warnings without a freeze: {false_warnings} seconds in {hours:.1f} hours of flight")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the detection delay of frozen sensors.")
    parser.add_argument("--flights", type=int, default=8, help="flights of each kind")
    parser.add_argument("--random", type=int, default=3, help="random moments per flight and sensor")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                        help="parallel processes; each one loads the models (about 1 GB)")
    args = parser.parse_args()
    results, false_warnings = run(args.flights, args.random, args.workers)
    print_report(results, false_warnings, args.flights)


if __name__ == "__main__":
    main()
