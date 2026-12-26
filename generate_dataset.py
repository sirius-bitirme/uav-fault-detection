"""
Generate the synthetic, labelled training data. Only needed while there is no real flight data.

data/synthetic_flights_v5.csv is part of the repository, so this script documents how it was made and
allows changing it. The models never see this script or the virtual sensor, only the CSV.

Flight plan (141 flights, one row per second)
- 30 healthy flights. "Normal" has to be learned over both flight time and initial charge; with 15
  flights the region of long, fully charged flights was too sparse and caused a false battery alarm.
- 9 flights for every single fault.
- 15 flights for every chain of the simulated world. The links are learned from the data: with 5
  flights per chain none was significant, with 10 and variable durations two stayed at p = 0.055.

Durations vary between 8 and 15 minutes, otherwise "end of the flight" and "fault" could not be told
apart. A flight ends early when the voltage reaches 14.0 V. 40% start fully charged, the rest at 60 to
100%; the charge is not written to the CSV because it is unknown in a real flight as well.

Labels per row
- fault_1 ... fault_4 : is that fault present (0/1)? Several can be present at once.
- healthy             : 1 no fault, 0 at least one fault
- fault_class         : code of the oldest fault present (0 if none)
- fault_name          : names of the faults present ("A+B", "Normal" if none)
"""

import numpy as np
import pandas as pd

from fault_detection.dataset import SENSORS
from fault_detection.paths import DATASET_PATH
from fault_detection.virtual_sensor import FAULT_NAMES, MIN_RANDOM_CHARGE, SIMULATED_CHAINS, VirtualSensor, cutoff_time

FAULT_CODES = [1, 2, 3, 4]
FIRST_SEED = 20000                  # separate from the seeds used by validate_root_cause.py
MIN_DURATION_S, MAX_DURATION_S = 480, 900
FULL_CHARGE_SHARE = 0.4
FLIGHTS_PER_DAY = 8


def simulate_flight(flight_id: int, sensor: VirtualSensor, start_time: pd.Timestamp) -> pd.DataFrame:
    lines = np.array([line.split(",") for line in sensor.lines()], float)
    seconds = np.round((lines[:, 0] - lines[0, 0]) / 1e6)
    df = pd.DataFrame(lines[:, 1:], columns=SENSORS)
    df.insert(0, "flight_id", flight_id)
    df.insert(0, "timestamp", start_time + pd.to_timedelta(seconds, unit="s"))
    onsets = sensor.onsets()        # oldest first
    present = [[code for code, onset in onsets.items() if t >= onset] for t in range(len(df))]
    for code in FAULT_CODES:
        df[f"fault_{code}"] = [int(code in codes) for codes in present]
    df["healthy"] = [int(not codes) for codes in present]
    df["fault_class"] = [codes[0] if codes else 0 for codes in present]
    df["fault_name"] = ["+".join(FAULT_NAMES[code] for code in codes) or "Normal" for codes in present]
    return df


def generate() -> pd.DataFrame:
    plan = ([(0, None)] * 30 + [(code, None) for code in FAULT_CODES for _ in range(9)]
            + [chain for chain in SIMULATED_CHAINS for _ in range(15)])
    rng = np.random.default_rng(FIRST_SEED)
    rng.shuffle(plan)
    flights = []
    for i, (fault, secondary_fault) in enumerate(plan):
        day, slot = divmod(i, FLIGHTS_PER_DAY)
        start_time = pd.Timestamp("2026-12-01 09:00") + pd.Timedelta(days=day, minutes=50 * slot)
        duration = int(rng.integers(MIN_DURATION_S, MAX_DURATION_S + 1))
        charge = 1.0 if rng.random() < FULL_CHARGE_SHARE else float(rng.uniform(MIN_RANDOM_CHARGE, 1.0))
        sensor = VirtualSensor(fault, min(duration, cutoff_time(charge)), seed=FIRST_SEED + i,
                               secondary_fault=secondary_fault, initial_charge=charge)
        flights.append(simulate_flight(i + 1, sensor, start_time))
    return pd.concat(flights, ignore_index=True)


def main() -> None:
    df = generate()
    DATASET_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(DATASET_PATH, index=False)
    flights = df.groupby("flight_id")
    durations = flights.size()
    initial_voltage = df[flights.cumcount() < 5].groupby("flight_id")["voltage_V"].mean()
    print(f"{len(df)} rows, {flights.ngroups} flights -> {DATASET_PATH}")
    print(f"Flight durations: {durations.min()} - {durations.max()} s (mean {durations.mean():.0f} s)")
    print(f"Initial voltage: {initial_voltage.min():.2f} - {initial_voltage.max():.2f} V")
    print(flights["fault_name"].last().value_counts().to_string())


if __name__ == "__main__":
    main()
