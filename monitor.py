"""
Real-time monitoring: read sensor lines, decide every second, show and record the result.

    python monitor.py                                          (virtual sensor, hidden random fault)
    python monitor.py --fault 3 --speed 50                     (propeller fault, 50 times faster)
    python monitor.py --freeze-sensor random                   (a random sensor freezes at a random second)
    python monitor.py --freeze-sensor current_A --freeze-at 200 --seed 7       (fixed and repeatable)
    python monitor.py --source serial --port COM3              (real STM32; /dev/ttyACM0 on Linux)
    python monitor.py --source file --file flight.csv --speed 50     (replay a recorded flight)

Requires outputs/models.joblib, so run train.py first. Every flight is saved to
recordings/flight_<date>.csv: raw measurements plus the decisions of the models. Once real flights
exist, these recordings can be labelled and become new training data.
"""

import argparse
import time
from collections.abc import Iterable, Iterator
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from fault_detection.alarm import (
    LOCKED_BY_TEMPERATURE,
    OUT_OF_RANGE,
    RED,
    UNKNOWN,
    YELLOW,
    load_maintenance_advice,
)
from fault_detection.live_monitor import LiveMonitor
from fault_detection.model_bundle import ModelBundle
from fault_detection.paths import RECORDINGS_DIR
from fault_detection.sensor_freeze import TIME_CHANNEL, load_freeze_limits
from fault_detection.virtual_sensor import (
    FAULT_NAMES,
    RANDOM,
    VirtualSensor,
    add_freeze_arguments,
    parse_charge,
    sensor_from_arguments,
)

STATUS_INTERVAL_S = 30


class ConsoleDisplay:
    """Prints a line when something changes, and a status line every STATUS_INTERVAL_S seconds."""

    def __init__(self, monitor: LiveMonitor):
        self.monitor = monitor
        self.fault_names = monitor.bundle.fault_names
        self.advice = load_maintenance_advice()
        self.last_alarm = None
        self.last_texts = {"mismatch": "", "early_suspicion": ""}
        self.last_root_cause = None
        self.last_frozen = ""

    def show(self, row: dict) -> None:
        self._show_frozen_sensors(row)
        self._show_status(row)
        self._show_change(row, "mismatch", "MISMATCH         ")
        self._show_change(row, "early_suspicion", "EARLY SUSPICION  watching: ")
        self._show_root_cause(row)

    def _show_frozen_sensors(self, row: dict) -> None:
        """Independent of the alarm state, so a locked RED alarm cannot hide it. Repeated with the status line."""
        frozen, is_status_time = row["frozen_sensors"], int(row["t_s"]) % STATUS_INTERVAL_S == 0
        if frozen and (frozen != self.last_frozen or is_status_time):
            print(f"[{row['t_s']:6.0f} s] {row['sensor_warning']}")
        for channel in filter(None, self.last_frozen.split(", ")):
            if channel not in frozen.split(", "):
                print(f"[{row['t_s']:6.0f} s] SENSOR RECOVERED: {channel}")
        self.last_frozen = frozen

    def _show_status(self, row: dict) -> None:
        state, code = alarm = row["state"], row["fault_code"]
        is_new = alarm != self.last_alarm
        if not is_new and int(row["t_s"]) % STATUS_INTERVAL_S != 0:
            return
        hi = f"HI {row['HI']:5.1f}" if np.isfinite(row["HI"]) else "HI    - "
        print(f"[{row['t_s']:6.0f} s] {state:12s} {hi}  {self._describe_alarm(state, code)}")
        if is_new and state in (YELLOW, RED) and code in self.advice:
            risk, advice = self.advice[code]
            print(f"          possible risk: {risk}\n          advice       : {advice}")
        self.last_alarm = alarm

    def _describe_alarm(self, state: str, code: int) -> str:
        if state == OUT_OF_RANGE:
            return "outside the training range, no decision is made"
        if code in self.fault_names:
            return self.fault_names[code]
        # Code 0 in an alarm: a purely thermal alarm, or a deviation no known fault explains.
        if state == RED and self.monitor.alarm.lock_reason == LOCKED_BY_TEMPERATURE:
            return "Temperature limit exceeded"
        if state == YELLOW and self.monitor.has_thermal_warning:
            return "Temperature is approaching the limit"
        return "Unknown fault" if state in (YELLOW, RED, UNKNOWN) else ""

    def _show_change(self, row: dict, column: str, label: str) -> None:
        text = row.get(column, "")
        if text and text != self.last_texts[column]:
            print(f"[{row['t_s']:6.0f} s] {label}{text}")
        self.last_texts[column] = text

    def _show_root_cause(self, row: dict) -> None:
        text, root, is_unknown = row.get("root_explanation", ""), row.get("root_cause"), row.get("unknown")
        # The probabilities in the text change every few seconds; only a new conclusion is shown.
        conclusion = (root, is_unknown, "Resulting faults" in text)
        if not text or conclusion == self.last_root_cause:
            return
        confidence = row.get("root_confidence", "")
        # The DBN already mentions its probability in the text.
        suffix = f" (confidence: {confidence})" if confidence and not confidence.startswith("P") else ""
        print(f"[{row['t_s']:6.0f} s] ROOT CAUSE       {text}{suffix}")
        if root in self.advice and not is_unknown:
            print(f"          advice       : fix the root cause first. {self.advice[root][1]}")
        self.last_root_cause = conclusion


def find_recording(name: Path) -> Path:
    """The path itself, or the same path inside recordings/."""
    for candidate in (name, RECORDINGS_DIR / name):
        if candidate.exists():
            return candidate
    raise SystemExit(f"{name} not found (recordings/ was searched as well).")


def describe_freeze_detection(sensor: VirtualSensor, rows: list[dict]) -> str:
    """Was the simulated freeze noticed? Empty if nothing froze before the flight was stopped."""
    channel, start = sensor.freeze_channel, sensor.freeze_start_s
    frozen_readings = rows[start:] if channel else []
    if not frozen_readings:
        return ""
    noticed = next((row for row in frozen_readings if channel in row["frozen_sensors"].split(", ")), None)
    if noticed:
        return f"{channel} froze at second {start}, the monitor noticed it {noticed['t_s'] - start:.0f} s later."
    needed = 2 if channel == TIME_CHANNEL else load_freeze_limits()[channel].window_s
    if len(frozen_readings) < needed:
        return f"{channel} froze at second {start}, but the flight ended before a freeze can be recognised."
    return f"{channel} froze at second {start}, the monitor did not notice it."


def pace(lines: Iterable[str], speed: float) -> Iterator[str]:
    """Deliver the lines at `speed` lines per second (the STM32 sends one); 0 means no waiting."""
    for line in lines:
        if speed > 0:
            time.sleep(1 / speed)
        yield line


def file_lines(path: Path) -> Iterator[str]:
    """Data lines of a recording made by generate_recording.py; the header is skipped."""
    with open(path, encoding="utf-8") as f:
        yield from (line for line in f if line[:1].isdigit())


def serial_lines(port: str, baud: int) -> Iterator[str]:
    import serial  # only needed with the real board

    with serial.Serial(port, baud, timeout=2) as connection:
        while True:
            yield connection.readline().decode("ascii", errors="ignore")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monitor a flight in real time.")
    parser.add_argument("--source", choices=["virtual", "serial", "file"], default="virtual")
    parser.add_argument("--file", type=Path, help="recording to replay (--source file)")
    parser.add_argument("--port", default="COM3", help="serial port (--source serial)")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed, 0: no waiting (virtual, file)")
    virtual = parser.add_argument_group("virtual sensor")
    virtual.add_argument("--fault", default=RANDOM, choices=[RANDOM, *map(str, FAULT_NAMES)], help="fault code")
    virtual.add_argument("--secondary", type=int, help="fault triggered by the primary fault (1-4)")
    add_freeze_arguments(virtual)
    virtual.add_argument("--duration", type=int, default=600, help="flight duration (s)")
    virtual.add_argument("--charge", type=parse_charge, default=1.0, help="initial battery charge 0-1 or 'random'")
    args = parser.parse_args()
    if args.source == "file" and args.file is None:
        parser.error("--source file requires --file")
    return args


def main() -> None:
    args = parse_arguments()
    sensor = None
    if args.source == "virtual":
        sensor = sensor_from_arguments(args)
        lines = pace(sensor.lines(), args.speed)
    elif args.source == "file":
        lines = pace(file_lines(find_recording(args.file)), args.speed)
    else:
        lines = serial_lines(args.port, args.baud)

    monitor = LiveMonitor(ModelBundle.load())
    display = ConsoleDisplay(monitor)
    RECORDINGS_DIR.mkdir(exist_ok=True)
    recording_path = RECORDINGS_DIR / f"flight_{datetime.now():%Y%m%d_%H%M%S}.csv"
    rows = []
    print(f"Monitoring started. Recording file: {recording_path}  (Ctrl+C to stop)")
    try:
        for line in lines:
            row = monitor.process(line)
            if row is not None:
                rows.append(row)
                display.show(row)
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        truth = sensor.truth_columns() if sensor else {}
        pd.DataFrame(rows).assign(**truth).to_csv(recording_path, index=False)
        print(f"{len(rows)} seconds recorded to {recording_path}. Damaged lines: {monitor.damaged_lines}")
        if sensor is not None:
            print(sensor.describe_truth())
            print(describe_freeze_detection(sensor, rows))


if __name__ == "__main__":
    main()
