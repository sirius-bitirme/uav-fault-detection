"""
Generate an unlabelled flight recording: exactly the lines the STM32 would send, written to a file.

    python generate_recording.py --fault 3 --output propeller.csv
    python generate_recording.py --fault random --output hidden.csv
    python generate_recording.py --fault 0 --freeze-sensor random --output freeze.csv   (random sensor and second)
    python generate_recording.py --fault 0 --freeze-sensor current_A --freeze-at 200 --seed 7 --output freeze.csv
    python generate_recording.py --fault 4 --secondary 2 --output chain.csv      (chained fault)
    python generate_recording.py --fault 0 --ageing 1:0.08 --output flight_07.csv  (slow ageing)

Fault codes: 0 normal, 1 battery internal resistance, 2 thermal stress in ESC and motor,
3 propeller imbalance, 4 phase resistance asymmetry, 5 a fault that is not part of the training data.

The truth is written to a separate <output>_answer.txt, so the output of the monitor can be judged
before looking at it:  python monitor.py --source file --file propeller.csv --speed 50
"""

import argparse
from pathlib import Path

from fault_detection.paths import RECORDINGS_DIR
from fault_detection.virtual_sensor import (
    FAULT_NAMES,
    RANDOM,
    RECORDING_HEADER,
    add_freeze_arguments,
    parse_charge,
    sensor_from_arguments,
)


def parse_ageing(text: str) -> tuple[int, float]:
    code, level = text.split(":")
    return int(code), float(level)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an unlabelled flight recording.")
    parser.add_argument("--fault", default=RANDOM, choices=[RANDOM, *map(str, FAULT_NAMES)], help="fault code")
    parser.add_argument("--secondary", type=int, help="fault triggered by the primary fault (1-4)")
    parser.add_argument("--ageing", type=parse_ageing, metavar="CODE:LEVEL",
                        help="small constant fault during the whole flight, e.g. 1:0.08")
    parser.add_argument("--duration", type=int, default=600, help="flight duration (s)")
    parser.add_argument("--charge", type=parse_charge, default=1.0, help="initial battery charge 0-1 or 'random'")
    add_freeze_arguments(parser)
    parser.add_argument("--output", type=Path, default=Path("fault_recording.csv"),
                        help="relative paths are placed in recordings/")
    args = parser.parse_args()

    sensor = sensor_from_arguments(args, args.ageing)
    output = RECORDINGS_DIR / args.output           # an absolute path replaces the folder
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join([RECORDING_HEADER, *sensor.lines()]) + "\n", encoding="utf-8")

    answer = output.with_name(f"{output.stem}_answer.txt")
    answer.write_text(sensor.describe_truth() + "\n", encoding="utf-8")
    print(f"{args.duration} rows written to {output}.")
    print(f"The answer key is in {answer} (do not look before running monitor.py).")


if __name__ == "__main__":
    main()
