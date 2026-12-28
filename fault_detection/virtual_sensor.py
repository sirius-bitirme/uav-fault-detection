"""
Virtual sensor: replaces the STM32 board until the hardware is available.

It emits exactly the line the board will send over the serial port every second:
    t_us,temperature_C,vibration_g,current_A,voltage_V,sound_dB
so the monitor cannot tell the two apart. The fault is hidden inside the sensor; the models never
import this module and only see measurements (or, in training, the labelled CSV).

Chained faults
A secondary fault develops through damage accumulation: as long as the severity of the primary fault
exceeds CHAIN_THRESHOLD, the secondary one grows in proportion to the excess,
    d(s2)/dt = k * max(s1(t) - CHAIN_THRESHOLD, 0)

Battery
V = OCV(SoC) - I * R(SoC) with I = P / V (constant throttle, constant power). With less charge the
open circuit voltage falls and the resistance rises, so the voltage drops quickly near the end.

Ageing
ageing=(code, level) adds a small constant fault for the whole flight. Raising the level from flight
to flight imitates degradation that is too slow to be visible within a single one.

Frozen sensor
freeze_channel repeats its last value from freeze_start_s on. Without a given second it is drawn at
random, so the detection is not only tried at one moment. The draw has its own random generator: a
seed gives the same flight with and without a frozen sensor.
"""

import argparse
from collections.abc import Iterator

import numpy as np

from fault_detection.dataset import SENSORS
from fault_detection.sensor_freeze import TIME_CHANNEL

# Physics of the simulated world: (cause, effect). Used only to generate data and to check what the
# model learned; the model itself has to discover these links from the labels.
SIMULATED_CHAINS = [(4, 2), (1, 2), (3, 2), (3, 4), (2, 4)]

UNSEEN_FAULT = 5        # never part of the training data
FAULT_NAMES = {
    0: "Normal",
    1: "Battery internal resistance increase",
    2: "Thermal stress in ESC and motor",
    3: "Propeller imbalance",
    4: "Phase resistance asymmetry",
    UNSEEN_FAULT: "Fault not in the training data: bearing wear (test only)",
}

RANDOM = "random"
RECORDING_HEADER = ",".join(["t_us", *SENSORS])

CHAIN_THRESHOLD = 0.2
POWER_W = 200.0                 # drawn at constant throttle
FULL_DISCHARGE_S = 1500.0       # time to use 100% of the charge
CUTOFF_VOLTAGE = 14.0           # the flight ends here (3.5 V per cell, 4S)
MIN_RANDOM_CHARGE = 0.6
EARLIEST_RANDOM_FREEZE_S = 30
RANDOM_FREEZE_BEFORE_END_S = 60


def healthy_voltage(t: float, initial_charge: float) -> float:
    """Noise-free voltage without a fault: the larger root of V^2 - E*V + P*R = 0."""
    charge = initial_charge - t / FULL_DISCHARGE_S
    open_circuit = 4 * (3.50 + 0.70 * charge - 0.15 * np.exp(-max(charge, 0.0) / 0.1))
    resistance = 0.012 * (1 + 1.5 * (1 - charge) ** 2)
    return (open_circuit + np.sqrt(max(open_circuit ** 2 - 4 * POWER_W * resistance, 0.0))) / 2


def cutoff_time(initial_charge: float) -> int:
    """Second at which a healthy battery reaches CUTOFF_VOLTAGE, i.e. when a real flight lands."""
    return next((t for t in range(0, 3600, 5) if healthy_voltage(t, initial_charge) <= CUTOFF_VOLTAGE), 3600)


def parse_charge(text: str) -> float | str:
    """Command line value of the initial charge: a number between 0 and 1, or 'random'."""
    return text if text == RANDOM else float(text)


def add_freeze_arguments(parser) -> None:
    """Command line options shared by monitor.py and generate_recording.py."""
    parser.add_argument("--freeze-sensor", "--freeze", dest="freeze_sensor", choices=[*SENSORS, TIME_CHANNEL, RANDOM],
                        help="channel that freezes during the flight; 'random' picks one of the sensors")
    parser.add_argument("--freeze-at", "--freeze-start", dest="freeze_at", type=int, metavar="SECOND",
                        help=f"second at which it freezes (default: random, from {EARLIEST_RANDOM_FREEZE_S} s "
                             f"to {RANDOM_FREEZE_BEFORE_END_S} s before the end)")
    parser.add_argument("--seed", type=int, help="fixed number to reproduce the same flight (with the same options)")


def sensor_from_arguments(args: argparse.Namespace, ageing: tuple[int, float] | None = None) -> "VirtualSensor":
    try:
        return VirtualSensor(args.fault, args.duration, args.freeze_sensor, args.freeze_at, args.seed,
                             args.secondary, ageing, args.charge)
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error


class VirtualSensor:
    def __init__(self, fault: int | str = RANDOM, duration_s: int = 600, freeze_channel: str | None = None,
                 freeze_start_s: int | None = None, seed: int | None = None, secondary_fault: int | None = None,
                 ageing: tuple[int, float] | None = None, initial_charge: float | str = 1.0):
        # The order of the random draws defines the flight that belongs to a seed; do not reorder.
        # Without a seed one is drawn, so that every flight can be repeated afterwards.
        self.seed = int(np.random.default_rng().integers(2 ** 31)) if seed is None else seed
        self.rng = np.random.default_rng(self.seed)
        self.duration_s = duration_s
        self.fault = int(self.rng.integers(0, 5)) if fault == RANDOM else int(fault)
        self.fault_onset_s = self.rng.uniform(120, 360)
        self.final_severity = self.rng.uniform(0.6, 1.0)
        self.growth_exponent = self.rng.uniform(1.0, 2.0)
        self.ambient_temperature = self.rng.uniform(15, 30)
        self.boot_time_us = int(self.rng.integers(1_000_000, 50_000_000))
        self._prepare_freeze(freeze_channel, freeze_start_s)
        self.ageing = ageing
        self.initial_charge = (float(self.rng.uniform(MIN_RANDOM_CHARGE, 1.0)) if initial_charge == RANDOM
                               else float(initial_charge))
        self.secondary_fault = secondary_fault or None
        self.secondary_onset_s: float | None = None
        if self.secondary_fault:
            self._prepare_secondary_fault()

    def _prepare_freeze(self, channel: str | None, start_s: int | None) -> None:
        self.freeze_channel: str | None = None
        self.freeze_start_s: int | None = None
        if channel is None:
            if start_s is not None:
                raise ValueError("A freeze time needs a sensor that freezes")
            return
        rng = np.random.default_rng([self.seed, 1])
        random_channel = SENSORS[rng.integers(len(SENSORS))]
        latest = self.duration_s - RANDOM_FREEZE_BEFORE_END_S
        if start_s is None:
            if latest < EARLIEST_RANDOM_FREEZE_S:
                raise ValueError(f"A random freeze time needs a flight of at least "
                                 f"{EARLIEST_RANDOM_FREEZE_S + RANDOM_FREEZE_BEFORE_END_S} s; give the second instead")
            start_s = int(rng.integers(EARLIEST_RANDOM_FREEZE_S, latest + 1))
        elif not 0 <= start_s < self.duration_s:
            raise ValueError(f"The freeze time must be between 0 and {self.duration_s - 1} s")
        self.freeze_channel = random_channel if channel == RANDOM else channel
        self.freeze_start_s = start_s

    def _prepare_secondary_fault(self) -> None:
        if self.fault == 0 or self.secondary_fault == self.fault:
            raise ValueError("A secondary fault needs a different primary fault")
        self.fault_onset_s = self.rng.uniform(120, 200)        # early enough for the chain to develop
        final_severity = self.rng.uniform(0.6, 1.0)
        excess = np.maximum([self.severity(t) - CHAIN_THRESHOLD for t in range(self.duration_s)], 0)
        damage = np.cumsum(excess)
        self.secondary_severity = final_severity * damage / damage[-1]
        self.secondary_onset_s = float(np.argmax(excess > 0))

    def severity(self, t: float) -> float:
        """Severity of the primary fault, growing from 0 at its onset to final_severity."""
        if self.fault == 0 or t < self.fault_onset_s:
            return 0.0
        progress = (t - self.fault_onset_s) / (self.duration_s - self.fault_onset_s)
        return self.final_severity * min(progress, 1.0) ** self.growth_exponent

    def measure(self, t: int) -> list[float]:
        """Measurement in second t: healthy physics first, then the traces of the faults."""
        noise = self.rng.normal
        clean_voltage = healthy_voltage(t, self.initial_charge)
        voltage = clean_voltage + noise(0, 0.03)
        current = POWER_W / clean_voltage + noise(0, 0.25)
        heating = (45 - self.ambient_temperature) * (1 - np.exp(-t / 150))
        temperature = self.ambient_temperature + heating + noise(0, 0.3)
        vibration = 0.30 + noise(0, 0.02)
        sound = 78 + noise(0, 0.6)

        values = [temperature, vibration, current, voltage, sound]
        self._add_fault_trace(values, self.fault, self.severity(t))
        if self.secondary_fault:
            self._add_fault_trace(values, self.secondary_fault, float(self.secondary_severity[t]))
        if self.ageing:
            self._add_fault_trace(values, *self.ageing)
        return values

    def _add_fault_trace(self, values: list[float], fault: int, severity: float) -> None:
        """Add the effect of a fault to [temperature, vibration, current, voltage, sound] in place."""
        noise = self.rng.normal
        s = severity
        if fault == 1:                      # battery resistance: voltage drops and fluctuates
            values[3] += -1.3 * s ** 1.3 + noise(0, 0.09) * s
            values[2] += 1.3 * s
            values[0] += 1.5 * s
        elif fault == 2:                    # thermal stress: higher equilibrium temperature and current
            values[0] += 30 * s
            values[2] += 1.6 * s
            values[3] -= 0.15 * s
        elif fault == 3:                    # propeller imbalance: vibration and sound
            values[1] += 0.9 * s + noise(0, 0.08) * s
            values[4] += 6 * s
            values[2] += 0.8 * s
        elif fault == 4:                    # phase asymmetry: current ripple and heating
            values[2] += 0.6 * s + noise(0, 0.9) * s
            values[1] += 0.12 * s + noise(0, 0.04) * s
            values[0] += 10 * s
            values[4] += 2 * s
        elif fault == UNSEEN_FAULT:         # bearing wear: erratic vibration and sound, similar means
            values[1] += 0.05 * s + noise(0, 0.25) * s
            values[4] += noise(0, 2.5) * s
            values[0] += 3 * s

    def lines(self) -> Iterator[str]:
        """The lines the STM32 would send, one per second."""
        frozen: tuple[int, list[float]] | None = None
        for t in range(self.duration_s):
            t_us = self.boot_time_us + t * 1_000_000 + int(self.rng.integers(-50, 50))
            values = self.measure(t)
            if self.freeze_channel and t >= self.freeze_start_s:
                if frozen is None:
                    frozen = (t_us, list(values))
                if self.freeze_channel == TIME_CHANNEL:
                    t_us, values = frozen
                else:
                    channel = SENSORS.index(self.freeze_channel)
                    values[channel] = frozen[1][channel]
            temperature, vibration, current, voltage, sound = values
            yield f"{t_us},{temperature:.2f},{vibration:.3f},{current:.2f},{voltage:.3f},{sound:.1f}"

    def onsets(self) -> dict[int, float]:
        """Ground truth: fault code -> start second, oldest first."""
        onsets = {}
        if self.fault:
            onsets[self.fault] = self.fault_onset_s
        if self.secondary_fault:
            onsets[self.secondary_fault] = self.secondary_onset_s
        return onsets

    def truth_columns(self) -> dict[str, object]:
        """Ground truth as constant columns of a recording, so the summary also works when it is replayed."""
        return {"sim_faults": ";".join(f"{code}:{start:.0f}" for code, start in self.onsets().items()),
                "sim_freeze_sensor": self.freeze_channel or "", "sim_freeze_s": self.freeze_start_s,
                "sim_charge": round(self.initial_charge, 2), "sim_seed": self.seed}

    def describe_truth(self) -> str:
        """Ground truth for the operator, shown after the flight."""
        charge = f"\nInitial battery charge: {100 * self.initial_charge:.0f}%\nSeed: {self.seed}"
        if self.freeze_channel:
            charge = f"\nFrozen sensor: {self.freeze_channel}, started at second {self.freeze_start_s}" + charge
        if self.fault == 0:
            return "Actual condition: Normal (there was no fault)" + charge
        text = f"Actual condition: {FAULT_NAMES[self.fault]}, started at second {self.fault_onset_s:.0f}"
        if self.secondary_fault:
            text += (f"\nSecondary fault: {FAULT_NAMES[self.secondary_fault]}, started at second "
                     f"{self.secondary_onset_s:.0f} (root cause: {FAULT_NAMES[self.fault]})")
        return text + charge
