"""Frozen sensors from the raw line to the operator: warning, masking, recovery."""

import numpy as np
import pytest

from dashboard import browser_row
from fault_detection.alarm import INVALID, RED, YELLOW
from fault_detection.dataset import SENSORS, WINDOW_S, load_dataset, split_by_flight
from fault_detection.live_monitor import LiveMonitor
from fault_detection.paths import DATASET_PATH
from fault_detection.sensor_freeze import (
    MAX_FALSE_ALARMS_PER_HOUR,
    TIME_CHANNEL,
    FreezeDetector,
    FreezeLimit,
    false_alarms_per_hour,
    freeze_flags,
    load_freeze_limits,
    measure_freeze_limits,
)
from fault_detection.sensor_mask import SensorMask
from fault_detection.virtual_sensor import VirtualSensor
from monitor import ConsoleDisplay

BATTERY, THERMAL, PROPELLER, PHASE = 1, 2, 3, 4
SOUND = SENSORS.index("sound_dB")


@pytest.fixture(scope="module")
def dataset():
    return load_dataset(DATASET_PATH)


def run_live(bundle, sensor, change=lambda t, line: line):
    monitor = LiveMonitor(bundle)
    return monitor, [monitor.process(change(t, line)) for t, line in enumerate(sensor.lines())]


def first_warning(rows, channel):
    return next(row["t_s"] for row in rows if channel in row["frozen_sensors"].split(", "))


# ---------------------------------------------------------------- limits and detector
def test_stored_limits_are_the_ones_measured_on_healthy_flights(dataset):
    _, _, test_ids = split_by_flight(dataset)
    measured = measure_freeze_limits(dataset[(dataset["healthy"] == 1) & ~dataset["flight_id"].isin(test_ids)])
    assert measured == load_freeze_limits()
    for limit in measured.values():
        assert false_alarms_per_hour(limit.noise, limit.step, limit.window_s) <= MAX_FALSE_ALARMS_PER_HOUR


def test_no_false_freeze_in_the_whole_dataset(dataset):
    """Healthy and faulty rows, the locked test flights included."""
    assert not freeze_flags(dataset)["invalid"].any()


def test_a_coarse_sensor_needs_a_longer_window():
    assert false_alarms_per_hour(0.6, 0.1, 5) > MAX_FALSE_ALARMS_PER_HOUR > false_alarms_per_hour(0.6, 0.01, 5)


def test_warning_clears_only_after_the_window_is_free_of_frozen_values():
    detector = FreezeDetector({sensor: FreezeLimit(1.0, 0.1, 5) for sensor in SENSORS})
    history = []
    for t in range(60):
        values = [float(t)] * len(SENSORS)
        if 10 <= t < 30:
            values[SOUND] = 10.0
        history.append(dict(detector.step(float(t), values, is_clock_frozen=False)))
    assert history[13] == {} and history[14] == {"sound_dB": 10.0}
    assert history[29 + WINDOW_S - 1] == {"sound_dB": 10.0} and history[29 + WINDOW_S] == {}


# ---------------------------------------------------------------- live monitor
@pytest.mark.parametrize("fault", [0, PROPELLER], ids=["healthy", "faulty"])
@pytest.mark.parametrize("channel", SENSORS)
def test_every_frozen_sensor_is_reported(bundle, channel, fault):
    sensor = VirtualSensor(fault=fault, seed=11, duration_s=60, freeze_channel=channel, freeze_start_s=30)
    sensor.fault_onset_s = 5.0
    _, rows = run_live(bundle, sensor)
    assert first_warning(rows, channel) == pytest.approx(30 + load_freeze_limits()[channel].window_s - 1, abs=0.01)
    assert rows[-1]["sensor_warning"].startswith(f"SENSOR FROZEN: {channel} since second 30")
    assert {row["frozen_sensors"] for row in rows} == {"", channel}


def test_warning_is_not_hidden_by_a_locked_alarm(bundle, capsys):
    sensor = VirtualSensor(fault=PROPELLER, seed=11, duration_s=500, freeze_channel="sound_dB", freeze_start_s=450)
    monitor, display, rows = LiveMonitor(bundle), None, []
    display = ConsoleDisplay(monitor)
    for line in sensor.lines():
        rows.append(monitor.process(line))
        display.show(rows[-1])
    page_row = browser_row(monitor, rows[-1])
    assert rows[449]["state"] == RED and rows[449]["frozen_sensors"] == ""
    assert first_warning(rows, "sound_dB") == pytest.approx(456, abs=0.01)
    assert (rows[-1]["state"], rows[-1]["fault_code"], rows[-1]["root_cause"]) == (RED, PROPELLER, PROPELLER)
    assert "SENSOR FROZEN: sound_dB since second 450" in capsys.readouterr().out
    assert page_row["s"] == RED and page_row["frozen"] == ["sound_dB"] and page_row["since"] == [pytest.approx(450, abs=0.01)]


def test_fault_that_starts_after_the_freeze_is_still_found(bundle):
    sensor = VirtualSensor(fault=PROPELLER, seed=11, duration_s=500, freeze_channel="sound_dB", freeze_start_s=60)
    _, rows = run_live(bundle, sensor)
    assert sensor.fault_onset_s > 60
    assert rows[int(sensor.fault_onset_s) - 1]["state"] == INVALID
    assert (rows[-1]["state"], rows[-1]["fault_code"], rows[-1]["root_cause"]) == (RED, PROPELLER, PROPELLER)


def test_a_wild_frozen_value_creates_no_fault(bundle):
    """The sensor sticks at an extreme value: once it is reported, it must not count as a deviation."""
    def stick(t, line):
        return line.rsplit(",", 1)[0] + ",95.0" if t >= 60 else line
    monitor, rows = run_live(bundle, VirtualSensor(fault=0, seed=2, duration_s=120), stick)
    assert not {row["fault_code"] for row in rows} - {0}
    assert not {row["state"] for row in rows} & {YELLOW, RED}
    assert rows[-1]["HI"] == 100.0 and not monitor.root_cause.confirmed


def test_recovered_sensor_is_used_again(bundle, capsys):
    def stick(t, line):
        return line.rsplit(",", 1)[0] + ",78.0" if 40 <= t < 60 else line
    monitor, rows = run_live(bundle, VirtualSensor(fault=0, seed=2, duration_s=100), stick)
    display = ConsoleDisplay(monitor)
    for row in rows:
        display.show(row)
    assert rows[70]["state"] == INVALID and rows[-1]["state"] == "NORMAL"
    assert monitor.mask is None and "SENSOR RECOVERED: sound_dB" in capsys.readouterr().out


def test_frozen_clock_stops_every_decision(bundle):
    sensor = VirtualSensor(fault=0, seed=2, duration_s=60, freeze_channel=TIME_CHANNEL, freeze_start_s=30)
    monitor, rows = run_live(bundle, sensor)
    assert first_warning(rows, TIME_CHANNEL) == pytest.approx(30, abs=0.01)
    assert rows[-1]["state"] == INVALID and np.isnan(rows[-1]["HI"]) and "board clock" in rows[-1]["sensor_warning"]
    assert browser_row(monitor, rows[-1])["frozen"] == ["clock"]


# ---------------------------------------------------------------- mask
@pytest.mark.parametrize("lost, not_judged", [
    ("sound_dB", []), ("current_A", []), ("voltage_V", [BATTERY]), ("vibration_g", [PROPELLER]),
    ("temperature_C", [THERMAL, PHASE])])
def test_faults_without_their_main_sensor_are_not_judged(bundle, lost, not_judged):
    mask = SensorMask(bundle, (lost,))
    assert [code for code, is_judged in zip(bundle.fault_codes, mask.is_judged) if not is_judged] == not_judged


def test_lost_sensor_has_no_influence_on_distance_and_weights(bundle):
    mask, rng = SensorMask(bundle, ("sound_dB",)), np.random.default_rng(0)
    a = rng.normal(size=(1, 2 * len(SENSORS)))
    b = np.where(mask.lost, 1000.0, a)
    covariance = bundle.health_index.covariance
    kept = ~mask.lost
    difference = a[0, kept] - covariance.location_[kept]
    marginal = difference @ np.linalg.solve(covariance.covariance_[np.ix_(kept, kept)], difference)
    assert covariance.mahalanobis(mask.healthy_guess(b))[0] == pytest.approx(marginal)
    assert np.array_equal(mask.weights(a), mask.weights(b))


def test_traces_of_a_fault_that_cannot_be_judged_get_no_other_name(bundle):
    mask, codes = SensorMask(bundle, ("temperature_C",)), bundle.fault_codes

    def supported(fault):
        deviation = 0.8 * bundle.root_cause.signatures[:, codes.index(fault)][None]
        return [code for code, is_named in zip(codes, mask.is_supported(deviation)) if is_named]
    assert supported(THERMAL) == supported(PHASE) == []
    assert supported(PROPELLER) == [PROPELLER] and supported(BATTERY) == [BATTERY]
