"""Random freeze moments, the truth stored in recordings, and the summary built from them."""

import sys

import numpy as np
import pandas as pd
import pytest

import dashboard
import monitor
import validate_sensor_freeze
from fault_detection.dataset import SENSORS
from fault_detection.live_monitor import parse_line
from fault_detection.virtual_sensor import (
    EARLIEST_RANDOM_FREEZE_S,
    RANDOM,
    RANDOM_FREEZE_BEFORE_END_S,
    VirtualSensor,
)


# ---------------------------------------------------------------- simulator
def test_random_freeze_covers_the_allowed_range_and_every_sensor():
    sensors = [VirtualSensor(0, 120, RANDOM, seed=seed) for seed in range(400)]
    starts = {sensor.freeze_start_s for sensor in sensors}
    assert min(starts) == EARLIEST_RANDOM_FREEZE_S and max(starts) == 120 - RANDOM_FREEZE_BEFORE_END_S
    assert {sensor.freeze_channel for sensor in sensors} == set(SENSORS)


def test_seed_repeats_the_freeze_and_the_flight():
    first = VirtualSensor(3, 200, RANDOM, seed=7)
    again = VirtualSensor(3, 200, RANDOM, seed=7)
    assert (first.freeze_channel, first.freeze_start_s) == (again.freeze_channel, again.freeze_start_s)
    lines = list(first.lines())
    assert lines == list(again.lines())
    without_seed = VirtualSensor(3, 100)
    assert list(without_seed.lines()) == list(VirtualSensor(3, 100, seed=without_seed.seed).lines())


def test_freeze_changes_nothing_but_the_frozen_channel():
    sensor = VirtualSensor(3, 200, "voltage_V", seed=7)
    frozen, normal = ([parse_line(line) for line in s.lines()] for s in (sensor, VirtualSensor(3, 200, seed=7)))
    channel = SENSORS.index("voltage_V")
    for t, ((t_us, values), (expected_t_us, expected)) in enumerate(zip(frozen, normal)):
        assert t_us == expected_t_us
        if t > sensor.freeze_start_s:
            expected[channel] = normal[sensor.freeze_start_s][1][channel]
        assert values == expected


@pytest.mark.parametrize("arguments", [
    {"freeze_channel": None, "freeze_start_s": 50}, {"freeze_channel": RANDOM, "duration_s": 80},
    {"freeze_channel": "sound_dB", "freeze_start_s": 600}, {"freeze_channel": "sound_dB", "freeze_start_s": -1}])
def test_impossible_freeze_is_rejected(arguments):
    with pytest.raises(ValueError):
        VirtualSensor(0, **arguments)


# ---------------------------------------------------------------- monitor.py
def run_monitor(bundle, monkeypatch, tmp_path, *options):
    monkeypatch.setattr(monitor, "RECORDINGS_DIR", tmp_path)
    monkeypatch.setattr(monitor.ModelBundle, "load", staticmethod(lambda: bundle))
    monkeypatch.setattr(sys, "argv", ["monitor.py", "--fault", "0", "--speed", "0", *options])
    monitor.main()


def test_monitor_records_the_freeze_and_summarizes_it(bundle, monkeypatch, tmp_path, capsys):
    run_monitor(bundle, monkeypatch, tmp_path, "--duration", "60", "--freeze-sensor", "sound_dB",
                "--freeze-at", "40", "--seed", "5")
    assert "sound_dB froze at second 40, the monitor noticed it 6 s later." in capsys.readouterr().out
    recording = pd.read_csv(next(tmp_path.glob("*.csv")))
    assert recording[["sim_freeze_sensor", "sim_freeze_s", "sim_seed"]].iloc[0].tolist() == ["sound_dB", 40, 5]


def test_freeze_too_close_to_the_end_is_not_called_missed():
    sensor = VirtualSensor(0, 60, "sound_dB", 56, seed=1)
    rows = [{"t_s": float(t), "frozen_sensors": ""} for t in range(60)]
    assert "ended before" in monitor.describe_freeze_detection(sensor, rows)
    assert "did not notice" in monitor.describe_freeze_detection(VirtualSensor(0, 60, "sound_dB", 40, seed=1), rows)
    assert monitor.describe_freeze_detection(sensor, rows[:30]) == ""           # stopped before the freeze


# ---------------------------------------------------------------- dashboard
@pytest.fixture
def fly(bundle, monkeypatch, tmp_path):
    monkeypatch.setattr(dashboard, "RECORDINGS_DIR", tmp_path)

    def run(options, stop_after=None):
        flight = dashboard.Flight(bundle, {"speed": 0, **options})
        if stop_after:
            flight.lines = (line for _, line in zip(range(stop_after), flight.lines))
        flight.run()
        assert flight.error == ""
        return flight
    return run


def test_replayed_simulation_has_the_same_summary(fly):
    live = fly({"fault": "0", "freeze": "random", "freezeAt": "50"}, stop_after=70)
    truth = live.truth()
    assert truth["freeze"] == [live.sensor.freeze_channel, 50]
    replay = fly({"source": "file", "file": live.recording_name})
    assert replay.truth() == truth
    assert replay.duration_s == live.duration_s == 70


def test_events_after_an_early_stop_are_not_part_of_the_truth(fly):
    flight = fly({"fault": "3", "freeze": "sound_dB", "freezeAt": "50"}, stop_after=20)
    assert flight.truth()["onsets"] == [] and flight.truth()["freeze"] is None


def test_recordings_of_real_flights_have_no_truth(fly, tmp_path):
    (tmp_path / "raw.csv").write_text("t_us\n" + "\n".join(VirtualSensor(0, 30, seed=1).lines()), encoding="utf-8")
    flight = fly({"source": "file", "file": "raw.csv"})
    assert flight.truth() is None and flight.duration_s == 30


def test_duration_comes_from_the_timestamps():
    lines = list(VirtualSensor(0, 30, seed=1).lines())
    assert dashboard.recorded_duration(lines[:10] + lines[20:]) == 30             # ten lines were lost
    assert dashboard.recorded_duration(list(VirtualSensor(0, 30, "timestamp", 10, seed=1).lines())) == 30


# ---------------------------------------------------------------- batch validation
def test_batch_validation_separates_missed_from_not_measurable(bundle, monkeypatch):
    monkeypatch.setattr(validate_sensor_freeze, "_bundle", bundle)
    monkeypatch.setattr(validate_sensor_freeze, "DURATION_S", 100)
    monkeypatch.setattr(validate_sensor_freeze, "SENSORS", ["sound_dB"])
    results, false_warnings = validate_sensor_freeze.examine_flight(("healthy", 0, None, 3), n_random=1)
    result = {row["moment"]: row["result"] for row in results}
    assert result.pop("3 s before end") == validate_sensor_freeze.NOT_MEASURABLE
    assert set(result.values()) == {validate_sensor_freeze.DETECTED} and false_warnings == 0
    assert np.nanmax([row["delay_s"] for row in results]) == 6
