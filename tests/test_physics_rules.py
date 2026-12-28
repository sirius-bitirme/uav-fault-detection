"""Frozen sensor rule, thermal model and virtual sensor."""

import numpy as np
import pandas as pd
import pytest

from fault_detection.dataset import SENSORS
from fault_detection.live_monitor import parse_line
from fault_detection.sensor_freeze import TIME_CHANNEL, freeze_flags, inject_freeze, load_freeze_limits
from fault_detection.thermal import BELOW_LIMIT, LIMIT_EXCEEDED, NO_PREDICTION, WARNING, time_to_limit
from fault_detection.virtual_sensor import CUTOFF_VOLTAGE, VirtualSensor, cutoff_time, healthy_voltage


@pytest.fixture
def flight():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(60, len(SENSORS))), columns=SENSORS)
    return df.assign(flight_id=1, flight_time_s=np.arange(60.0), timestamp=pd.date_range("2026-01-01", periods=60, freq="s"))


@pytest.mark.parametrize("channel, delay", [*((sensor, limit.window_s - 1) for sensor, limit in load_freeze_limits().items()),
                                            (TIME_CHANNEL, 1)])
def test_freeze_is_detected(flight, channel, delay):
    assert not freeze_flags(flight)["invalid"].any()
    frozen, start = inject_freeze(flight, channel, 30)
    is_invalid = freeze_flags(frozen)["invalid"]
    assert is_invalid.idxmax() == start + delay
    assert is_invalid[start + delay:].all()


def heating_curve(t_inf, seconds=200, tau=150.0):
    t = np.arange(float(seconds))
    return t, t_inf - (t_inf - 20) * np.exp(-t / tau)


def test_time_to_limit_matches_the_exact_solution():
    t, temperature = heating_curve(t_inf=70)
    decision, remaining = time_to_limit(t, temperature)
    crossing = 150 * np.log(50 / 10)            # 70 - 50 * e^(-t/150) = 60
    assert decision == WARNING
    assert remaining == pytest.approx(crossing - t[-1], abs=2)


def test_thermal_decisions():
    assert time_to_limit(*heating_curve(55))[0] == BELOW_LIMIT
    assert time_to_limit(*heating_curve(120))[0] == LIMIT_EXCEEDED
    assert time_to_limit(*heating_curve(70, seconds=100))[0] == NO_PREDICTION
    assert time_to_limit(np.arange(200.0), np.full(200, 30.0))[0] == NO_PREDICTION


def test_virtual_sensor_is_reproducible_and_speaks_the_board_format():
    lines = list(VirtualSensor(fault=3, duration_s=50, seed=1).lines())
    assert lines == list(VirtualSensor(fault=3, duration_s=50, seed=1).lines())
    assert len(lines) == 50 and all(parse_line(line) for line in lines)


def test_secondary_fault_starts_after_the_primary_one():
    sensor = VirtualSensor(fault=4, secondary_fault=2, seed=5)
    assert list(sensor.onsets()) == [4, 2]
    assert sensor.onsets()[4] < sensor.onsets()[2]
    with pytest.raises(ValueError):
        VirtualSensor(fault=0, secondary_fault=2)


def test_cutoff_comes_earlier_with_less_charge():
    assert cutoff_time(0.6) < cutoff_time(1.0)
    assert healthy_voltage(cutoff_time(0.6), 0.6) <= CUTOFF_VOLTAGE


@pytest.mark.parametrize("line", ["", "1,2,3", "x,1,2,3,4,5", "1,2,3,4,5,abc"])
def test_damaged_lines_are_rejected(line):
    assert parse_line(line) is None
