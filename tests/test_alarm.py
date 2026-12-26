import numpy as np
import pytest

from fault_detection import alarm
from fault_detection.alarm import INVALID, NORMAL, OUT_OF_RANGE, RED, UNKNOWN, YELLOW, AlarmStateMachine


@pytest.fixture
def machine():
    return AlarmStateMachine({1: 0.5, 2: 0.5}, [1, 2])


def run(machine, seconds, probabilities=(0.0, 0.0), hi=100.0, temperature=30.0, is_invalid=False,
        has_thermal_warning=False, is_unknown=False):
    for _ in range(seconds):
        decision = machine.step(np.array(probabilities), hi, temperature, is_invalid, has_thermal_warning, is_unknown)
    return decision


def test_fault_must_persist_before_yellow_and_red(machine):
    assert run(machine, 4, (0.1, 0.9), hi=80) == (NORMAL, 0)
    assert run(machine, 1, (0.1, 0.9), hi=80) == (YELLOW, 2)
    assert run(machine, 24, (0.1, 0.9), hi=80) == (YELLOW, 2)
    assert run(machine, 1, (0.1, 0.9), hi=80) == (RED, 2)
    assert run(machine, 100) == (RED, 2)                       # locked


def test_classifier_is_ignored_while_the_health_index_is_perfect(machine):
    assert run(machine, 60, (0.9, 0.0), hi=100) == (NORMAL, 0)


def test_yellow_clears_only_after_a_calm_period(machine):
    run(machine, 5, (0.9, 0.0), hi=80)
    assert run(machine, 50, (0.4, 0.0), hi=80) == (YELLOW, 1)   # below the threshold but above half of it
    assert run(machine, 9) == (YELLOW, 1)
    assert run(machine, 1) == (NORMAL, 0)


def test_low_health_index_without_a_matching_fault_is_unknown(machine):
    assert run(machine, 9, hi=20) == (NORMAL, 0)
    assert run(machine, 1, hi=20) == (UNKNOWN, 0)


def test_unknown_anomaly_withdraws_the_name_but_keeps_a_red_lock(machine):
    run(machine, 5, (0.9, 0.0), hi=80)
    assert run(machine, 1, (0.9, 0.0), hi=80, is_unknown=True) == (UNKNOWN, 0)
    run(machine, 40, (0.9, 0.0), hi=80)
    assert run(machine, 1, is_unknown=True) == (RED, 0)


def test_temperature_limit_locks_immediately_even_with_invalid_data(machine):
    assert run(machine, 1, is_invalid=True) == (INVALID, 0)
    assert run(machine, 1, temperature=60.0, is_invalid=True) == (RED, 0)
    assert run(machine, 1) == (RED, 0)


def test_only_physical_rules_apply_outside_the_training_range(machine):
    assert machine.step_out_of_range(30.0, is_invalid=False) == (OUT_OF_RANGE, 0)
    assert machine.step_out_of_range(30.0, is_invalid=True) == (INVALID, 0)
    assert machine.step_out_of_range(61.0, is_invalid=False) == (RED, 0)
    assert machine.step_out_of_range(30.0, is_invalid=False) == (RED, 0)


def test_missing_advice_file_means_no_advice(monkeypatch, tmp_path):
    assert set(alarm.load_maintenance_advice()) == {1, 2, 3, 4}
    monkeypatch.setattr(alarm, "MAINTENANCE_ADVICE_PATH", tmp_path / "missing.csv")
    assert alarm.load_maintenance_advice() == {}
