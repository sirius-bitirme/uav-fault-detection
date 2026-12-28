"""Frozen sensors after the flight: found in the recording itself, left out of every step, reported."""

import numpy as np
import pandas as pd
import pytest

import root_cause_report
from fault_detection.dataset import SENSORS, WINDOW_S
from fault_detection.flight_analysis import analyze_flight
from fault_detection.live_monitor import LiveMonitor
from fault_detection.physical_fdi import FLAGS, INDICATORS, replay_with_frozen_sensors
from fault_detection.root_cause import cusum_onset, longest_run
from fault_detection.sensor_freeze import TIME_CHANNEL, frozen_rows, list_freezes
from fault_detection.virtual_sensor import VirtualSensor
from validate_post_flight_freeze import analyze_lines
from validate_root_cause import record_flight
from validate_sensor_freeze import copy_monitor

BATTERY, THERMAL, PROPELLER, PHASE = 1, 2, 3, 4
NOT_JUDGED = {"temperature_C": [THERMAL, PHASE], "vibration_g": [PROPELLER], "voltage_V": [BATTERY],
              "current_A": [], "sound_dB": []}


def freeze(df, channel, start, end=None, value=None):
    """The recording with one channel repeating its value (or a given one) in the rows start..end."""
    df = df.copy()
    df.loc[start:end, channel] = df.loc[start, channel] if value is None else value
    return df


def freezes_of(df):
    return [(f.channel, round(f.start_s), f.end_s and round(f.end_s))
            for f in list_freezes(df["flight_time_s"].values, frozen_rows(df))]


@pytest.fixture(scope="module")
def propeller_flight():
    return record_flight(VirtualSensor(PROPELLER, seed=11, duration_s=500))


# ---------------------------------------------------------------- detection in the recording
@pytest.mark.parametrize("channel", SENSORS)
def test_freeze_is_marked_from_its_first_second(propeller_flight, channel):
    ((found, start, end),) = freezes_of(freeze(propeller_flight, channel, 200))
    assert found == channel and end is None
    assert 197 <= start <= 200                 # earlier only if readings happened to be equal before


def test_recovery_and_frozen_clock_are_marked(propeller_flight):
    recovered = freeze(propeller_flight, "current_A", 200, 259)
    assert freezes_of(recovered) == [("current_A", 200, 259 + WINDOW_S)]
    stopped = propeller_flight.copy()
    stopped.loc[301:320, "flight_time_s"] = stopped.loc[300, "flight_time_s"]
    assert freezes_of(stopped) == [(TIME_CHANNEL, 300, 321)]
    assert freezes_of(propeller_flight) == []


# ---------------------------------------------------------------- nothing uses the frozen values
@pytest.mark.parametrize("channel, wild_value", [("temperature_C", 95.0), ("vibration_g", 4.0), ("current_A", 60.0),
                                                 ("voltage_V", 5.0), ("sound_dB", 140.0)])
def test_the_frozen_value_changes_no_result(bundle, propeller_flight, channel, wild_value):
    usual = analyze_flight(freeze(propeller_flight, channel, 250), bundle)
    # Both freezes start at 250: the reading before is made different so that it cannot join the freeze.
    wild = analyze_flight(freeze(propeller_flight, channel, 250, value=wild_value), bundle)
    if usual.freezes != wild.freezes:
        pytest.fail("choose another start: the reading before the freeze equals the frozen one")
    pd.testing.assert_frame_equal(usual.history, wild.history)
    for name in ("onsets", "confirmations", "suspicions", "unknown", "sensor_onsets", "sensor_shares", "chain",
                 "first_flags", "confidence", "mismatches", "dbn", "causal_links", "causal_method", "not_judged"):
        assert repr(getattr(usual, name)) == repr(getattr(wild, name)), name
    assert channel in usual.causal_method
    assert channel not in {link[end] for link in usual.causal_links for end in ("source", "target")}


def test_unjudged_faults_keep_their_weight_and_flags_keep_their_state(bundle, propeller_flight):
    history = analyze_flight(freeze(propeller_flight, "vibration_g", 400), bundle).history
    meanwhile = history[history["t_s"] >= 400.5]
    assert meanwhile[f"w_{PROPELLER}"].nunique() == meanwhile["fdi_V"].nunique() == 1
    assert meanwhile[f"w_{BATTERY}"].nunique() > 1
    assert meanwhile["vibration_ratio"].isna().all() and meanwhile["dR_ohm"].notna().all()


def test_replay_without_a_frozen_sensor_equals_the_normal_indicators(bundle, propeller_flight):
    residuals = bundle.regression.residuals(propeller_flight)
    expected = bundle.fdi.indicators(propeller_flight, residuals)
    indicators, flags = replay_with_frozen_sensors(bundle.fdi, propeller_flight, residuals,
                                                   np.zeros((len(propeller_flight), len(SENSORS)), bool))
    np.testing.assert_allclose(indicators[INDICATORS], expected[INDICATORS], atol=1e-9)
    for flag in FLAGS:
        assert np.array_equal(flags[flag], bundle.fdi.flags(expected)[flag]), flag


def test_cusum_waits_and_granger_uses_the_longest_judged_stretch():
    series, is_judged = np.full(40, 0.23), np.ones(40, bool)
    assert cusum_onset(series) == cusum_onset(series, is_judged=is_judged)
    is_judged[2:20] = False
    detection, onset = cusum_onset(series, is_judged=is_judged)
    assert detection == cusum_onset(series)[0] + 18 and onset == 1
    assert longest_run(is_judged) == slice(20, 40)
    assert longest_run(np.zeros(5, bool)) == slice(0, 0)


# ---------------------------------------------------------------- same result as in flight
FREEZE_S = 330


@pytest.fixture(scope="module", params=[(0, None), (PROPELLER, None), (PHASE, THERMAL)],
                ids=["healthy", "one fault", "chain"])
def flight_before_freeze(bundle, request):
    """The faults, and the live monitor after FREEZE_S seconds, which is the same for every frozen sensor."""
    live = LiveMonitor(bundle)
    for line in list(VirtualSensor(request.param[0], 500, seed=11, secondary_fault=request.param[1]).lines())[:FREEZE_S]:
        live.process(line)
    return *request.param, live


@pytest.mark.parametrize("channel", SENSORS)
def test_report_agrees_with_the_live_monitoring(bundle, channel, flight_before_freeze):
    fault, secondary, live = flight_before_freeze
    live = copy_monitor(live)
    lines = list(VirtualSensor(fault, 500, channel, FREEZE_S, seed=11, secondary_fault=secondary).lines())
    for line in lines[FREEZE_S:]:
        row = live.process(line)
    analysis = analyze_lines(lines, bundle)
    assert analysis.not_judged == NOT_JUDGED[channel]
    assert analysis.dbn.root == row["root_cause"]
    text = root_cause_report.format_report("x.csv", analysis, bundle, {})
    assert row["sensor_warning"] and row["sensor_warning"] in text.splitlines()
    if not fault:
        assert ("cannot be ruled out" in text) == bool(NOT_JUDGED[channel]) != ("looks healthy" in text)


def test_fault_after_the_recovery_is_found(bundle):
    sensor = VirtualSensor(PROPELLER, 500, seed=11)
    start = int(sensor.fault_onset_s) - 90
    analysis = analyze_flight(freeze(record_flight(sensor), "vibration_g", start, start + 40), bundle)
    assert analysis.freezes[0].end_s is not None and analysis.dbn.root == PROPELLER
    assert analysis.onsets[PROPELLER] > analysis.freezes[0].end_s


# ---------------------------------------------------------------- report from a file
@pytest.fixture
def report(bundle, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(root_cause_report, "ROOT_CAUSE_DIR", tmp_path)
    monkeypatch.setattr(root_cause_report, "FLEET_HISTORY_PATH", tmp_path / "fleet_history.csv")

    def write(recording):
        recording.to_csv(tmp_path / "flight.csv", index=False)
        root_cause_report.report_flight(tmp_path / "flight.csv", bundle, {})
        return capsys.readouterr().out
    return write


def test_recorded_freeze_information_is_not_used(report, propeller_flight):
    raw = freeze(propeller_flight, "sound_dB", 300).rename(columns={"flight_time_s": "t_s"})[["t_s", *SENSORS]]
    text = report(raw)
    assert "SENSOR FROZEN: sound_dB since second" in text and "without sound_dB" in text
    lies = {"frozen_sensors": "voltage_V", "sensor_warning": "SENSOR FROZEN: voltage_V since second 5",
            "sim_frozen_sensor": "voltage_V", "sim_freeze_s": 5}
    assert report(raw.assign(**lies)) == text


def test_recording_without_usable_data(report, propeller_flight):
    raw = propeller_flight.rename(columns={"flight_time_s": "t_s"})[["t_s", *SENSORS]].head(60).copy()
    raw[SENSORS] = raw[SENSORS].iloc[0].values
    text = report(raw)
    assert "SENSOR FROZEN" in text and "No usable data" in text


def test_lost_sensors_are_not_printed_as_numbers(report, propeller_flight):
    raw = freeze(propeller_flight, "vibration_g", 330).rename(columns={"flight_time_s": "t_s"})[["t_s", *SENSORS]]
    text = report(raw)
    assert "Physical FDI" in text and "vibration x" not in text and "nan" not in text.split("Physical FDI")[1]
