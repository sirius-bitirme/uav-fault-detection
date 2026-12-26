"""The trained model end to end: live monitoring, post-flight analysis and reporting."""

import dataclasses
import sys

import numpy as np
import pandas as pd
import pytest

import monitor
import root_cause_report
from fault_detection.alarm import INVALID, OUT_OF_RANGE, RED
from fault_detection.flight_analysis import UnknownAnomaly, analyze_flight, fleet_statistics
from fault_detection.live_monitor import LiveMonitor
from fault_detection.physical_fdi import FLAGS, LivePhysicalFDI
from fault_detection.virtual_sensor import VirtualSensor
from validate_root_cause import record_flight

PROPELLER = 3


@pytest.fixture(scope="module")
def propeller_flight():
    return record_flight(VirtualSensor(fault=PROPELLER, seed=11, duration_s=500))


@pytest.fixture(scope="module")
def chain_flight():
    return record_flight(VirtualSensor(fault=4, secondary_fault=2, seed=106, duration_s=800))


def run_live(bundle, sensor):
    live = LiveMonitor(bundle)
    return pd.DataFrame([live.process(line) for line in sensor.lines()])


def test_live_monitor_names_the_propeller_fault(bundle):
    sensor = VirtualSensor(fault=PROPELLER, seed=11, duration_s=500)
    rows = run_live(bundle, sensor)
    before = rows[rows["t_s"] < sensor.fault_onset_s]
    assert not before["state"].eq(RED).any()
    assert rows.iloc[-1][["state", "fault_code", "root_cause"]].tolist() == [RED, PROPELLER, PROPELLER]


def test_live_monitor_does_not_decide_outside_the_training_range(bundle):
    rows = run_live(bundle, VirtualSensor(fault=0, seed=1, duration_s=30, initial_charge=0.3))
    assert rows["state"].iloc[5:].eq(OUT_OF_RANGE).all()
    assert bundle.allowed_duration(15.0) <= bundle.allowed_duration(17.0) == bundle.max_duration_s


def test_live_monitor_flags_a_frozen_sensor_and_counts_damaged_lines(bundle):
    sensor = VirtualSensor(fault=0, seed=2, duration_s=40, freeze_channel="current_A", freeze_start_s=20)
    rows = run_live(bundle, sensor)
    assert rows["state"].iloc[24:].eq(INVALID).all() and not rows["state"].iloc[:24].eq(INVALID).any()
    live = LiveMonitor(bundle)
    assert live.process("broken") is None and live.damaged_lines == 1


def test_live_and_post_flight_fdi_agree(bundle, propeller_flight):
    residuals = bundle.regression.residuals(propeller_flight)
    batch = bundle.fdi.flags(bundle.fdi.indicators(propeller_flight, residuals))
    live = LivePhysicalFDI(bundle.fdi)
    rows = [live.step(row.flight_time_s, row.temperature_C, row.vibration_g, row.current_A,
                      r.r_voltage_V, r.r_temperature_C)[0]
            for row, r in zip(propeller_flight.itertuples(), residuals.itertuples())]
    assert batch["V"].any()
    for flag in FLAGS:
        assert np.array_equal(batch[flag], [row[flag] for row in rows]), flag


def test_post_flight_analysis_finds_the_fault_and_reports_it(bundle, propeller_flight):
    analysis = analyze_flight(propeller_flight, bundle)
    assert list(analysis.onsets) == [PROPELLER]
    assert analysis.dbn.root == analysis.chain.root == PROPELLER
    text = root_cause_report.format_report("x.csv", analysis, bundle, {PROPELLER: ("risk", "advice text")})
    assert "Root cause Propeller imbalance" in text and "advice text" in text


def test_healthy_flight_has_no_findings(bundle):
    analysis = analyze_flight(record_flight(VirtualSensor(fault=0, seed=3, duration_s=500)), bundle)
    assert not analysis.onsets and analysis.unknown is None and analysis.chain is None


def test_report_of_a_chain_with_an_unknown_anomaly(bundle, chain_flight):
    """Used to crash with KeyError: None, because the DBN withholds the root cause in this case."""
    analysis = analyze_flight(chain_flight, bundle)
    assert len(analysis.onsets) >= 2
    dbn = dataclasses.replace(analysis.dbn, root=None, chain_probabilities={})
    unknown = UnknownAnomaly(onset_s=100.0, explained_ratio=0.3, sensor_shares=analysis.sensor_shares)
    text = root_cause_report.format_report("x.csv", dataclasses.replace(analysis, dbn=dbn, unknown=unknown), bundle, {})
    assert "UNKNOWN ANOMALY" in text and "Conclusion (DBN)" not in text


def test_fleet_statistics_count_pairs(bundle, chain_flight):
    analysis = analyze_flight(chain_flight, bundle)
    fleet = fleet_statistics([analysis, analysis], bundle)
    assert (fleet["together"] == 2).all() and len(fleet) >= 1


def test_replaying_a_file_without_waiting(bundle, monkeypatch, tmp_path, capsys):
    """--speed 0 used to divide by zero with the file source."""
    path = tmp_path / "flight.csv"
    path.write_text("header\n" + "\n".join(VirtualSensor(fault=0, seed=4, duration_s=8).lines()), encoding="utf-8")
    monkeypatch.setattr(monitor, "RECORDINGS_DIR", tmp_path / "recordings")
    monkeypatch.setattr(monitor.ModelBundle, "load", staticmethod(lambda: bundle))
    monkeypatch.setattr(sys, "argv", ["monitor.py", "--source", "file", "--file", str(path), "--speed", "0"])
    monitor.main()
    (saved,) = (tmp_path / "recordings").glob("flight_*.csv")
    assert len(pd.read_csv(saved)) == 8
    assert "8 seconds recorded" in capsys.readouterr().out


def test_file_source_requires_a_file(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["monitor.py", "--source", "file"])
    with pytest.raises(SystemExit):
        monitor.parse_arguments()
