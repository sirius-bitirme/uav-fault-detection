import dataclasses

import pytest

import train
from fault_detection.model_bundle import ModelBundle
from fault_detection.text_report import TextReport


@pytest.fixture
def deploy(bundle, monkeypatch, tmp_path):
    """Deploys a copy of the bundle with the given version and score into a temporary folder."""
    path = tmp_path / "models.joblib"
    monkeypatch.setattr(train, "MODEL_PATH", path)

    def run(version, macro_f1, force=False):
        train.deploy(dataclasses.replace(bundle, version=version, macro_f1=macro_f1), force, TextReport())
        return ModelBundle.load(path).version

    return run


def test_a_clearly_worse_model_is_only_deployed_with_force(deploy, tmp_path):
    assert deploy("first", 0.90) == "first"
    assert deploy("slightly_worse", 0.89) == "slightly_worse"
    assert (tmp_path / "archive" / "models_first.joblib").exists()
    assert deploy("much_worse", 0.80) == "slightly_worse"
    assert (tmp_path / "models_candidate.joblib").exists()
    assert deploy("much_worse", 0.80, force=True) == "much_worse"


def test_a_failed_save_keeps_the_current_model(deploy, monkeypatch):
    deploy("current", 0.90)

    def fail(*_):
        raise OSError("disk full")

    monkeypatch.setattr(ModelBundle, "save", fail)
    with pytest.raises(OSError):
        deploy("new", 0.95)
    assert ModelBundle.load(train.MODEL_PATH).version == "current"


def test_missing_model_gives_a_helpful_message(tmp_path):
    with pytest.raises(SystemExit, match="train.py"):
        ModelBundle.load(tmp_path / "missing.joblib")


def test_approved_maintenance_records(tmp_path):
    path = tmp_path / "approved.csv"
    path.write_text("flight,duration_s,fault,onset_s\na,600,1,150\na,600,2,300\nb,500,0,0\n", encoding="utf-8")
    assert train.read_approved_records(path) == [
        {"duration_s": 600.0, "onsets": {1: 150.0, 2: 300.0}}, {"duration_s": 500.0, "onsets": {}}]
