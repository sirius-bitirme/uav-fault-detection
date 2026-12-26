"""Statistical building blocks: signatures, CUSUM, Granger, trend, DBN and PCMCI+."""

import numpy as np
import pandas as pd
import pytest

from fault_detection.dbn import DynamicBayesNet
from fault_detection.pcmci import recovers_known_process
from fault_detection.physical_fdi import analyze_trend, run_length
from fault_detection.root_cause import (
    RootCauseModel,
    confidence_labels,
    cusum_onset,
    find_mismatches,
    granger_p_value,
)


def test_cusum_finds_the_start_of_the_deviation_not_the_detection():
    series = np.concatenate([np.zeros(100), np.linspace(0, 1, 100)])
    detected, onset = cusum_onset(series)
    assert 100 <= onset <= 106 < detected
    assert cusum_onset(np.zeros(200)) is None


def test_cusum_confirmation_requires_effect_and_permission():
    series = np.concatenate([np.zeros(50), np.full(100, 0.1)])
    assert cusum_onset(series) is not None
    assert cusum_onset(series, min_effect=np.full(150, 0.25)) is None
    detected, _ = cusum_onset(series, is_allowed=np.arange(150) >= 120)
    assert detected == 120


def test_granger_finds_the_direction():
    rng = np.random.default_rng(0)
    cause = np.cumsum(rng.normal(size=200))                          # increments are unpredictable
    effect = np.cumsum(np.concatenate([[0.0], cause[:-1]]) + rng.normal(size=200))
    cause, effect = np.repeat(cause, 5), np.repeat(effect, 5)        # the test samples every 5 s
    assert granger_p_value(cause, effect) < 0.001 < granger_p_value(effect, cause)
    assert np.isnan(granger_p_value(cause[:50], effect[:50]))       # too short


def test_signature_decomposition_separates_a_mixture():
    model = RootCauseModel({1: "A", 2: "B"})
    model.signatures = np.array([[10.0, 0.0], [0.0, 8.0], [2.0, 2.0]])
    mixture = (0.7 * model.signatures[:, 0] + 0.3 * model.signatures[:, 1])[None, :]
    weights = model.weights(mixture)
    assert weights[0] == pytest.approx([0.7, 0.3])
    assert model.explained_ratio(mixture, weights)[0] == pytest.approx(1.0)
    assert model.explained_ratio(-mixture, model.weights(-mixture))[0] < 0.1


def test_agreement_between_physical_flags_and_signatures():
    compatible = {"R": {1}, "T": {2, 4}, "V": set(), "D": {4}}
    labels = confidence_labels([1, 2], ["R"], compatible)
    assert "high" in labels[1] and "medium" in labels[2]
    assert find_mismatches(["T", "V"], [4], compatible) == []
    assert len(find_mismatches(["T"], [1], compatible)) == 1


def test_run_length():
    assert run_length([True, True, False, True]).tolist() == [1, 2, 0, 1]


def test_trend_needs_enough_flights_and_a_real_increase():
    def history(resistance):
        return pd.DataFrame({"dR_ohm": resistance, "T_inf_C": 45.0, "ripple_ratio": 1.0, "vibration_ratio": 1.0})

    assert analyze_trend(history(np.arange(5) * 0.001)).empty
    trend = analyze_trend(history(np.arange(8) * 0.001)).set_index("indicator")
    assert trend.loc["dR_ohm", "is_rising"] and not trend.loc["T_inf_C", "is_rising"]
    assert trend.loc["dR_ohm", "flights_to_limit"] == pytest.approx(23)     # (0.030 - 0.007) / 0.001


def test_dbn_learns_only_the_repeated_link():
    chained = [{"duration_s": 600, "onsets": {1: 150, 2: 250}}] * 8
    single = [{"duration_s": 600, "onsets": {code: 300}} for code in (1, 2, 3)]
    healthy = [{"duration_s": 600, "onsets": {}}] * 10
    dbn = DynamicBayesNet([1, 2, 3]).learn_transitions(chained + single + healthy)
    assert set(dbn.links) == {(1, 2)}
    assert dbn.links[(1, 2)]["mean_delay_s"] == 100
    assert dbn.chain_probability(1, 2) > 0.5 > dbn.chain_probability(3, 1)
    assert dbn.transition.sum(axis=1) == pytest.approx(1.0)


def test_simplified_pcmci_recovers_a_known_graph():
    assert sum(recovers_known_process(seed) for seed in range(10)) >= 9
