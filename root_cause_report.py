"""
Post-flight root cause report.

    python root_cause_report.py chain.csv       (one flight)
    python root_cause_report.py recordings      (all flights of a folder + fleet statistics)

Reads recordings of generate_recording.py (t_us) and of monitor.py (t_s); only the sensor columns are
used. Frozen sensors are found in that data, left out of the analysis and named in the report; what the
monitor wrote about them in the recording is not read. Reports are written to outputs/root_cause/. The part of a flight that lies outside the training
range is not analysed, and the report says so.

The indicator summary of every flight is kept in outputs/fleet_history.csv (reporting a flight again
updates its row). With enough flights the trend across flights is tested. Flights are ordered by file
name, so name recordings by date or number.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fault_detection.alarm import load_maintenance_advice
from fault_detection.dataset import SENSORS, build_flight_frame
from fault_detection.flight_analysis import (
    CAUSAL_GRAPH_STEP_S,
    FlightAnalysis,
    analyze_flight,
    fleet_statistics,
    usable_rows,
)
from fault_detection.model_bundle import ModelBundle
from fault_detection.paths import OUTPUT_DIR, RECORDINGS_DIR, ROOT_CAUSE_DIR
from fault_detection.pcmci import DIRECTED
from fault_detection.physical_fdi import (
    FLAG_NAMES,
    MAX_EQUILIBRIUM_C,
    MIN_TREND_FLIGHTS,
    TREND_WINDOW_FLIGHTS,
    analyze_trend,
)
from fault_detection.sensor_freeze import freeze_warning, frozen_rows, list_freezes

FLEET_HISTORY_PATH = OUTPUT_DIR / "fleet_history.csv"


def read_recording(path: Path) -> pd.DataFrame | None:
    """The flight as a model input table, or None if the file is not a flight recording."""
    recording = pd.read_csv(path)
    if not set(SENSORS) <= set(recording.columns):
        return None
    if "t_us" in recording.columns:
        time_s = recording["t_us"].values / 1e6
    elif "t_s" in recording.columns:
        time_s = recording["t_s"].values
    else:
        return None
    return build_flight_frame(time_s, recording[SENSORS].values)


# ---------------------------------------------------------------- text of one report
def format_report(name: str, analysis: FlightAnalysis, bundle: ModelBundle, advice: dict[int, tuple[str, str]],
                  note: str | None = None) -> str:
    lines = [f"=== Root cause report: {name} ==="]
    if note:
        lines.append(note)
    if analysis.freezes:
        lines.append(freeze_warning(analysis.freezes, [bundle.fault_names[code] for code in analysis.not_judged]))
    lines += _format_unknown(analysis)
    unconfirmed = ", ".join(f"{bundle.fault_names[code]} at {time:.0f} s"
                            for code, time in analysis.suspicions.items() if code not in analysis.onsets)
    if not analysis.onsets:
        if not analysis.unknown:
            verdict = ("The faults that were not judged cannot be ruled out." if analysis.not_judged
                       else "The flight looks healthy.")
            lines.append(f"No persistent fault signature found. {verdict}")
        if unconfirmed:
            lines.append(f"\nUnconfirmed early suspicions: {unconfirmed}")
        return "\n".join(lines)

    lines += _format_active_faults(analysis, bundle.fault_names)
    if unconfirmed:
        lines.append(f"Unconfirmed early suspicions (possibly temporary signature leakage): {unconfirmed}")
    lines += _format_sensors(analysis)
    lines += _format_physical_fdi(analysis, bundle.fault_names)
    lines += _format_dbn(analysis, bundle.fault_names)
    lines += _format_causal_links(analysis)
    lines += _format_chain(analysis, bundle.fault_names)
    lines += _format_conclusion(analysis, bundle.fault_names, advice)
    return "\n".join(lines)


def _format_unknown(analysis: FlightAnalysis) -> list[str]:
    unknown = analysis.unknown
    if unknown is None:
        return []
    shares = sorted(unknown.sensor_shares.items(), key=lambda item: -item[1])
    return [f"\nUNKNOWN ANOMALY: from second {unknown.onset_s:.0f} on the residual is not explained by the fault "
            f"signatures seen in training (explained ratio {100 * unknown.explained_ratio:.0f}%).",
            "  Dominant sensors: " + ", ".join(f"{sensor} {100 * share:.0f}%" for sensor, share in shares if share >= 0.05),
            "  No known fault name was given. The recording should be examined; if the fault is confirmed, it can "
            "be added as a new signature."]


def _format_active_faults(analysis: FlightAnalysis, names: dict[int, str]) -> list[str]:
    lines = ["\nActive faults (confirmed by CUSUM):"]
    final = analysis.history.iloc[-1]
    for code in sorted(analysis.onsets, key=analysis.onsets.get):
        lines.append(f"  {names[code]:36s} onset {analysis.onsets[code]:5.0f} s"
                     f" | early suspicion {analysis.suspicions.get(code, np.nan):5.0f} s"
                     f" | confirmation {analysis.confirmations[code]:5.0f} s | final severity {final[f'w_{code}']:.2f}")
    return lines


def _format_sensors(analysis: FlightAnalysis) -> list[str]:
    lines = []
    if analysis.sensor_onsets:
        onsets = sorted(analysis.sensor_onsets.items(), key=lambda item: item[1])
        lines.append("\nOrder in which the sensors started to deviate: "
                     + ", ".join(f"{sensor} {t:.0f} s" for sensor, t in onsets))
    shares = sorted(analysis.sensor_shares.items(), key=lambda item: -item[1])
    lines.append("Sensor contribution to the anomaly, mean during the fault: "
                 + ", ".join(f"{sensor} {100 * share:.0f}%" for sensor, share in shares if share >= 0.01))
    return lines


def _format_physical_fdi(analysis: FlightAnalysis, names: dict[int, str]) -> list[str]:
    summary = analysis.fdi_summary
    t_inf = f"{MAX_EQUILIBRIUM_C:.0f}+" if summary["T_inf_C"] >= MAX_EQUILIBRIUM_C else f"{summary['T_inf_C']:.1f}"
    texts = {"dR_ohm": f"equivalent internal resistance rise {1000 * summary['dR_ohm']:.1f} mOhm",
             "T_inf_C": f"equilibrium temperature {t_inf} C",
             "ripple_ratio": f"current ripple x{summary['ripple_ratio']:.2f}",
             "vibration_ratio": f"vibration x{summary['vibration_ratio']:.2f}"}
    if analysis.freezes:            # not measured because of a frozen sensor
        texts = {name: text for name, text in texts.items() if np.isfinite(summary[name])}
    if any(freeze.channel == "temperature_C" and freeze.end_s is None for freeze in analysis.freezes):
        texts = {name: f"{text} (before the freeze)" if name == "T_inf_C" else text for name, text in texts.items()}
    lines = [f"\nPhysical FDI (last 120 s): {', '.join(texts.values()) or 'not measured'}"]
    if analysis.first_flags:
        flags = sorted(analysis.first_flags.items(), key=lambda item: item[1])
        lines.append("  Physical flags: " + ", ".join(f"{FLAG_NAMES[flag]} at {t:.0f} s" for flag, t in flags))
    lines += [f"  {names[code]}: {label}" for code, label in analysis.confidence.items()]
    return lines + [f"  {mismatch}" for mismatch in analysis.mismatches]


def _format_dbn(analysis: FlightAnalysis, names: dict[int, str]) -> list[str]:
    def probabilities(values: dict[int, float]) -> str:
        return ", ".join(f"{names[code]} {p:.2f}" for code, p in values.items() if p >= 0.01)

    dbn = analysis.dbn
    return ["\nDBN (post-flight smoothing):",
            f"  P(fault present, end of flight): {probabilities(dbn.p_present)}",
            f"  P(root cause): {probabilities(dbn.p_root)}",
            *(f"  {names[dbn.root]} -> {names[code]}: chain probability {p:.2f}"
              for code, p in dbn.chain_probabilities.items())]


def _format_causal_links(analysis: FlightAnalysis) -> list[str]:
    method = analysis.causal_method
    lines = [f"\nCausality between sensors ({method or 'not enough anomaly data'}):"]
    for link in analysis.causal_links:
        arrow = f"--{link['lag'] * CAUSAL_GRAPH_STEP_S}s-->" if link["kind"] == DIRECTED else "o-o (simultaneous)"
        lines.append(f"  {link['source']} {arrow} {link['target']}  "
                     f"partial r = {link['partial_r']:.2f}, q = {link['q']:.4f}")
    if method and not analysis.causal_links:
        lines.append("  No significant link found.")
    return lines


def _format_chain(analysis: FlightAnalysis, names: dict[int, str]) -> list[str]:
    if not analysis.chain.links:
        return []
    lines = ["\nRelation between pairs of faults:"]
    for link in analysis.chain.links:
        learned = link.learned_link
        mechanism = (f"observed in {learned['flights']} training flights (p = {learned['p']:.1e}), "
                     f"mean delay {learned['mean_delay_s']:.0f} s" if learned
                     else "no link in this direction in the training data")
        lines += [f"  {names[link.cause]} -> {names[link.effect]}",
                  f"     delay {link.delay_s:.0f} s | correlation r = {link.correlation:.2f}"
                  f" | Granger p forward = {link.granger_p_forward:.4f}, backward = {link.granger_p_backward:.4f}",
                  f"     precedence in time: {'yes' if link.has_precedence else 'no'} | Granger direction: "
                  f"{'supports it' if link.has_granger_direction else 'does not support it'} | "
                  f"link learned in training: {mechanism}",
                  f"     confidence: {link.confidence}"]
    return lines


def _format_conclusion(analysis: FlightAnalysis, names: dict[int, str], advice: dict[int, tuple[str, str]]) -> list[str]:
    lines = [f"\nConclusion (rule based): {analysis.chain.explanation}"]
    root = analysis.dbn.root
    if root:
        lines.append(f"Conclusion (DBN): Root cause {names[root]}, P = {analysis.dbn.p_root[root]:.2f}")
    if root in advice:
        lines.append(f"Advice: Fix the root cause first. {advice[root][1]}")
    return lines


# ---------------------------------------------------------------- trend across flights
def update_fleet_history(name: str, summary: dict[str, float]) -> None:
    row = pd.DataFrame([{"flight": name, **summary}])
    if FLEET_HISTORY_PATH.exists():
        history = pd.read_csv(FLEET_HISTORY_PATH)
        row = pd.concat([history[history["flight"] != name], row], ignore_index=True)
    row.sort_values("flight").to_csv(FLEET_HISTORY_PATH, index=False)


def report_trend() -> None:
    if not FLEET_HISTORY_PATH.exists():
        return
    history = pd.read_csv(FLEET_HISTORY_PATH).sort_values("flight")
    if len(history) < MIN_TREND_FLIGHTS:
        return
    trend = analyze_trend(history)
    print(f"=== Trend across flights: last {min(len(history), TREND_WINDOW_FLIGHTS)} flights (Mann-Kendall) ===")
    for _, row in trend.iterrows():
        verdict, remaining = "no significant rise", ""
        if row["is_rising"]:
            verdict = "RISING"
            remaining = f", about {row['flights_to_limit']:.0f} flights to the limit ({row['limit']})"
        print(f"  {row['indicator']:15s} {verdict:19s} p = {row['p']:.3f}, "
              f"per flight {row['slope_per_flight']:+.4g}{remaining}")
    trend.to_csv(ROOT_CAUSE_DIR / "trend.csv", index=False)


# ---------------------------------------------------------------- main
def report_flight(path: Path, bundle: ModelBundle, advice: dict[int, tuple[str, str]]) -> FlightAnalysis | None:
    """Analyse one recording and write its report. None if there was nothing to analyse."""
    df = read_recording(path)
    if df is None:
        return None
    initial_voltage = float(df["initial_voltage_V"].iloc[0])
    duration = df["flight_time_s"].max()
    analysis, note = None, None
    frozen = frozen_rows(df)
    if not bundle.covers_voltage(initial_voltage):
        low, high = bundle.initial_voltage_range
        text = (f"=== Root cause report: {path.name} ===\nInitial voltage {initial_voltage:.2f} V, range seen in "
                f"training {low:.2f} - {high:.2f} V. The battery started with a charge outside the training "
                f"range; the flight was not analysed.")
    elif not usable_rows(frozen).any():
        warning = freeze_warning(list_freezes(df["flight_time_s"].values, frozen), [])
        text = f"=== Root cause report: {path.name} ===\n{warning}\nNo usable data; the flight was not analysed."
    else:
        allowed = bundle.allowed_duration(initial_voltage)
        if duration > allowed:
            note = (f"Note: the flight lasted {duration:.0f} s; the longest training flight with this initial voltage "
                    f"({initial_voltage:.2f} V) is {allowed:.0f} s. The part after second {allowed:.0f} is outside "
                    f"the training range and was not analysed.")
            df = df[df["flight_time_s"] <= allowed].copy()
        analysis = analyze_flight(df, bundle)
        text = format_report(path.name, analysis, bundle, advice, note)
        analysis.history.to_csv(ROOT_CAUSE_DIR / f"{path.stem}_weights.csv", index=False)
        update_fleet_history(path.stem, analysis.fdi_summary)
    print(text + "\n")
    (ROOT_CAUSE_DIR / f"{path.stem}_report.txt").write_text(text, encoding="utf-8")
    return analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the root cause report of recorded flights.")
    parser.add_argument("target", type=Path, help="a recording or a folder; also searched in recordings/")
    target = parser.parse_args().target
    if not target.exists():
        target = RECORDINGS_DIR / target
    if not target.exists():
        parser.error(f"{target} does not exist")

    bundle, advice = ModelBundle.load(), load_maintenance_advice()
    ROOT_CAUSE_DIR.mkdir(parents=True, exist_ok=True)
    paths = sorted(target.glob("*.csv")) if target.is_dir() else [target]
    analyses = [analysis for path in paths if (analysis := report_flight(path, bundle, advice))]
    report_trend()
    if len(analyses) >= 2:
        fleet = fleet_statistics(analyses, bundle)
        print(f"=== Fleet statistics: {len(analyses)} flights ===")
        print(fleet.to_string(index=False) if len(fleet) else "No pair of faults was seen together.")
        fleet.to_csv(ROOT_CAUSE_DIR / "fleet_statistics.csv", index=False)
    print(f"\nReports written to {ROOT_CAUSE_DIR}.")


if __name__ == "__main__":
    main()
