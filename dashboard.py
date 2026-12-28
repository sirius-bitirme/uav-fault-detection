"""
Browser dashboard: the same live monitoring as monitor.py, shown on a screen instead of the console.

    python dashboard.py                     (opens the dashboard in its own window)
    python dashboard.py --port 9000         (another web port)
    python dashboard.py --host 0.0.0.0      (other devices on the same network can open it too)

How it works
    sensor line -> LiveMonitor.process() -> browser_row() -> list of rows -> /api/flight -> dashboard.html

A flight runs in its own thread and appends one row per second to a list. The page asks five times
a second "do you have rows after number N?" and draws the new ones. Nothing is decided in the page:
it only shows what the models said. Closing the page therefore does not stop a flight.

Requires outputs/models.joblib (train.py) and no additional packages.
"""

import argparse
import json
import math
import os
import subprocess
import threading
import webbrowser
from collections.abc import Iterator
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

from fault_detection.alarm import LOCKED_BY_TEMPERATURE, OUT_OF_RANGE, load_maintenance_advice
from fault_detection.dataset import SENSORS
from fault_detection.live_monitor import LiveMonitor, parse_line
from fault_detection.model_bundle import ModelBundle
from fault_detection.paths import PROJECT_ROOT, RECORDINGS_DIR
from fault_detection.sensor_freeze import TIME_CHANNEL, load_freeze_limits
from fault_detection.thermal import T_LIMIT_C
from fault_detection.virtual_sensor import FAULT_NAMES, RANDOM, VirtualSensor
from monitor import file_lines, serial_lines

PAGE_PATH = PROJECT_ROOT / "dashboard.html"
CLOCK = "clock"


# ---------------------------------------------------------------- what the page needs from one second
def browser_row(monitor: LiveMonitor, row: dict) -> dict:
    """One second of the flight in a compact form. Codes instead of texts: the page translates them."""
    is_covered = row["state"] != OUT_OF_RANGE and not row.get("out_of_range")
    values = [row[sensor] for sensor in SENSORS]
    result = {"t": row["t_s"], "x": values, "s": row["state"], "c": int(row["fault_code"])}
    if is_covered:
        # residual = measured - expected, so this is the healthy value the regression expects.
        result["e"] = [round(float(v - r), 3) for v, r in zip(values, monitor.residuals[-1])]
        result["hi"] = float(row["HI"])
        result["p"] = [float(row[f"P_{code}"]) for code in monitor.bundle.fault_codes]
        result |= _root_cause(monitor, row)
    if monitor.freeze.frozen:                        # independent of the alarm state
        result["frozen"] = [CLOCK if channel == TIME_CHANNEL else channel for channel in monitor.freeze.frozen]
        result["since"] = list(monitor.freeze.frozen.values())
        result["blind"] = monitor.not_judged()
    reason = _reason(monitor, row)
    if reason:
        result["why"] = reason
    return result


def _root_cause(monitor: LiveMonitor, row: dict) -> dict:
    tracker = monitor.root_cause
    result = {}
    suspected = [code for code in tracker.suspected if code not in tracker.confirmed]
    if suspected:
        result["watch"] = suspected
    if row.get("dominant_sensor"):
        result["dom"] = SENSORS.index(row["dominant_sensor"])
    if row.get("unknown"):
        result["unknown"] = True
    if row.get("mismatch"):
        result["mismatch"] = row["mismatch"]
    root = row.get("root_cause")
    if root is not None:
        result["root"] = int(root)
        if tracker.dbn_active:                       # the Bayesian network decided
            result["pr"] = round(float(tracker.p_root.max()), 2)
            result["then"] = [[code, round(float(tracker.dbn.chain_probability(root, code)), 2)]
                              for code in tracker.dbn_active if code != root]
        else:                                        # the rules bridge the start-up of the network
            result["then"] = [[link.effect, None] for link in tracker.rule_result.links
                              if link.cause == root and link.score >= 2]
    elif row.get("root_explanation") and not row.get("unknown"):
        result["unlinked"] = True                    # several faults, but no reliable chain
    return result


def _reason(monitor: LiveMonitor, row: dict) -> str:
    """Why there is an alarm without a fault name, or no decision at all."""
    if row.get("out_of_range"):
        return "duration" if monitor.is_voltage_covered else "voltage"
    if monitor.alarm.lock_reason == LOCKED_BY_TEMPERATURE:
        return "temperature_limit"
    return "temperature_rising" if monitor.has_thermal_warning else ""


def healthy_spread(bundle: ModelBundle) -> list[float]:
    """
    Half width of the healthy range drawn in the charts: three standard deviations of a healthy
    measurement around the expected value. Only for the eye, no decision depends on it.
    """
    scaler = bundle.health_index.scaler
    typical = dict(zip(scaler.feature_names_in_, zip(scaler.mean_, scaler.scale_)))
    spread = []
    for sensor in SENSORS:
        noise = typical[f"r_{sensor}_std"][0]         # scatter from second to second
        drift = typical[f"r_{sensor}_mean"][1]        # slow error of the expectation itself
        spread.append(round(float(3 * math.hypot(noise, drift)), 3))
    return spread


# ---------------------------------------------------------------- one flight
class Flight(threading.Thread):
    """Reads the sensor lines of one flight, lets the models decide and keeps the rows for the page."""

    def __init__(self, bundle: ModelBundle, options: dict):
        super().__init__(daemon=True)
        self.id = f"{datetime.now():%Y%m%d_%H%M%S_%f}"
        self.source = options.get("source", "virtual")
        self.speed = float(options.get("speed", 1))
        self.sensor: VirtualSensor | None = None
        self.duration_s: int | None = None          # total length; unknown while the board is flying
        self.recorded_truth: dict | None = None     # ground truth stored in a replayed simulation
        self.lines = self._open_source(options)
        self.monitor = LiveMonitor(bundle)
        self.rows: list[dict] = []                  # for the page
        self.recording: list[dict] = []             # for the CSV file, same columns as monitor.py
        self.is_running = True
        self.is_waiting = False                     # the board is connected but sends nothing
        self.error = ""
        self.recording_name = ""
        self.stop_requested = threading.Event()

    def _open_source(self, options: dict) -> Iterator[str]:
        if self.source == "virtual":
            fault = options.get("fault", RANDOM)
            charge = options.get("charge", 1.0)
            freeze_at = options.get("freezeAt")
            self.sensor = VirtualSensor(
                RANDOM if fault == RANDOM else int(fault), freeze_channel=options.get("freeze") or None,
                freeze_start_s=int(freeze_at) if options.get("freeze") and freeze_at not in (None, "") else None,
                secondary_fault=int(options.get("secondary") or 0),
                initial_charge=RANDOM if charge == RANDOM else float(charge))
            self.duration_s = self.sensor.duration_s
            return self.sensor.lines()
        if self.source == "file":
            name = options.get("file")
            if name not in recording_names():       # only files that really are in recordings/
                raise ValueError(f"{name} is not in the recordings folder")
            lines = recording_lines(RECORDINGS_DIR / name)
            self.duration_s = recorded_duration(lines)
            self.recorded_truth = recorded_truth(RECORDINGS_DIR / name)
            return iter(lines)
        if self.source == "serial":
            self.speed = 0                          # the board sets the pace
            return serial_lines(options.get("port") or "COM3", 115200)
        raise ValueError(f"Unknown source: {self.source}")

    def run(self) -> None:
        try:
            for line in self.lines:
                if self.stop_requested.is_set():
                    break
                self.is_waiting = not line.strip()
                if self.is_waiting:
                    continue
                row = self.monitor.process(line)
                if row is not None:
                    self.recording.append(row)
                    self.rows.append(browser_row(self.monitor, row))
                if self.speed > 0:
                    self.stop_requested.wait(1 / self.speed)
        except Exception as error:                  # shown on the page, e.g. a wrong serial port
            self.error = f"{type(error).__name__}: {error}"
        finally:
            if self.source != "file" and self.recording:        # stopped early, or a real flight
                self.duration_s = self._elapsed_s()
            self._save_recording()
            self.is_running = False

    def _elapsed_s(self) -> int:
        """Seconds flown so far; a frozen board clock does not advance, so the rows count as well."""
        return max(len(self.recording), round(self.recording[-1]["t_s"]) + 1)

    def _save_recording(self) -> None:
        if self.source == "file" or not self.recording:
            return
        RECORDINGS_DIR.mkdir(exist_ok=True)
        self.recording_name = f"flight_{datetime.now():%Y%m%d_%H%M%S}.csv"
        truth = self.sensor.truth_columns() if self.sensor else {}
        pd.DataFrame(self.recording).assign(**truth).to_csv(RECORDINGS_DIR / self.recording_name, index=False)

    def stop(self) -> None:
        self.stop_requested.set()
        self.join(timeout=5)

    def truth(self) -> dict | None:
        """The answer of the simulator. Sent only after the flight, so it cannot influence anyone."""
        truth = parse_truth(self.sensor.truth_columns()) if self.sensor else self.recorded_truth
        if truth is None or self.is_running or not self.recording:
            return None
        end = self._elapsed_s() - 1                 # what would have come after an early stop never happened
        freeze = truth["freeze"]
        return {**truth, "onsets": [onset for onset in truth["onsets"] if onset[1] <= end],
                "freeze": freeze if freeze and freeze[1] <= end else None}

    def status(self, since: int) -> dict:
        is_running = self.is_running                # read before the rows, or the last ones could be missed
        return {"id": self.id, "source": self.source, "running": is_running, "waiting": self.is_waiting,
                "error": self.error, "duration": self.duration_s, "damaged": self.monitor.damaged_lines,
                "saved": self.recording_name, "rows": self.rows[since:], "truth": self.truth()}


# ---------------------------------------------------------------- recordings
def recording_names() -> list[str]:
    return sorted((path.name for path in RECORDINGS_DIR.glob("*.csv")), reverse=True)


def recording_lines(path: Path) -> list[str]:
    """
    Sensor lines of a recording. generate_recording.py stores the raw lines (t_us); monitor.py
    stores seconds (t_s) next to the decisions, so there the raw lines are put together again.
    """
    with open(path, encoding="utf-8") as f:
        is_raw = f.readline().startswith("t_us")
    if is_raw:
        return list(file_lines(path))
    df = pd.read_csv(path, usecols=["t_s", *SENSORS])
    # The first timestamp is 1 s, not 0: only differences between timestamps matter.
    return [",".join([str(round((t + 1) * 1e6)), *map(str, values)])
            for t, *values in df[["t_s", *SENSORS]].itertuples(index=False)]


def recorded_duration(lines: list[str]) -> int:
    """
    Length of a recording in seconds. The timestamps count, because lines can be missing; but if the
    board clock froze there are more lines (one per second) than seconds.
    """
    times = [parsed[0] for parsed in map(parse_line, lines) if parsed]
    return max(len(lines), round((max(times) - times[0]) / 1e6) + 1) if times else len(lines)


def parse_truth(columns: dict) -> dict:
    """VirtualSensor.truth_columns() in the form the page needs."""
    faults, channel = columns["sim_faults"], columns["sim_freeze_sensor"]
    return {"onsets": [[int(part) for part in fault.split(":")] for fault in faults.split(";")] if faults else [],
            "freeze": [channel, int(columns["sim_freeze_s"])] if channel else None,
            "charge": float(columns["sim_charge"]), "seed": int(columns["sim_seed"])}


def recorded_truth(path: Path) -> dict | None:
    """Ground truth of a recorded simulation; None for real flights and older recordings."""
    first = pd.read_csv(path, nrows=1, keep_default_na=False)
    return parse_truth(first.iloc[0].to_dict()) if len(first) and "sim_faults" in first else None


# ---------------------------------------------------------------- web server
class Dashboard:
    """State shared by all requests: the models and the current flight."""

    def __init__(self, bundle: ModelBundle):
        self.bundle = bundle
        self.flight: Flight | None = None
        self.lock = threading.Lock()

    def config(self) -> dict:
        codes = self.bundle.fault_codes
        return {
            "codes": codes,
            "names": {**FAULT_NAMES, **self.bundle.fault_names},
            "limit": T_LIMIT_C,
            "spread": healthy_spread(self.bundle),
            "thresholds": [float(self.bundle.classifier.thresholds[code]) for code in codes],
            "advice": {code: {"risk": risk, "advice": advice}
                       for code, (risk, advice) in load_maintenance_advice().items()},
            "recordings": recording_names(),
            # Unchanged readings that are needed before a freeze can be recognised.
            "freezeWindow": {**{sensor: limit.window_s for sensor, limit in load_freeze_limits().items()},
                             TIME_CHANNEL: 2},
        }

    def start(self, options: dict) -> dict:
        with self.lock:
            flight = Flight(self.bundle, options)    # raises ValueError before the old flight is stopped
            if self.flight and self.flight.is_running:
                self.flight.stop()
            self.flight = flight
            flight.start()
            return {"id": flight.id}

    def stop(self) -> dict:
        if self.flight:
            self.flight.stop()
        return {}


def to_json(data: object) -> bytes:
    def without_nan(value: object) -> object:        # JSON has no NaN
        if isinstance(value, dict):
            return {key: without_nan(item) for key, item in value.items()}
        if isinstance(value, list):
            return [without_nan(item) for item in value]
        return None if isinstance(value, float) and not math.isfinite(value) else value
    return json.dumps(without_nan(data), ensure_ascii=False).encode("utf-8")


class DashboardServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], dashboard: Dashboard):
        super().__init__(address, Handler)
        self.dashboard = dashboard


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        dashboard = self.server.dashboard
        url = urlparse(self.path)
        if url.path == "/":
            self._send(200, PAGE_PATH.read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/api/config":
            self._send(200, to_json(dashboard.config()))
        elif url.path == "/api/flight":
            query = parse_qs(url.query)
            flight = dashboard.flight
            if flight is None:
                self._send(200, to_json({"id": None}))
                return
            # The page starts from row 0 if another flight has begun in the meantime.
            is_same = query.get("id", [""])[0] == flight.id
            self._send(200, to_json(flight.status(int(query.get("since", ["0"])[0]) if is_same else 0)))
        else:
            self._send(404, b"{}")

    def do_POST(self) -> None:
        dashboard = self.server.dashboard
        # Browsers only send this content type from our own page, so other sites cannot start flights.
        if self.headers.get("Content-Type") != "application/json":
            self._send(415, b"{}")
            return
        options = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            if self.path == "/api/start":
                self._send(200, to_json(dashboard.start(options)))
            elif self.path == "/api/stop":
                self._send(200, to_json(dashboard.stop()))
            else:
                self._send(404, b"{}")
        except ValueError as error:
            self._send(400, to_json({"error": str(error)}))

    def _send(self, status: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        """Five requests per second would flood the console."""


def open_window(url: str) -> None:
    """
    Open the page in a window of its own, without tabs and address bar. Edge and Chrome can do that
    (--app); if neither is found, the page opens as a normal tab in the default browser.
    """
    folders = [os.environ.get(name, "") for name in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
    programs = [Path(folder, part) for part in ("Microsoft/Edge/Application/msedge.exe",
                                                "Google/Chrome/Application/chrome.exe") for folder in folders if folder]
    program = next((path for path in programs if path.exists()), None)
    if program:
        subprocess.Popen([str(program), f"--app={url}", "--window-size=1500,900"])
    else:
        webbrowser.open(url)


def main() -> None:
    parser = argparse.ArgumentParser(description="Show the live monitoring in the browser.")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0: reachable from the local network")
    parser.add_argument("--port", type=int, default=8000, help="web port")
    parser.add_argument("--no-browser", action="store_true", help="do not open the window")
    args = parser.parse_args()

    print("Loading the models...")
    dashboard = Dashboard(ModelBundle.load())
    server = DashboardServer((args.host, args.port), dashboard)
    url = f"http://localhost:{args.port}"
    print(f"Dashboard: {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        open_window(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        dashboard.stop()                             # saves the recording of a flight that is still running


if __name__ == "__main__":
    main()
