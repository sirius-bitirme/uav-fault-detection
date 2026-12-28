"""Project locations, resolved from this file so the scripts work from any working directory."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
DATASET_PATH = DATA_DIR / "synthetic_flights_v5.csv"
MAINTENANCE_ADVICE_PATH = DATA_DIR / "maintenance_advice.csv"
FREEZE_LIMITS_PATH = MAINTENANCE_ADVICE_PATH.with_name("freeze_limits.json")
APPROVED_RECORDS_PATH = DATA_DIR / "approved_fault_records.csv"   # optional, see train.py

OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_PATH = OUTPUT_DIR / "models.joblib"
ROOT_CAUSE_DIR = OUTPUT_DIR / "root_cause"

RECORDINGS_DIR = PROJECT_ROOT / "recordings"
