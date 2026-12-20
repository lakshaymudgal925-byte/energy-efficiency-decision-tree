"""Central project paths and reproducibilaty settings."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR /"raw"
DATA_PATH = RAW_DATA_DIR / "ENB2012_data.xlsx"
OUTPUT_DIR = ROOT_DIR / "output"
ARTIFACT_DIR = ROOT_DIR /"artifacts"

MODEL_PATH = ARTIFACT_DIR /"energy_efficiency_multioutput_tree.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
TUNING_RESULT_PATH = OUTPUT_DIR /"tuning_result.csv"
PREDICTIONS_PATH = OUTPUT_DIR / "test_prediction.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20

FEATURE_COLUMNS = [
    "relative_compactness",
    "surface_area",
    "wall_area",
    "roof_area",
    "overall_height",
    "orientation",
    "glazing_area",
    "glazing_area_distribution",
    
]

TARGET_COLUMNS = ['heating_load', 'cooling_load']

def create_project_dirs() -> None:
    """Create folder needed bu data. traning and inference scripts."""
    for folder in (RAW_DATA_DIR, OUTPUT_DIR, ARTIFACT_DIR):
        folder.mkdir(parents = True, exist_ok = True)
        