from pathlib import Path

# -------------------------------------------------------------------
# Project Root
# -------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

# -------------------------------------------------------------------
# Data Paths
# -------------------------------------------------------------------

DATA_DIR = ROOT_DIR / "data"

DATASET_PATH = DATA_DIR / "Teaching_Assistance.csv"

DATA_DESCRIPTION = DATA_DIR / "dataset_description.txt"

# -------------------------------------------------------------------
# Artifacts
# -------------------------------------------------------------------

ARTIFACTS_DIR = ROOT_DIR / "artifacts"

MODEL_PATH = ARTIFACTS_DIR / "model.pkl"

PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.pkl"

LABEL_ENCODER_PATH = ARTIFACTS_DIR / "label_encoder.pkl"

# -------------------------------------------------------------------
# Assets
# -------------------------------------------------------------------

ASSETS_DIR = ROOT_DIR / "assets"

CSS_PATH = ASSETS_DIR / "style.css"

BANNER_PATH = ASSETS_DIR / "banner.png"

# -------------------------------------------------------------------
# Logs
# -------------------------------------------------------------------

LOG_DIR = ROOT_DIR / "logs"

LOG_FILE = LOG_DIR / "project.log"

# -------------------------------------------------------------------
# Random Seed
# -------------------------------------------------------------------

RANDOM_STATE = 42

# -------------------------------------------------------------------
# Train-Test Split
# -------------------------------------------------------------------

TEST_SIZE = 0.20

# -------------------------------------------------------------------
# Target Column
# -------------------------------------------------------------------

TARGET_COLUMN = "Class"

# -------------------------------------------------------------------
# Prediction Labels
# -------------------------------------------------------------------

CLASS_LABELS = {
    1: "Low",
    2: "Medium",
    3: "High"
}

# -------------------------------------------------------------------
# Create Required Directories Automatically
# -------------------------------------------------------------------

for directory in [
    ARTIFACTS_DIR,
    LOG_DIR,
    ASSETS_DIR,
    DATA_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)