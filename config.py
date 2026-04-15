"""
Central configuration for the fraud detection project.

The original scaffold mixed aspirational feature names with the actual JarFraud
column names. This configuration keeps the neuro-symbolic structure intact while
aligning the project with the dataset present in the workspace.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RULES_DIR = PROJECT_ROOT / "rules"

RAW_DATA_PATH = RAW_DATA_DIR / "data_FraudDetection_JAR2020.csv"
JARFRAUD_CSV = RAW_DATA_PATH
TRAIN_NPY = PROCESSED_DATA_DIR / "X_train.npy"
TEST_NPY = PROCESSED_DATA_DIR / "X_test.npy"
LABEL_NPY = PROCESSED_DATA_DIR / "y_test.npy"
SCALER_PKL = MODELS_DIR / "scaler.pkl"

AUTOENCODER_CKPT = MODELS_DIR / "lstm_autoencoder.pt"
XGBOOST_CKPT = MODELS_DIR / "xgboost_baseline.json"
PROLOG_RULES_FILE = RULES_DIR / "fraud_rules.pl"

LABEL_COL = "misstate"
TARGET_COLUMN = LABEL_COL
COMPANY_COL = "gvkey"
YEAR_COL = "fyear"

RAW_REQUIRED_COLUMNS = [
    COMPANY_COL,
    YEAR_COL,
    LABEL_COL,
    "act",
    "at",
    "cogs",
    "dlc",
    "dltt",
    "dp",
    "ivao",
    "ivst",
    "ppegt",
    "rect",
    "sale",
    "ch_rsst",
    "dch_rec",
    "dch_inv",
    "soft_assets",
    "ch_cs",
    "ch_cm",
    "ch_roa",
]

BENEISH_FEATURES = [
    "dsri",
    "gmi",
    "aqi",
    "sgi",
    "depi",
    "lvgi",
]

DECHOW_FEATURES = [
    "ch_rsst",
    "dch_rec",
    "dch_inv",
    "soft_assets",
    "ch_cs",
    "ch_cm",
    "ch_roa",
]

FEATURE_COLUMNS = BENEISH_FEATURES + DECHOW_FEATURES
ALL_FEATURES = FEATURE_COLUMNS

SEQUENCE_LENGTH = 3
WINDOW_SIZE = SEQUENCE_LENGTH
STRIDE = 1
MIN_YEARS_PER_CO = 3
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

LSTM_INPUT_SIZE = len(FEATURE_COLUMNS)
LSTM_HIDDEN_SIZE = 64
LSTM_NUM_LAYERS = 2
LSTM_DROPOUT = 0.2
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
NUM_EPOCHS = 12
ANOMALY_PERCENTILE = 95

HARD_THRESHOLD = 0.80
SOFT_THRESHOLD = 0.50

BENEISH_THRESHOLDS = {
    "dsri": 1.465,
    "gmi": 1.041,
    "aqi": 1.254,
    "sgi": 1.607,
    "depi": 1.077,
    "lvgi": 1.111,
}
BENEISH_MSCORE_CUTOFF = -2.22
FRAUD_RISK_CUTOFF = 0.65

OCCLUSION_TOP_K = [3, 5, 7]
PERTURBATION_RUNS = 10
PERTURBATION_NOISE = 0.05

APP_TITLE = "NeuroSymbolic Fraud Detector"
APP_ICON = "FD"
