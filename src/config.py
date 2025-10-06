from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # Subes desde /src a la raíz del proyecto

DATA_RAW = ROOT / 'data' / 'raw'
DATA_PROCESSED = ROOT / 'data' / 'processed'
MODELS_DIR = ROOT / 'models'
REPORTS_DIR = ROOT / 'reports'

TFIDF_PATH = REPORTS_DIR / 'tfidf.pkl'
TFIDF_MTX_PATH = REPORTS_DIR / 'tfidf_matrix.npz'
DOCS_PATH = REPORTS_DIR / 'docs.json'
FACTS_PATH = REPORTS_DIR / 'facts.json'
MODEL_PATH = MODELS_DIR / 'model.joblib'

# Ajusta a tu dataset real
TARGET_COL = 'label'
MISSION_COL = 'mission'
NUM_COLS = [
    'orbital_period', 'transit_duration', 'transit_depth',
    'planet_radius', 'snr', 'impact_param', 'num_transits',
    'cdpp', 'stellar_mag', 'chi2'
]
CAT_COLS = [MISSION_COL]
