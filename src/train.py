import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, balanced_accuracy_score, confusion_matrix
from joblib import dump

from config import DATA_RAW, MODELS_DIR, REPORTS_DIR, MISSION_COL, NUM_COLS
from preprocess import build_pipeline

# Reuso de helpers (mismo criterio que ingest.py)
LABEL_CANDIDATE = {'CANDIDATE','PC','PLANET CANDIDATE','CAND'}
LABEL_CONFIRMED = {'CONFIRMED','CP','CONFIRMADO'}
LABEL_FALSE     = {'FALSE POSITIVE','FP','FALSE_POSITIVE','FALSE-POSITIVE','FALSO POSITIVO'}

POSSIBLE_LABEL_COLS = [
    'label','koi_disposition','disposition','tfopwg_disp','tfopwg_disposition','k2_disposition','k2_status'
]

def attach_unified_label(df: pd.DataFrame) -> pd.DataFrame:
    import pandas as pd
    for col in POSSIBLE_LABEL_COLS:
        if col in df.columns:
            s = df[col].astype(str).str.strip().str.upper()
            lab = []
            for v in s:
                if v in LABEL_CONFIRMED: lab.append('confirmed')
                elif v in LABEL_CANDIDATE: lab.append('candidate')
                elif ('FALSE' in v) or (v in LABEL_FALSE): lab.append('false_positive')
                else: lab.append(pd.NA)
            df['label'] = pd.Series(lab)
            return df
    return df

def smart_read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep=None, engine='python',
                           comment='#', on_bad_lines='skip',
                           encoding='utf-8', skipinitialspace=True)
    except Exception:
        pass
    for sep in (',',';','\t','|'):
        try:
            return pd.read_csv(path, sep=sep, engine='python',
                               comment='#', on_bad_lines='skip',
                               encoding='utf-8', skipinitialspace=True)
        except Exception:
            continue
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()
    header_idx, delim = 0, ','
    for i, line in enumerate(lines[:200]):
        for d in (',',';','\t','|'):
            if line.count(d) >= 3:
                header_idx, delim = i, d
                break
        if header_idx:
            break
    return pd.read_csv(path, sep=delim, engine='python',
                       skiprows=header_idx, on_bad_lines='skip',
                       comment='#', encoding='utf-8', skipinitialspace=True)

if __name__ == '__main__':
    csvs = list(DATA_RAW.glob('*.csv'))
    frames = []
    for p in csvs:
        df = smart_read_csv(p)
        if MISSION_COL not in df.columns:
            name = p.stem.lower()
            if 'kepler' in name: df[MISSION_COL] = 'Kepler'
            elif 'k2' in name:   df[MISSION_COL] = 'K2'
            elif 'tess' in name or 'toi' in name: df[MISSION_COL] = 'TESS'
            else: df[MISSION_COL] = 'UNKNOWN'
        df = attach_unified_label(df)
        frames.append(df)

    if not frames:
        raise SystemExit('No CSVs en data/raw')

    df = pd.concat(frames, ignore_index=True).copy()
    if 'label' not in df.columns:
        raise SystemExit('No encontré ninguna columna de disposición para mapear a label.')

    df = df[df['label'].notna()].copy()

    cols = [c for c in NUM_COLS if c in df.columns] + [MISSION_COL]
    if not cols:
        raise SystemExit('Ninguna columna numérica de NUM_COLS se encontró en los CSV. Ajusta src/config.py')

    X = df[cols]
    y = df['label']

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pipe = build_pipeline([c for c in cols if c != MISSION_COL], [MISSION_COL])
    pipe.fit(X_tr, y_tr)

    y_pred = pipe.predict(X_te)
    rep = classification_report(y_te, y_pred, output_dict=True, zero_division=0)
    bal = balanced_accuracy_score(y_te, y_pred)
    cm = confusion_matrix(y_te, y_pred).tolist()

    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    dump(pipe, MODELS_DIR / 'model.joblib')
    json.dump({'report': rep, 'balanced_accuracy': bal, 'cm': cm, 'cols_used': cols}, open(REPORTS_DIR / 'metrics.json','w'), indent=2)
    print('✅ Entrenamiento OK — models/model.joblib')
