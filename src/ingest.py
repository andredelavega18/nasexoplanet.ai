# -*- coding: utf-8 -*-
from pathlib import Path
import json
import pandas as pd
from scipy.sparse import csr_matrix, save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from joblib import dump
from PyPDF2 import PdfReader

from config import (
    DATA_RAW, DATA_PROCESSED, REPORTS_DIR,
    TFIDF_PATH, TFIDF_MTX_PATH, DOCS_PATH, FACTS_PATH,
    TARGET_COL, MISSION_COL
)

# ---------------------------------------------------------------------
# Preparación de carpetas
# ---------------------------------------------------------------------
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------
# Unificación de etiqueta (confirmed / candidate / false_positive)
# ---------------------------------------------------------------------
LABEL_CANDIDATE = {'CANDIDATE', 'PC', 'PLANET CANDIDATE', 'CAND'}
LABEL_CONFIRMED = {'CONFIRMED', 'CP', 'CONFIRMADO'}
LABEL_FALSE     = {'FALSE POSITIVE', 'FP', 'FALSE_POSITIVE', 'FALSE-POSITIVE', 'FALSO POSITIVO'}

POSSIBLE_LABEL_COLS = [
    'label',              # si ya existe
    'koi_disposition',    # Kepler (KOI cumulative)
    'disposition',        # TESS/TOI
    'tfopwg_disp', 'tfopwg_disposition',
    'k2_disposition', 'k2_status'
]

def attach_unified_label(df: pd.DataFrame) -> pd.DataFrame:
    """Crea/normaliza la columna 'label' -> {'confirmed','candidate','false_positive'}."""
    import pandas as pd
    for col in POSSIBLE_LABEL_COLS:
        if col in df.columns:
            s = df[col].astype(str).str.strip().str.upper()
            out = []
            for v in s:
                if v in LABEL_CONFIRMED:
                    out.append('confirmed')
                elif v in LABEL_CANDIDATE:
                    out.append('candidate')
                elif ('FALSE' in v) or (v in LABEL_FALSE):
                    out.append('false_positive')
                else:
                    out.append(pd.NA)
            df['label'] = pd.Series(out, index=df.index)
            return df
    return df  # sin cambios si no hay columna de disposición

# ---------------------------------------------------------------------
# Lector robusto de CSV (sin low_memory con engine='python')
# ---------------------------------------------------------------------
def smart_read_csv(path: Path) -> pd.DataFrame:
    """
    Lee CSVs tolerando:
      - Comentarios '#'
      - Encabezados previos (líneas introductorias)
      - Separadores variados: ',', ';', '\t', '|'
      - Codificaciones: utf-8, utf-8-sig, latin-1
    """
    encodings = ['utf-8', 'utf-8-sig', 'latin-1']
    # 1) Auto-detección de separador
    for enc in encodings:
        try:
            return pd.read_csv(
                path, sep=None, engine='python',
                comment='#', on_bad_lines='skip',
                encoding=enc, skipinitialspace=True
            )
        except Exception:
            pass
    # 2) Intentos con separadores típicos
    for enc in encodings:
        for sep in (',', ';', '\t', '|'):
            try:
                return pd.read_csv(
                    path, sep=sep, engine='python',
                    comment='#', on_bad_lines='skip',
                    encoding=enc, skipinitialspace=True
                )
            except Exception:
                continue
    # 3) Detección de fila de encabezado real
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()
    header_idx, delim = 0, ','
    for i, line in enumerate(lines[:200]):
        for d in (',', ';', '\t', '|'):
            if line.count(d) >= 3:
                header_idx, delim = i, d
                break
        if header_idx:
            break
    return pd.read_csv(
        path, sep=delim, engine='python',
        skiprows=header_idx, on_bad_lines='skip',
        comment='#', encoding='utf-8', skipinitialspace=True
    )

# ---------------------------------------------------------------------
# Carga todos los CSV de data/raw y concatena en un DataFrame
# ---------------------------------------------------------------------
def load_csvs() -> pd.DataFrame:
    csvs = list(DATA_RAW.glob('*.csv'))
    frames = []
    for p in csvs:
        try:
            df = smart_read_csv(p)

            # Añade misión desde el nombre si falta
            if MISSION_COL not in df.columns:
                name = p.stem.lower()
                if 'kepler' in name:
                    df[MISSION_COL] = 'Kepler'
                elif 'k2' in name:
                    df[MISSION_COL] = 'K2'
                elif 'tess' in name or 'toi' in name:
                    df[MISSION_COL] = 'TESS'
                else:
                    df[MISSION_COL] = 'UNKNOWN'

            # Unifica etiqueta
            df = attach_unified_label(df)

            frames.append(df)
        except Exception as e:
            print('Error leyendo CSV', p, e)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)

# ---------------------------------------------------------------------
# Lee PDFs de data/raw y devuelve lista de documentos para TF-IDF
# ---------------------------------------------------------------------
def read_pdfs() -> list:
    pdfs = list(DATA_RAW.glob('*.pdf'))
    docs = []
    for p in pdfs:
        try:
            reader = PdfReader(str(p))
            pages = [(reader.pages[i].extract_text() or '') for i in range(len(reader.pages))]
            docs.append({'doc_id': p.name, 'type': 'pdf', 'text': "\n\n".join(pages)})
        except Exception as e:
            docs.append({'doc_id': p.name, 'type': 'pdf', 'text': f'(error leyendo PDF: {e})'})
    return docs

# ---------------------------------------------------------------------
# Construcción de documentos a partir del CSV (resumen + muestras de filas)
# ---------------------------------------------------------------------
def _pick_row_value(row, df_cols, candidates):
    """Devuelve el primer valor disponible en 'row' para alguna columna en 'candidates'."""
    for c in candidates:
        if c in df_cols:
            val = row.get(c)
            if pd.notna(val):
                return val
    return None

def csv_to_docs(df: pd.DataFrame) -> list:
    docs = []
    if df.empty:
        return docs

    cols = df.columns.tolist()
    missions = df[MISSION_COL].value_counts(dropna=False).to_dict() if MISSION_COL in df else {}
    labels  = df['label'].value_counts(dropna=False).to_dict() if 'label' in df else {}

    # Resumen general (útil para el retriever)
    summary = [
        f"Columnas: {', '.join(cols)}",
        f"Misiones: {missions}",
        f"Etiquetas: {labels}",
    ]
    docs.append({'doc_id': 'csv_summary', 'type': 'csv', 'text': "\n".join(summary)})

    # Sinónimos por variable
    ORB_PER_COLS = ['orbital_period', 'koi_period', 'pl_orbper', 'orbper']
    TDUR_COLS    = ['transit_duration', 'koi_duration', 'tdur']
    PRAD_COLS    = ['planet_radius', 'koi_prad', 'pl_rade', 'prad']
    SNR_COLS     = ['snr', 'koi_model_snr']

    # Muestras de filas (hasta 2000) para enriquecer el índice
    sel_cols_union = set([MISSION_COL, 'label'] + ORB_PER_COLS + TDUR_COLS + PRAD_COLS + SNR_COLS)
    sel_cols = [c for c in sel_cols_union if c in df.columns]
    for i, row in df[sel_cols].head(2000).iterrows():
        parts = []
        if MISSION_COL in row:
            parts.append(f"Mission: {row[MISSION_COL]}")
        v = _pick_row_value(row, cols, ORB_PER_COLS)
        if v is not None:
            parts.append(f"Orbital period: {v}")
        v = _pick_row_value(row, cols, TDUR_COLS)
        if v is not None:
            parts.append(f"Transit duration: {v}")
        v = _pick_row_value(row, cols, PRAD_COLS)
        if v is not None:
            parts.append(f"Planet radius: {v}")
        v = _pick_row_value(row, cols, SNR_COLS)
        if v is not None:
            parts.append(f"SNR: {v}")
        if 'label' in row:
            parts.append(f"Label: {row['label']}")
        if parts:
            docs.append({'doc_id': f'csv_row_{i}', 'type': 'csv_row', 'text': '; '.join(map(str, parts))})

    return docs

# ---------------------------------------------------------------------
# TF-IDF para recuperación de documentos
# ---------------------------------------------------------------------
def build_tfidf(docs: list):
    texts = [d['text'] for d in docs]
    vectorizer = TfidfVectorizer(
        strip_accents='unicode', lowercase=True,
        max_features=100_000, ngram_range=(1, 2)
    )
    X = vectorizer.fit_transform(texts)
    dump(vectorizer, TFIDF_PATH)
    save_npz(TFIDF_MTX_PATH, csr_matrix(X))
    json.dump(docs, open(DOCS_PATH, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

# ---------------------------------------------------------------------
# Construcción de facts (conteos y estadísticas con sinónimos)
# ---------------------------------------------------------------------
def build_facts(df: pd.DataFrame):
    import pandas as pd

    facts = {}
    if df.empty:
        json.dump(facts, open(FACTS_PATH, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
        return

    # Columnas
    facts['columns'] = [str(c) for c in df.columns.tolist()]

    # Label/Misión saneadas (sin NaN como clave)
    lab = (df['label'] if 'label' in df.columns else pd.Series([], dtype="object")).copy()
    if not lab.empty:
        lab = lab.astype('object').where(lab.notna(), 'unknown').astype(str)

    mis = (df[MISSION_COL] if MISSION_COL in df.columns else pd.Series([], dtype="object")).copy()
    if not mis.empty:
        mis = mis.astype('object').where(mis.notna(), 'UNKNOWN').astype(str)

    # Conteos globales y por misión
    if not lab.empty:
        facts['counts_by_label'] = {str(k): int(v) for k, v in lab.value_counts(dropna=False).items()}
    if not lab.empty and not mis.empty:
        ct = pd.crosstab(mis, lab)
        facts['counts_by_mission'] = {str(m): {str(c): int(ct.loc[m, c]) for c in ct.columns} for m in ct.index}
        facts['missions'] = sorted(list(ct.index))

    # ========= Estadísticas (con sinónimos) =========
    VARS = {
        'orbital_period':  ['orbital_period', 'koi_period', 'pl_orbper', 'orbper'],
        'transit_duration':['transit_duration', 'koi_duration', 'tdur'],
        'planet_radius':   ['planet_radius', 'koi_prad', 'pl_rade', 'prad'],
        'snr':             ['snr', 'koi_model_snr'],
        'transit_depth':   ['transit_depth', 'koi_depth'],
    }

    def add_stats(canon, cols, frame):
        for c in cols:
            if c in frame.columns:
                s = pd.to_numeric(frame[c], errors='coerce').dropna()
                if len(s):
                    return {'count': int(len(s)), 'mean': float(s.mean()), 'median': float(s.median())}
        return None

    # Globales
    for canon, cols in VARS.items():
        st = add_stats(canon, cols, df)
        if st: facts[f'stats_{canon}'] = st

    # Por misión
    if not mis.empty:
        stats_by_mission = {}
        for m in sorted(mis.unique()):
            sub = df[mis == m]
            per_m = {}
            for canon, cols in VARS.items():
                st = add_stats(canon, cols, sub)
                if st: per_m[canon] = st
            if per_m:
                stats_by_mission[str(m)] = per_m
        if stats_by_mission:
            facts['stats_by_mission'] = stats_by_mission

    json.dump(facts, open(FACTS_PATH, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

# ---------------------------------------------------------------------
# Pipeline de ingestión
# ---------------------------------------------------------------------
def run_ingest():
    """
    Carga CSV/PDF desde data/raw, construye índice TF-IDF y facts.
    Devuelve {'docs': N_docs, 'rows': N_filas_csv}.
    """
    df = load_csvs()
    docs = csv_to_docs(df) + read_pdfs()

    # Aunque no haya archivos, deja facts y docs mínimos para que el backend no falle.
    if not docs:
        json.dump([], open(DOCS_PATH, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
        json.dump({}, open(FACTS_PATH, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
        return {'docs': 0, 'rows': 0}

    build_tfidf(docs)
    build_facts(df)

    return {'docs': len(docs), 'rows': int(df.shape[0]) if isinstance(df, pd.DataFrame) else 0}

# ---------------------------------------------------------------------
if __name__ == '__main__':
    out = run_ingest()
    print('✅ Ingesta completa:', out)
