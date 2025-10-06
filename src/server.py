import os
import json
from glob import glob
from flask import Flask, request, jsonify
from flask_cors import CORS
from joblib import load
import pandas as pd

from config import MODEL_PATH, FACTS_PATH, REPORTS_DIR
from moderation import check, mask_profanity, POLICY, ABUSE_MSGS
from intents import classify
from qa import QABot
from ingest import run_ingest

ADMIN_TOKEN = os.getenv("ADMIN_TOKEN")  # opcional: export ADMIN_TOKEN="loquesea"

# --------------------------------------------------------------------------------------
# Ingesta automática: si no hay facts o si hay archivos nuevos en data/raw, reconstruye
# --------------------------------------------------------------------------------------
def maybe_auto_ingest():
    try:
        facts_mtime = os.path.getmtime(FACTS_PATH)
    except Exception:
        run_ingest()
        return {'ran': True, 'reason': 'no_facts'}

    latest_raw = 0
    for p in glob('data/raw/*'):
        try:
            latest_raw = max(latest_raw, os.path.getmtime(p))
        except Exception:
            pass

    if latest_raw > facts_mtime:
        run_ingest()
        return {'ran': True, 'reason': 'stale_facts'}
    return {'ran': False}

# Ejecuta ingesta automática (puedes comentar si no lo deseas)
maybe_auto_ingest()

# --------------------------------------------------------------------------------------
# App Flask sirviendo UI estática
# --------------------------------------------------------------------------------------
APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
WEB_DIR = os.path.join(APP_DIR, 'app', 'web')

app = Flask(__name__, static_folder=WEB_DIR, static_url_path='')
CORS(app)

# --------------------------------------------------------------------------------------
# Carga perezosa de modelo/métricas
# --------------------------------------------------------------------------------------
PIPE = None
try:
    PIPE = load(MODEL_PATH)
except Exception:
    PIPE = None  # aún no entrenado

def _load_metrics():
    try:
        return json.load(open(os.path.join(REPORTS_DIR, 'metrics.json')))
    except Exception:
        return {}

def _load_facts():
    try:
        return json.load(open(FACTS_PATH))
    except Exception:
        return {}

METRICS = _load_metrics()
QA = QABot(facts_path=FACTS_PATH)

# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _require_admin():
    # Soporta ?token=... o header X-Admin-Token
    token = request.args.get("token") or request.headers.get("X-Admin-Token")
    return ADMIN_TOKEN and token == ADMIN_TOKEN

# --------------------------------------------------------------------------------------
# Rutas públicas (UI + API)
# --------------------------------------------------------------------------------------
@app.route('/')
def index():
    return app.send_static_file('index.html')

@app.get('/healthz')
def healthz():
    return jsonify(ok=True)

@app.get('/status')
def status():
    """
    Estado simple para la UI (no expone facts ni métricas crudas).
    """
    facts = _load_facts()
    missions = facts.get('missions', [])
    counts = facts.get('counts_by_label', {})
    rows = 0
    try:
        # Estimación de rows: suma de counts_by_label si existe
        rows = sum(int(v) for v in counts.values()) if counts else 0
    except Exception:
        rows = 0
    return jsonify({
        "ready": bool(missions or counts),
        "missions": missions,
        "rows": rows
    })

@app.post('/chat')
def chat():
    """
    Chat con moderación + intents + QA (incl. mission_info).
    """
    payload = request.get_json(silent=True) or {}
    q = (payload.get('q') or '').strip()
    lang = payload.get('lang', 'es')  # Añadir soporte para idioma
    
    if not q:
        return jsonify({'answer': "Escribe un mensaje en 'q'."}), 400

    # Moderación
    flags, blocked = check(q)
    if blocked:
        return jsonify({'answer': ABUSE_MSGS['blocked'], 'intent': 'blocked', 'policy': flags}), 200

    warn = None
    if flags.get('profanity') and POLICY['profanity'] == 'mask':
        q = mask_profanity(q)
        warn = ABUSE_MSGS['masked']

    # Intents - CORREGIDO: usar QA.answer en lugar de mission_overview
    intent, base = classify(q)
    if intent == 'qa':
        ans = QA.answer(q)
    elif intent == 'mission_info':
        # Usar QA.answer para obtener resumen de misión
        ans = QA.answer(f"resumen de {base}")
    else:
        ans = base

    if warn:
        ans = warn + "\n\n" + ans
    
    return jsonify({
        'answer': ans, 
        'intent': intent, 
        'policy': flags,
        'lang': lang  # Devolver el idioma usado
    })

# Mantengo predict por si te sirve luego (no se muestra en la UI pública)
@app.post('/predict')
def predict():
    global PIPE
    if PIPE is None:
        try:
            PIPE = load(MODEL_PATH)
        except Exception:
            return jsonify({'error': 'Modelo no cargado. Ejecuta train.py primero.'}), 400
    if 'file' not in request.files:
        return jsonify({'error': "Sube un CSV en 'file'"}), 400
    df = pd.read_csv(request.files['file'])
    probs = PIPE.predict_proba(df)
    classes = PIPE.classes_.tolist()
    preds = PIPE.predict(df)
    rows = []
    for i in range(len(df)):
        item = {'pred_label': preds[i]}
        for j, c in enumerate(classes):
            item[f'proba_{c}'] = float(probs[i, j])
        rows.append(item)
    return jsonify({'predictions': rows, 'classes': classes})

# --------------------------------------------------------------------------------------
# Rutas admin (ocultas en la UI): requieren token
# --------------------------------------------------------------------------------------
@app.post('/ingest')
def ingest_endpoint():
    if not _require_admin():
        return jsonify({"error": "Forbidden"}), 403
    out = run_ingest()
    return jsonify({'ok': True, **out})

@app.get('/admin/facts')
def facts_admin():
    if not _require_admin():
        return jsonify({"error": "Forbidden"}), 403
    return jsonify(_load_facts())

@app.get('/admin/metrics')
def metrics_admin():
    if not _require_admin():
        return jsonify({"error": "Forbidden"}), 403
    return jsonify(_load_metrics())

# --------------------------------------------------------------------------------------
if __name__ == '__main__':
    print("🚀 Iniciando NasExoPlanet.ai API...")
    print("📡 Endpoints disponibles:")
    print("   POST /chat     - Para hacer preguntas sobre exoplanetas")
    print("   GET  /status   - Para obtener estado del sistema")
    print("   GET  /healthz  - Para verificar salud del API")
    print("\n🌍 Servidor corriendo en http://localhost:8000")
    
    app.run(host='0.0.0.0', port=8000, debug=True)