# 🌌 NasExoPlanet.ai

Asistente avanzado para explorar datasets de exoplanetas (Kepler/K2/TESS) usando **CSV** y **PDF** como fuentes.
Incluye:
- Ingesta (CSV+PDF) → índice TF‑IDF y `reports/facts.json`
- QA sobre datos + recuperación semántica básica
- Clasificación ML (scikit-learn) con pipeline exportado
- Moderación y intents básicos (hola/ayuda/etc.)
- API Flask lista para Nginx/Gunicorn
- UI estática (HTML+JS) integrada

## Requisitos
- Python 3.10+
- `pip install -r requirements.txt`

## Estructura
```
NasExoPlanet-ai/
├─ app/web/                 # UI estática
├─ data/raw/                # Coloca aquí tus CSV y PDFs (NASA)
├─ data/processed/          # (auto) artefactos
├─ models/                  # (auto) model.joblib
├─ reports/                 # (auto) facts.json, tfidf, docs.json, metrics.json
├─ src/                     # Código fuente (Flask + ML + QA)
└─ deploy/                  # Ejemplos Nginx + systemd + Passenger
```

## Uso rápido (local)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt

# 1) Coloca tus CSV y PDFs en data/raw/
# 2) Construye el índice (ingesta) y facts
python src/ingest.py

# 3) Entrena el modelo (usa los CSV de data/raw)
python src/train.py

# 4) Ejecuta la API (sirve la UI en /)
python src/server.py
```

Endpoints útiles:
- `POST /ingest`  → re-ejecuta ingesta (si agregaste nuevos CSV/PDFs)
- `GET  /facts`   → facts calculados (misiones, columnas, conteos, stats)
- `GET  /metrics` → métricas del modelo
- `GET  /schema`  → columnas usadas por el modelo
- `GET  /qa?q=...`→ respuesta QA basada en facts/índice
- `POST /chat`    → intents básicos + moderación + QA redirect
- `POST /predict` → subir CSV para predecir (multipart/form-data file=...)

## Despliegue con Nginx + Gunicorn + systemd (Ubuntu)
1) Instala dependencias del sistema y crea usuario (opcional).
2) Clona/sube el proyecto a `/opt/nasexoplanet`.
3) Crea venv e instala requirements.
4) Prueba Gunicorn:
```bash
cd /opt/nasexoplanet
source .venv/bin/activate
gunicorn -c gunicorn_config.py wsgi:app
```
5) Crea servicio systemd:
```bash
sudo cp deploy/nasexoplanet.service /etc/systemd/system/nasexoplanet.service
sudo systemctl daemon-reload
sudo systemctl enable nasexoplanet
sudo systemctl start nasexoplanet
sudo systemctl status nasexoplanet
```
6) Configura Nginx (proxy a 127.0.0.1:8000):
```bash
sudo cp deploy/nginx-nasexoplanet.conf /etc/nginx/sites-available/nasexoplanet.conf
sudo ln -s /etc/nginx/sites-available/nasexoplanet.conf /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
```
7) Asegura SSL (Let's Encrypt) o usa proxy/CDN.

## Despliegue en cPanel (Passenger / Phusion)
- Sube el proyecto al directorio de la app Python.
- En **Setup Python App**:
  - Python 3.10+
  - App Directory → carpeta del proyecto
  - App URI → raíz o subruta
  - WSGI file: `passenger_wsgi.py`
- Instala requirements en el entorno de cPanel.
- Agrega variables de entorno si aplican (.env).
- Reinicia la app desde cPanel.

## Notas
- Antes de predecir, asegúrate de haber ejecutado **ingesta** y **train**.
- La UI estática se sirve desde Flask en `/` (carpeta `app/web`). Puedes servirla desde Nginx directamente si prefieres.
- Si cambias nombres de columnas o etiquetas, ajusta `src/config.py`.
