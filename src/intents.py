import re, unicodedata

BASIC = {
    'greet': "¡Hola! Soy NasExoPlanet.ai 👋 ¿En qué te ayudo hoy?",
    'help': (
        "Puedo: responder preguntas sobre Kepler/K2/TESS y los PDFs, darte resúmenes por misión, "
        "conteos (confirmados/candidatos/falsos), columnas disponibles y estadísticas (media/mediana). "
        "Prueba: 'resumen de Kepler', '¿cuántos confirmados en TESS?', 'mediana del período orbital'."
    ),
    'thanks': "¡Con gusto! 🙌",
    'bye': "¡Hasta luego! 🌌",
    'who': "Soy NasExoPlanet.ai, tu asistente para explorar datos de exoplanetas (Kepler/K2/TESS).",
    'fallback': "No estoy seguro de entender. Escribe 'ayuda' para ver ejemplos.",
}

MISSION_PAT = re.compile(r'\b(kepler|k2|tess|toi)\b', re.I)

def _normalize(t: str) -> str:
    t = t.lower().strip()
    t = ''.join(c for c in unicodedata.normalize('NFD', t) if unicodedata.category(c) != 'Mn')
    return t

def detect_mission(q: str):
    t = _normalize(q)
    m = re.search(MISSION_PAT, t)
    if m:
        g = m.group(1).lower()
        if g == 'kepler': return 'Kepler'
        if g == 'k2': return 'K2'
        return 'TESS'
    # tolerancia sólo para 'kepler' con typos comunes (evita confundir 'transit')
    if re.search(r'\bke+p+le+r\b', t):  # kepppler, keepler, etc.
        return 'Kepler'
    return None

def classify(q: str):
    t = _normalize(q)
    if re.search(r"\b(hola|hello|hi|buen[oa]s)\b", t): return 'greet', BASIC['greet']
    if re.search(r"\b(ayuda|help|que puedes hacer|como funcionas)\b", t): return 'help', BASIC['help']
    if re.search(r"\b(gracias|thanks|ty)\b", t): return 'thanks', BASIC['thanks']
    if re.search(r"\b(adios|chao|bye|hasta luego)\b", t): return 'bye', BASIC['bye']
    if re.search(r"\b(quien eres|who are you)\b", t): return 'who', BASIC['who']

    # Resumen/info de misión
    if re.search(r"(saber mas|saber más|resumen|sobre|acerca|info|informaci[oó]n)", t):
        m = detect_mission(t)
        if m: return 'mission_info', m

    # Preguntas numéricas/estadísticas/columnas
    if re.search(r"\b(cuant[ao]s|numero|conteo|promedio|media|mediana|porcentaje|columnas|variables|misiones?)\b", t):
        return 'qa', ''

    # Si menciona misión aislada, damos resumen
    m = detect_mission(t)
    if m: return 'mission_info', m

    return 'fallback', BASIC['fallback']
