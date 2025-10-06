import re, unicodedata

def normalize(text: str) -> str:
    t = text.strip().lower()
    t = ''.join(c for c in unicodedata.normalize('NFD', t) if unicodedata.category(c) != 'Mn')
    return t

PROFANITY = [
    r"\b(cabr[oó]n(es)?)\b", r"\b(pendej[oa]s?)\b", r"\b(imb[eé]cil(es)?)\b",
    r"\b(idiot[ao]s?)\b", r"\b(mierda(s)?)\b", r"\b(cag[oa]|cagada(s)?)\b",
    r"\b(puta(s)?|puto(s)?|put[ae]r[ií]a)\b", r"\b(verga(s)?)\b",
]
HATE = [r"\b(matar|eliminar|exterminar)\b.*\b(mujeres|hombres|gays?|negros?|jud[ií]os?|indios?|serranos?|cholos?)\b"]
SEXUAL = [r"\b(porno|sexo con menores|cp|child porn|violaci[oó]n)\b"]
SELF_HARM = [r"\b(me quiero (matar|suicidar)|como suicidarme|quitarme la vida)\b"]

POLICY = {
    'profanity': 'mask',  # 'mask' | 'block' | 'allow'
    'hate': 'block',
    'sexual': 'block',
    'self_harm': 'block',
}

ABUSE_MSGS = {
    'masked': 'Prefiero mantener una conversación respetuosa. He enmascarado algunas palabras. ¿Cómo te ayudo con exoplanetas?',
    'blocked': 'No puedo responder a ese tipo de solicitud. Si necesitas ayuda con el dataset o el modelo, escribe "ayuda".',
}

def _match_any(text, patterns):
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)

def mask_profanity(text: str) -> str:
    t = text
    for p in PROFANITY:
        t = re.sub(p, lambda m: m.group(0)[0] + '★'*(len(m.group(0))-1), t, flags=re.IGNORECASE)
    return t

def check(text: str):
    t = normalize(text)
    flags = {
        'profanity': _match_any(t, PROFANITY),
        'hate': _match_any(t, HATE),
        'sexual': _match_any(t, SEXUAL),
        'self_harm': _match_any(t, SELF_HARM),
    }
    blocked = flags['hate'] or flags['sexual'] or flags['self_harm']
    return flags, blocked
