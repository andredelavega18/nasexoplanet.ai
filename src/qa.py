"""
QABot - Sistema Robusto de Respuestas Automáticas para Datos de Exoplanetas
============================================================================

Módulo profesional para responder preguntas sobre datasets de exoplanetas
con detección de idioma, estadísticas, glosarios y análisis por misión.

Autor: Sistema QABot Enhanced
Versión: 2.0.0
"""

import json
import re
import unicodedata
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Tuple
from dataclasses import dataclass, field
from functools import lru_cache
from enum import Enum
from flask import Flask, request, jsonify

# Configuración de logging profesional
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# ENUMS Y CONSTANTES
# ============================================================================

class Language(str, Enum):
    """Idiomas soportados."""
    SPANISH = 'es'
    ENGLISH = 'en'


class Mission(str, Enum):
    """Misiones espaciales soportadas."""
    KEPLER = 'Kepler'
    K2 = 'K2'
    TESS = 'TESS'
    UNKNOWN = 'Unknown'


class DispositionLabel(str, Enum):
    """Etiquetas de disposición de candidatos."""
    CONFIRMED = 'confirmed'
    CANDIDATE = 'candidate'
    FALSE_POSITIVE = 'false_positive'


# Configuración por defecto
DEFAULT_FACTS_PATH = 'facts.json'
MAX_COLUMNS_DISPLAY = 60
CACHE_SIZE = 128


# ============================================================================
# CONFIGURACIÓN DE GLOSARIO Y ALIASES
# ============================================================================

GLOSSARY: Dict[str, Dict[str, str]] = {
    "transit_depth": {
        "es": "Profundidad del tránsito (ΔF/F₀): fracción de luz estelar bloqueada durante el tránsito, aproximadamente (Rₚ/R★)².",
        "en": "Transit depth (ΔF/F₀): fraction of stellar light blocked during transit, approximately (Rₚ/R★)²."
    },
    "orbital_period": {
        "es": "Período orbital: tiempo entre tránsitos consecutivos del planeta, medido en días terrestres.",
        "en": "Orbital period: time between consecutive transits of the planet, measured in Earth days."
    },
    "planet_radius": {
        "es": "Radio planetario: tamaño del planeta, normalmente expresado en radios terrestres (R⊕).",
        "en": "Planet radius: size of the planet, usually expressed in Earth radii (R⊕)."
    },
    "snr": {
        "es": "Relación señal/ruido del tránsito (SNR): medida de la calidad de la detección del tránsito.",
        "en": "Signal-to-noise ratio of the transit (SNR): measure of the quality of transit detection."
    },
    "transit_duration": {
        "es": "Duración del tránsito: tiempo que tarda el planeta en cruzar frente a la estrella, en horas.",
        "en": "Transit duration: time it takes for the planet to cross in front of the star, in hours."
    },
    "semi_major_axis": {
        "es": "Semieje mayor (a): distancia promedio entre el planeta y su estrella, en unidades astronómicas (UA).",
        "en": "Semi-major axis (a): average distance between the planet and its star, in astronomical units (AU)."
    },
    "eccentricity": {
        "es": "Excentricidad orbital (e): medida de cuán elíptica es la órbita (0 = circular, >0 = elíptica).",
        "en": "Orbital eccentricity (e): measure of how elliptical the orbit is (0 = circular, >0 = elliptical)."
    },
    "equilibrium_temperature": {
        "es": "Temperatura de equilibrio: temperatura estimada del planeta basada en la radiación estelar, en Kelvin.",
        "en": "Equilibrium temperature: estimated planet temperature based on stellar radiation, in Kelvin."
    }
}

STAT_ALIASES: Dict[str, List[str]] = {
    'orbital_period': ['orbital_period', 'koi_period', 'periodo', 'período', 'period', 'orbita', 'órbita'],
    'transit_duration': ['transit_duration', 'koi_duration', 'duracion', 'duración', 'duration'],
    'planet_radius': ['planet_radius', 'koi_prad', 'radio', 'radius', 'tamaño', 'tamano', 'size'],
    'snr': ['snr', 'koi_model_snr', 'signal', 'señal', 'senal', 'noise', 'ruido'],
    'transit_depth': ['transit_depth', 'koi_depth', 'depth', 'profundidad'],
    'semi_major_axis': ['semi_major_axis', 'semieje', 'axis', 'eje', 'distancia', 'distance'],
    'eccentricity': ['eccentricity', 'excentricidad', 'elliptical'],
    'equilibrium_temperature': ['equilibrium_temperature', 'temperatura', 'temperature', 'temp']
}

# Patrones de detección de idioma mejorados
ENGLISH_PATTERNS = [
    r'\b(how|what|which|show|mean|median|column|mission|planet|give|tell|display)\b',
    r'\b(statistics|summary|overview|count|total|average)\b',
    r'\b(confirmed|candidate|false\s+positive)\b'
]

SPANISH_PATTERNS = [
    r'\b(cómo|como|qué|que|cuál|cual|muestra|media|mediana|columna|misión|mision|planeta)\b',
    r'\b(estadística|estadisticas|resumen|conteo|total|promedio|dame|dime|mostrar)\b',
    r'\b(confirmado|confirmados|candidato|candidatos|falso\s+positivo)\b'
]


# ============================================================================
# DATACLASSES
# ============================================================================

@dataclass
class Statistics:
    """Estadísticas de una variable numérica."""
    count: int = 0
    mean: float = 0.0
    median: float = 0.0
    std: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None

    def is_valid(self) -> bool:
        """Verifica si las estadísticas son válidas."""
        return self.count > 0 and not (self.mean == 0 and self.median == 0)


@dataclass
class MissionCounts:
    """Contadores por misión."""
    confirmed: int = 0
    candidate: int = 0
    false_positive: int = 0

    @property
    def total(self) -> int:
        """Total de registros."""
        return self.confirmed + self.candidate + self.false_positive

    def is_valid(self) -> bool:
        """Verifica si hay datos válidos."""
        return self.total > 0


@dataclass
class FactsData:
    """Estructura de datos de facts.json."""
    missions: List[str] = field(default_factory=list)
    columns: List[str] = field(default_factory=list)
    counts_by_mission: Dict[str, Dict[str, int]] = field(default_factory=dict)
    counts_by_label: Dict[str, int] = field(default_factory=dict)
    stats_by_mission: Dict[str, Dict[str, Dict[str, Any]]] = field(default_factory=dict)
    stats_orbital_period: Optional[Dict[str, Any]] = None
    stats_planet_radius: Optional[Dict[str, Any]] = None
    stats_snr: Optional[Dict[str, Any]] = None
    stats_transit_depth: Optional[Dict[str, Any]] = None
    stats_transit_duration: Optional[Dict[str, Any]] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'FactsData':
        """Crea FactsData desde un diccionario con validación."""
        try:
            return cls(
                missions=data.get('missions', []),
                columns=data.get('columns', []),
                counts_by_mission=data.get('counts_by_mission', {}),
                counts_by_label=data.get('counts_by_label', {}),
                stats_by_mission=data.get('stats_by_mission', {}),
                stats_orbital_period=data.get('stats_orbital_period'),
                stats_planet_radius=data.get('stats_planet_radius'),
                stats_snr=data.get('stats_snr'),
                stats_transit_depth=data.get('stats_transit_depth'),
                stats_transit_duration=data.get('stats_transit_duration')
            )
        except Exception as e:
            logger.error(f"Error creando FactsData: {e}")
            return cls()


# ============================================================================
# UTILIDADES DE FORMATEO
# ============================================================================

class Formatter:
    """Utilidades de formateo de números y texto."""

    @staticmethod
    def format_int(value: Union[int, float, str]) -> str:
        """Formatea enteros con separadores de miles."""
        try:
            return f"{int(value):,}".replace(",", " ")
        except (ValueError, TypeError):
            logger.warning(f"No se pudo formatear como entero: {value}")
            return str(value)

    @staticmethod
    def format_float(value: Union[int, float, str], decimals: int = 3) -> str:
        """Formatea flotantes con decimales específicos."""
        try:
            return f"{float(value):,.{decimals}f}".replace(",", " ")
        except (ValueError, TypeError):
            logger.warning(f"No se pudo formatear como flotante: {value}")
            return str(value)

    @staticmethod
    @lru_cache(maxsize=CACHE_SIZE)
    def normalize_text(text: str) -> str:
        """Normaliza texto: sin acentos, minúsculas, espacios extra."""
        if not isinstance(text, str):
            return ""
        
        text = text.lower().strip()
        # Eliminar acentos
        text = ''.join(
            c for c in unicodedata.normalize('NFD', text)
            if unicodedata.category(c) != 'Mn'
        )
        # Normalizar espacios múltiples
        text = re.sub(r'\s+', ' ', text)
        return text


# ============================================================================
# DETECTORES
# ============================================================================

class LanguageDetector:
    """Detector de idioma basado en patrones."""

    @staticmethod
    @lru_cache(maxsize=CACHE_SIZE)
    def detect(text: str) -> Language:
        """
        Detecta el idioma del texto.
        
        Args:
            text: Texto a analizar
            
        Returns:
            Language.ENGLISH o Language.SPANISH
        """
        if not text:
            return Language.SPANISH
        
        text_lower = text.lower()
        
        # Contar coincidencias de patrones
        english_score = sum(
            1 for pattern in ENGLISH_PATTERNS
            if re.search(pattern, text_lower, re.IGNORECASE)
        )
        
        spanish_score = sum(
            1 for pattern in SPANISH_PATTERNS
            if re.search(pattern, text_lower, re.IGNORECASE)
        )
        
        # Si hay empate o no hay coincidencias, usar español por defecto
        return Language.ENGLISH if english_score > spanish_score else Language.SPANISH


class MissionDetector:
    """Detector de misión espacial en el texto."""

    # Patrones de detección por misión
    PATTERNS = {
        Mission.KEPLER: [r'\bkepler\b', r'\bkoi\b'],
        Mission.K2: [r'\bk2\b', r'\bk-2\b'],
        Mission.TESS: [r'\btess\b', r'\btoi\b'],
    }

    @staticmethod
    @lru_cache(maxsize=CACHE_SIZE)
    def detect(text: str) -> Optional[Mission]:
        """
        Detecta la misión mencionada en el texto.
        
        Args:
            text: Texto a analizar
            
        Returns:
            Mission detectada o None
        """
        if not text:
            return None
        
        normalized = Formatter.normalize_text(text)
        
        for mission, patterns in MissionDetector.PATTERNS.items():
            if any(re.search(pattern, normalized, re.IGNORECASE) for pattern in patterns):
                return mission
        
        return None


class IntentDetector:
    """Detector de intención de la pregunta."""

    @staticmethod
    def detect_disposition_label(text: str, lang: Language) -> Optional[DispositionLabel]:
        """Detecta si se pregunta por confirmed, candidate o false_positive."""
        normalized = Formatter.normalize_text(text)
        
        if re.search(r'\b(confirm|confirmado|confirmados)\b', normalized):
            return DispositionLabel.CONFIRMED
        elif re.search(r'\b(candidat|candidato|candidatos)\b', normalized):
            return DispositionLabel.CANDIDATE
        elif re.search(r'\b(false\s*positiv|falso\s*positiv)\b', normalized):
            return DispositionLabel.FALSE_POSITIVE
        
        return None

    @staticmethod
    def is_asking_for_columns(text: str) -> bool:
        """Detecta si pregunta por columnas disponibles."""
        normalized = Formatter.normalize_text(text)
        return bool(re.search(
            r'\b(column|field|variable|columna|campo|campos|variables|available)\b',
            normalized
        ))

    @staticmethod
    def is_asking_for_missions(text: str) -> bool:
        """Detecta si pregunta por misiones disponibles."""
        normalized = Formatter.normalize_text(text)
        return bool(re.search(
            r'\b(missions?|misiones?|what missions|que misiones|cuales misiones|which missions)\b',
            normalized
        ))

    @staticmethod
    def is_asking_for_count(text: str) -> bool:
        """Detecta si pregunta por conteos."""
        normalized = Formatter.normalize_text(text)
        return bool(re.search(
            r'\b(how many|cuantos|cuántos|conteo|cantidad|count|number of|numero de)\b',
            normalized
        ))

    @staticmethod
    def is_asking_for_stats(text: str) -> bool:
        """Detecta si pregunta por estadísticas."""
        normalized = Formatter.normalize_text(text)
        return bool(re.search(
            r'\b(median|mediana|mean|media|average|promedio|statistics|estadistica|stats)\b',
            normalized
        ))

    @staticmethod
    def is_asking_for_glossary(text: str) -> bool:
        """Detecta si pregunta por definiciones del glosario."""
        normalized = Formatter.normalize_text(text)
        return bool(re.search(
            r'\b(what is|que es|qué es|define|definition|definicion|explain|explicar|explica)\b',
            normalized
        ))


# ============================================================================
# CLASE PRINCIPAL: QABot
# ============================================================================

class QABot:
    """
    Bot de preguntas y respuestas para datos de exoplanetas.
    
    Características:
    - Detección automática de idioma (español/inglés)
    - Respuestas sobre estadísticas, misiones, glosario
    - Manejo robusto de errores
    - Caché de consultas frecuentes
    - Validación exhaustiva de datos
    """

    def __init__(self, facts_path: str = DEFAULT_FACTS_PATH):
        """
        Inicializa el QABot.
        
        Args:
            facts_path: Ruta al archivo facts.json
        """
        self.facts_path = Path(facts_path)
        self.facts_data = self._load_facts()
        self.formatter = Formatter()
        self.lang_detector = LanguageDetector()
        self.mission_detector = MissionDetector()
        self.intent_detector = IntentDetector()
        
        logger.info(f"QABot inicializado con {len(self.facts_data.missions)} misiones")

    def _load_facts(self) -> FactsData:
        """
        Carga el archivo facts.json con validación robusta.
        
        Returns:
            FactsData con los datos cargados o estructura vacía
        """
        try:
            if not self.facts_path.exists():
                logger.warning(f"Archivo {self.facts_path} no encontrado. Usando datos vacíos.")
                return FactsData()

            with open(self.facts_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if not isinstance(data, dict):
                logger.error("El archivo facts.json no contiene un diccionario válido")
                return FactsData()
            
            facts = FactsData.from_dict(data)
            logger.info(f"Facts cargados exitosamente: {len(facts.missions)} misiones, {len(facts.columns)} columnas")
            return facts

        except json.JSONDecodeError as e:
            logger.error(f"Error de JSON en {self.facts_path}: {e}")
            return FactsData()
        except Exception as e:
            logger.error(f"Error inesperado cargando facts: {e}")
            return FactsData()

    def _parse_statistics(self, stats_dict: Optional[Dict[str, Any]]) -> Optional[Statistics]:
        """
        Convierte un diccionario de estadísticas a objeto Statistics.
        
        Args:
            stats_dict: Diccionario con keys: count, mean, median, etc.
            
        Returns:
            Statistics o None si no es válido
        """
        if not stats_dict or not isinstance(stats_dict, dict):
            return None
        
        try:
            stats = Statistics(
                count=int(stats_dict.get('count', 0)),
                mean=float(stats_dict.get('mean', 0.0)),
                median=float(stats_dict.get('median', 0.0)),
                std=float(stats_dict['std']) if 'std' in stats_dict else None,
                min=float(stats_dict['min']) if 'min' in stats_dict else None,
                max=float(stats_dict['max']) if 'max' in stats_dict else None
            )
            return stats if stats.is_valid() else None
        except (ValueError, TypeError) as e:
            logger.warning(f"Error parseando estadísticas: {e}")
            return None

    def _get_statistics(
        self,
        canonical_key: str,
        mission: Optional[Mission] = None
    ) -> Optional[Statistics]:
        """
        Obtiene estadísticas de una variable, opcionalmente filtrado por misión.
        
        Args:
            canonical_key: Clave canónica de la variable
            mission: Misión opcional para filtrar
            
        Returns:
            Statistics o None
        """
        stats_dict = None
        
        # Intentar obtener stats por misión primero
        if mission and mission != Mission.UNKNOWN:
            mission_stats = self.facts_data.stats_by_mission.get(mission.value, {})
            stats_dict = mission_stats.get(canonical_key)
        
        # Fallback a stats globales
        if not stats_dict:
            stats_dict = getattr(self.facts_data, f'stats_{canonical_key}', None)
        
        return self._parse_statistics(stats_dict)

    def _format_statistics(
        self,
        stats: Statistics,
        variable_name: str,
        lang: Language
    ) -> str:
        """
        Formatea estadísticas para presentación.
        
        Args:
            stats: Objeto Statistics
            variable_name: Nombre de la variable
            lang: Idioma de salida
            
        Returns:
            String formateado con las estadísticas
        """
        count_str = self.formatter.format_int(stats.count)
        mean_str = self.formatter.format_float(stats.mean)
        median_str = self.formatter.format_float(stats.median)
        
        if lang == Language.ENGLISH:
            msg = f"{variable_name}: n={count_str}, mean≈{mean_str}, median≈{median_str}"
            if stats.std is not None:
                msg += f", std≈{self.formatter.format_float(stats.std)}"
        else:
            msg = f"{variable_name}: n={count_str}, media≈{mean_str}, mediana≈{median_str}"
            if stats.std is not None:
                msg += f", desv.est≈{self.formatter.format_float(stats.std)}"
        
        return msg + "."

    def _get_mission_counts(self, mission: Mission) -> Optional[MissionCounts]:
        """Obtiene conteos de una misión específica."""
        counts_dict = self.facts_data.counts_by_mission.get(mission.value, {})
        
        if not counts_dict:
            return None
        
        counts = MissionCounts(
            confirmed=counts_dict.get('confirmed', 0),
            candidate=counts_dict.get('candidate', 0),
            false_positive=counts_dict.get('false_positive', 0)
        )
        
        return counts if counts.is_valid() else None

    def _answer_glossary(self, query: str, lang: Language) -> Optional[str]:
        """Responde preguntas del glosario."""
        normalized = self.formatter.normalize_text(query)
        
        # Buscar en aliases
        for canonical_key, aliases in STAT_ALIASES.items():
            if any(alias in normalized for alias in aliases):
                definition = GLOSSARY.get(canonical_key, {}).get(lang.value)
                if definition:
                    return definition
        
        # Búsqueda directa en glosario
        for key, translations in GLOSSARY.items():
            if key in normalized or key.replace('_', ' ') in normalized:
                return translations.get(lang.value)
        
        return None

    def _answer_columns(self, lang: Language) -> str:
        """Responde con las columnas disponibles."""
        if not self.facts_data.columns:
            return (
                "No column information available." if lang == Language.ENGLISH
                else "No hay información de columnas disponible."
            )
        
        columns = self.facts_data.columns[:MAX_COLUMNS_DISPLAY]
        suffix = "..." if len(self.facts_data.columns) > MAX_COLUMNS_DISPLAY else ""
        
        prefix = "Available columns: " if lang == Language.ENGLISH else "Columnas disponibles: "
        return prefix + ", ".join(columns) + suffix

    def _answer_missions(self, lang: Language) -> str:
        """Responde con las misiones disponibles."""
        missions = self.facts_data.missions if self.facts_data.missions else ['Kepler', 'K2', 'TESS']
        
        prefix = "Included missions: " if lang == Language.ENGLISH else "Misiones incluidas: "
        return prefix + ", ".join(missions) + "."

    def _answer_count(
        self,
        query: str,
        mission: Optional[Mission],
        lang: Language
    ) -> str:
        """Responde preguntas de conteo."""
        disposition = self.intent_detector.detect_disposition_label(query, lang)
        
        if mission and mission != Mission.UNKNOWN:
            counts = self._get_mission_counts(mission)
            if not counts:
                return (
                    f"No data available for {mission.value}." if lang == Language.ENGLISH
                    else f"No hay datos disponibles para {mission.value}."
                )
            
            if disposition:
                value = getattr(counts, disposition.value, 0)
                label = disposition.value.replace('_', ' ')
                return f"{mission.value}: {self.formatter.format_int(value)} {label}."
            else:
                return self._mission_overview(mission, lang)
        else:
            # Conteo global
            if disposition:
                value = self.facts_data.counts_by_label.get(disposition.value, 0)
                label = disposition.value.replace('_', ' ')
                prefix = "Total " if lang == Language.ENGLISH else "Total "
                return f"{prefix}{label}: {self.formatter.format_int(value)}."
            else:
                total = sum(self.facts_data.counts_by_label.values())
                return (
                    f"Total records: {self.formatter.format_int(total)}." if lang == Language.ENGLISH
                    else f"Total de registros: {self.formatter.format_int(total)}."
                )

    def _answer_statistics(
        self,
        query: str,
        mission: Optional[Mission],
        lang: Language
    ) -> str:
        """Responde preguntas sobre estadísticas."""
        normalized = self.formatter.normalize_text(query)
        
        # Buscar qué variable se está preguntando
        for canonical_key, aliases in STAT_ALIASES.items():
            if any(alias in normalized for alias in aliases):
                stats = self._get_statistics(canonical_key, mission)
                
                if not stats:
                    return (
                        "Sorry, I don't have enough data for that statistic." if lang == Language.ENGLISH
                        else "Lo siento, no tengo suficientes datos para esa estadística."
                    )
                
                var_name = canonical_key.replace('_', ' ')
                if lang == Language.SPANISH:
                    var_name = {
                        'orbital period': 'período orbital',
                        'planet radius': 'radio planetario',
                        'transit depth': 'profundidad del tránsito',
                        'transit duration': 'duración del tránsito'
                    }.get(var_name, var_name)
                
                return self._format_statistics(stats, var_name, lang)
        
        # No se identificó la variable
        return (
            "Which variable do you want statistics for? (e.g., planet radius, orbital period, SNR)" 
            if lang == Language.ENGLISH
            else "¿De qué variable quieres las estadísticas? (ej: radio planetario, período orbital, SNR)"
        )

    def _mission_overview(self, mission: Mission, lang: Language) -> str:
        """Genera un resumen completo de una misión."""
        counts = self._get_mission_counts(mission)
        
        if not counts:
            return (
                f"No data available for {mission.value}." if lang == Language.ENGLISH
                else f"No hay datos disponibles para {mission.value}."
            )
        
        # Resumen de conteos
        if lang == Language.ENGLISH:
            summary = (
                f"{mission.value}: {self.formatter.format_int(counts.total)} records "
                f"({self.formatter.format_int(counts.confirmed)} confirmed, "
                f"{self.formatter.format_int(counts.candidate)} candidates, "
                f"{self.formatter.format_int(counts.false_positive)} false positives)."
            )
        else:
            summary = (
                f"{mission.value}: {self.formatter.format_int(counts.total)} registros "
                f"({self.formatter.format_int(counts.confirmed)} confirmados, "
                f"{self.formatter.format_int(counts.candidate)} candidatos, "
                f"{self.formatter.format_int(counts.false_positive)} falsos positivos)."
            )
        
        parts = [summary]
        
        # Agregar estadísticas clave
        stat_vars = [
            ('orbital_period', 'orbital period' if lang == Language.ENGLISH else 'período orbital'),
            ('planet_radius', 'planet radius' if lang == Language.ENGLISH else 'radio planetario'),
            ('snr', 'SNR')
        ]
        
        for canonical_key, display_name in stat_vars:
            stats = self._get_statistics(canonical_key, mission)
            if stats:
                parts.append(self._format_statistics(stats, display_name, lang))
        
        return " ".join(parts)

    def _get_help_message(self, lang: Language) -> str:
        """Mensaje de ayuda/bienvenida."""
        if lang == Language.ENGLISH:
            return (
                "Hi! 👋 I can help you with exoplanet data. I can provide:\n"
                "• Mission summaries (Kepler, K2, TESS)\n"
                "• Statistics (mean, median, std) for variables\n"
                "• Glossary definitions\n"
                "• Counts by disposition (confirmed, candidate, false positive)\n"
                "• Available columns\n\n"
                "Examples:\n"
                "- 'What is the median planet radius in Kepler?'\n"
                "- 'How many confirmed planets in TESS?'\n"
                "- 'What is transit depth?'\n"
                "- 'Show me statistics for orbital period'"
            )
        else:
            return (
                "¡Hola! 👋 Puedo ayudarte con datos de exoplanetas. Puedo brindarte:\n"
                "• Resúmenes por misión (Kepler, K2, TESS)\n"
                "• Estadísticas (media, mediana, desv.est) de variables\n"
                "• Definiciones del glosario\n"
                "• Conteos por disposición (confirmados, candidatos, falsos positivos)\n"
                "• Columnas disponibles\n\n"
                "Ejemplos:\n"
                "- '¿Cuál es la mediana del radio planetario en Kepler?'\n"
                "- '¿Cuántos planetas confirmados hay en TESS?'\n"
                "- '¿Qué es la profundidad del tránsito?'\n"
                "- 'Muéstrame estadísticas del período orbital'"
            )

    def answer(self, query: str) -> str:
        """
        Método principal para responder preguntas.
        
        Args:
            query: Pregunta del usuario
            
        Returns:
            Respuesta generada según la pregunta
        """
        # Validación de entrada
        if not query or not isinstance(query, str):
            logger.warning(f"Query inválida recibida: {query}")
            return self._get_help_message(Language.SPANISH)
        
        query = query.strip()
        if len(query) < 2:
            return self._get_help_message(Language.SPANISH)
        
        try:
            # Detección de idioma y misión
            lang = self.lang_detector.detect(query)
            mission = self.mission_detector.detect(query)
            
            logger.info(f"Query: '{query[:50]}...' | Lang: {lang.value} | Mission: {mission}")
            
            # Glosario (prioridad alta)
            if self.intent_detector.is_asking_for_glossary(query):
                glossary_answer = self._answer_glossary(query, lang)
                if glossary_answer:
                    return glossary_answer
            
            # Columnas disponibles
            if self.intent_detector.is_asking_for_columns(query):
                return self._answer_columns(lang)
            
            # Misiones disponibles
            if self.intent_detector.is_asking_for_missions(query):
                return self._answer_missions(lang)
            
            # Conteos
            if self.intent_detector.is_asking_for_count(query):
                return self._answer_count(query, mission, lang)
            
            # Estadísticas
            if self.intent_detector.is_asking_for_stats(query):
                return self._answer_statistics(query, mission, lang)
            
            # Resumen de misión específica
            if mission and mission != Mission.UNKNOWN:
                return self._mission_overview(mission, lang)
            
            # Fallback: mensaje de ayuda
            return self._get_help_message(lang)
        
        except Exception as e:
            logger.error(f"Error procesando query '{query}': {e}", exc_info=True)
            error_msg = (
                "Sorry, I encountered an error processing your question. Please try again."
                if lang == Language.ENGLISH
                else "Lo siento, encontré un error procesando tu pregunta. Por favor intenta de nuevo."
            )
            return error_msg

    def get_available_missions(self) -> List[str]:
        """Retorna lista de misiones disponibles."""
        return self.facts_data.missions.copy() if self.facts_data.missions else []

    def get_available_columns(self) -> List[str]:
        """Retorna lista de columnas disponibles."""
        return self.facts_data.columns.copy() if self.facts_data.columns else []

    def get_mission_summary(self, mission_name: str) -> Optional[Dict[str, Any]]:
        """
        Obtiene resumen completo de una misión.
        
        Args:
            mission_name: Nombre de la misión (Kepler, K2, TESS)
            
        Returns:
            Diccionario con resumen o None si no existe
        """
        try:
            mission = Mission(mission_name)
            counts = self._get_mission_counts(mission)
            
            if not counts:
                return None
            
            summary = {
                'mission': mission.value,
                'total': counts.total,
                'confirmed': counts.confirmed,
                'candidate': counts.candidate,
                'false_positive': counts.false_positive,
                'statistics': {}
            }
            
            # Agregar estadísticas
            for stat_key in ['orbital_period', 'planet_radius', 'snr', 'transit_depth']:
                stats = self._get_statistics(stat_key, mission)
                if stats:
                    summary['statistics'][stat_key] = {
                        'count': stats.count,
                        'mean': stats.mean,
                        'median': stats.median,
                        'std': stats.std,
                        'min': stats.min,
                        'max': stats.max
                    }
            
            return summary
        
        except (ValueError, KeyError) as e:
            logger.warning(f"Misión no válida: {mission_name} - {e}")
            return None

    def validate_facts_file(self) -> Dict[str, Any]:
        """
        Valida la integridad del archivo facts.json.
        
        Returns:
            Diccionario con resultados de validación
        """
        validation = {
            'file_exists': self.facts_path.exists(),
            'is_valid_json': False,
            'has_missions': False,
            'has_columns': False,
            'has_counts': False,
            'has_statistics': False,
            'missions_count': 0,
            'columns_count': 0,
            'warnings': [],
            'errors': []
        }
        
        if not validation['file_exists']:
            validation['errors'].append(f"File not found: {self.facts_path}")
            return validation
        
        try:
            with open(self.facts_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            validation['is_valid_json'] = True
            
            # Validar estructura
            if 'missions' in data and isinstance(data['missions'], list):
                validation['has_missions'] = True
                validation['missions_count'] = len(data['missions'])
            else:
                validation['warnings'].append("Missing or invalid 'missions' field")
            
            if 'columns' in data and isinstance(data['columns'], list):
                validation['has_columns'] = True
                validation['columns_count'] = len(data['columns'])
            else:
                validation['warnings'].append("Missing or invalid 'columns' field")
            
            if 'counts_by_mission' in data or 'counts_by_label' in data:
                validation['has_counts'] = True
            else:
                validation['warnings'].append("Missing count information")
            
            if any(k.startswith('stats_') for k in data.keys()) or 'stats_by_mission' in data:
                validation['has_statistics'] = True
            else:
                validation['warnings'].append("Missing statistics information")
            
        except json.JSONDecodeError as e:
            validation['errors'].append(f"Invalid JSON: {e}")
        except Exception as e:
            validation['errors'].append(f"Unexpected error: {e}")
        
        return validation

    def get_statistics_summary(self) -> Dict[str, Any]:
        """
        Obtiene resumen de todas las estadísticas disponibles.
        
        Returns:
            Diccionario con estadísticas globales
        """
        summary = {
            'global_statistics': {},
            'by_mission': {}
        }
        
        # Estadísticas globales
        for stat_key in ['orbital_period', 'planet_radius', 'snr', 'transit_depth', 'transit_duration']:
            stats = self._get_statistics(stat_key)
            if stats:
                summary['global_statistics'][stat_key] = {
                    'count': stats.count,
                    'mean': stats.mean,
                    'median': stats.median,
                    'std': stats.std
                }
        
        # Estadísticas por misión
        for mission_name in self.facts_data.missions:
            try:
                mission = Mission(mission_name)
                summary['by_mission'][mission_name] = {}
                
                for stat_key in ['orbital_period', 'planet_radius', 'snr']:
                    stats = self._get_statistics(stat_key, mission)
                    if stats:
                        summary['by_mission'][mission_name][stat_key] = {
                            'count': stats.count,
                            'mean': stats.mean,
                            'median': stats.median
                        }
            except ValueError:
                continue
        
        return summary


# ============================================================================
# FUNCIONES DE UTILIDAD Y TESTING
# ============================================================================

def test_qabot():
    """Función de testing básico del QABot."""
    print("=" * 70)
    print("TESTING QABot Enhanced")
    print("=" * 70)
    
    # Crear instancia
    bot = QABot()
    
    # Validar archivo facts
    print("\n1. Validando archivo facts.json...")
    validation = bot.validate_facts_file()
    print(f"   ✓ Archivo existe: {validation['file_exists']}")
    print(f"   ✓ JSON válido: {validation['is_valid_json']}")
    print(f"   ✓ Misiones: {validation['missions_count']}")
    print(f"   ✓ Columnas: {validation['columns_count']}")
    
    if validation['warnings']:
        print(f"   ⚠ Advertencias: {', '.join(validation['warnings'])}")
    if validation['errors']:
        print(f"   ✗ Errores: {', '.join(validation['errors'])}")
    
    # Test de preguntas
    print("\n2. Probando preguntas de ejemplo...")
    test_queries = [
        "¿Qué es el período orbital?",
        "What is transit depth?",
        "¿Cuántos planetas confirmados hay en Kepler?",
        "How many candidates in TESS?",
        "Mediana del radio planetario en K2",
        "Show me statistics for SNR",
        "¿Qué columnas hay disponibles?",
        "Which missions are included?",
        "Resumen de Kepler",
        "TESS overview"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n   Query {i}: {query}")
        answer = bot.answer(query)
        print(f"   → {answer[:150]}{'...' if len(answer) > 150 else ''}")
    
    # Resumen de estadísticas
    print("\n3. Resumen de estadísticas disponibles...")
    stats_summary = bot.get_statistics_summary()
    print(f"   ✓ Variables globales: {len(stats_summary['global_statistics'])}")
    print(f"   ✓ Misiones con stats: {len(stats_summary['by_mission'])}")
    
    print("\n" + "=" * 70)
    print("Testing completado ✓")
    print("=" * 70)


def create_sample_facts():
    """Crea un archivo facts.json de ejemplo para testing."""
    sample_facts = {
        "missions": ["Kepler", "K2", "TESS"],
        "columns": [
            "kepid", "koi_period", "koi_prad", "koi_depth", "koi_duration",
            "koi_model_snr", "koi_disposition", "koi_score"
        ],
        "counts_by_mission": {
            "Kepler": {
                "confirmed": 2345,
                "candidate": 1876,
                "false_positive": 3421
            },
            "K2": {
                "confirmed": 512,
                "candidate": 834,
                "false_positive": 423
            },
            "TESS": {
                "confirmed": 378,
                "candidate": 2156,
                "false_positive": 145
            }
        },
        "counts_by_label": {
            "confirmed": 3235,
            "candidate": 4866,
            "false_positive": 3989
        },
        "stats_orbital_period": {
            "count": 12090,
            "mean": 15.345,
            "median": 8.567,
            "std": 23.456,
            "min": 0.3,
            "max": 456.78
        },
        "stats_planet_radius": {
            "count": 11987,
            "mean": 3.456,
            "median": 2.123,
            "std": 4.567,
            "min": 0.5,
            "max": 45.6
        },
        "stats_snr": {
            "count": 12000,
            "mean": 23.45,
            "median": 15.67,
            "std": 18.92
        },
        "stats_by_mission": {
            "Kepler": {
                "orbital_period": {
                    "count": 7642,
                    "mean": 16.234,
                    "median": 9.123,
                    "std": 24.567
                },
                "planet_radius": {
                    "count": 7598,
                    "mean": 3.234,
                    "median": 2.012,
                    "std": 4.123
                }
            }
        }
    }
    
    with open('facts_sample.json', 'w', encoding='utf-8') as f:
        json.dump(sample_facts, indent=2, fp=f)
    
    print("✓ Archivo facts_sample.json creado exitosamente")


# ============================================================================
# MAIN - Demostración y Testing
# ============================================================================

if __name__ == "__main__":
    import sys
    
    print("""
╔════════════════════════════════════════════════════════════════════╗
║              QABot Enhanced v2.0.0                                 ║
║   Sistema Robusto de Respuestas para Datos de Exoplanetas         ║
╚════════════════════════════════════════════════════════════════════╝
    """)
    
    # Si se pasa --create-sample, crear archivo de muestra
    if '--create-sample' in sys.argv:
        create_sample_facts()
        sys.exit(0)
    
    # Si se pasa --test, ejecutar tests
    if '--test' in sys.argv:
        test_qabot()
        sys.exit(0)
    
    # Modo interactivo
    try:
        bot = QABot()
        print("\n✓ QABot inicializado correctamente")
        print(f"✓ Misiones disponibles: {', '.join(bot.get_available_missions())}")
        print(f"✓ Total de columnas: {len(bot.get_available_columns())}")
        print("\nEscribe 'exit' o 'salir' para terminar\n")
        print("-" * 70)
        
        while True:
            try:
                query = input("\n🤖 Tu pregunta: ").strip()
                
                if query.lower() in ['exit', 'salir', 'quit', 'q']:
                    print("\n👋 ¡Hasta luego!\n")
                    break
                
                if not query:
                    continue
                
                answer = bot.answer(query)
                print(f"\n💡 Respuesta:\n{answer}\n")
                print("-" * 70)
            
            except KeyboardInterrupt:
                print("\n\n👋 Interrumpido por el usuario. ¡Hasta luego!\n")
                break
            except Exception as e:
                logger.error(f"Error en modo interactivo: {e}")
                print(f"\n❌ Error: {e}\n")
    
    except FileNotFoundError:
        print("\n❌ Error: No se encontró el archivo facts.json")
        print("💡 Sugerencia: Ejecuta con --create-sample para crear un archivo de ejemplo")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error fatal: {e}", exc_info=True)
        print(f"\n❌ Error fatal: {e}")
        sys.exit(1)
        app = Flask(__name__)
bot = QABot()
