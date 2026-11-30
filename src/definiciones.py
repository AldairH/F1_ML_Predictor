# src/definiciones.py
"""Listas de features compartidas por entrenamiento, simulador y API (features.py no cambia)."""
from features import FEATURES_MODELO

# Para carreras futuras aún no existe la parrilla del sábado
FEATURES_FUTURO = [
    f for f in FEATURES_MODELO if f not in ("parrilla", "parrilla_vs_media_piloto")
]

# Variables de "contexto de campeonato": el simulador las deja congeladas en el corte,
# así que se prueba también una variante del ranker que no las usa.
COLS_CONTEXTO_CAMPEONATO = [
    "puntos_acum_previos",
    "victorias_temp_previas",
    "podios_temp_previos",
    "gap_puntos_lider",
    "ratio_puntos_lider",
    "pos_campeonato_previa",
    "equipo_pts_temp_previos",
]
FEATURES_FUTURO_SIN_CTX = [f for f in FEATURES_FUTURO if f not in COLS_CONTEXTO_CAMPEONATO]

# Features que dependen del circuito de cada carrera futura
COLS_CIRCUITO = ["piloto_circuito_visitas", "piloto_circuito_pos_media", "equipo_circuito_pos_media"]
