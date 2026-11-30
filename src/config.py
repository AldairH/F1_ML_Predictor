# src/config.py
from pathlib import Path

import numpy as np

# Directorios base
BASE_DIR = Path(__file__).resolve().parent.parent
DIR_DATA_RAW = BASE_DIR / "data" / "raw"
DIR_DATA_PROCESSED = BASE_DIR / "data" / "processed"
DIR_RESULTADOS = BASE_DIR / "resultados"

# Crear directorios automáticamente si no existen
for directorio in [DIR_DATA_RAW, DIR_DATA_PROCESSED, DIR_RESULTADOS]:
    directorio.mkdir(parents=True, exist_ok=True)

# Rango de la Era Híbrida
ANIO_INICIO = 2014
ANIO_FIN = 2025

# Sistema de puntos F1 (P1 a P10) y Sprint (P1 a P8)
PUNTOS_CARRERA = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1] + [0] * 15
PUNTOS_SPRINT = [8, 7, 6, 5, 4, 3, 2, 1] + [0] * 17       # 2022 en adelante
PUNTOS_SPRINT_2021 = [3, 2, 1] + [0] * 22                  # en 2021 solo puntuaban los 3 primeros

# Semilla para reproducibilidad en LightGBM y Monte Carlo
RANDOM_SEED = 42

# Temporadas: las de validación SOLO sirven para afinar el simulador (tau, sigmas);
# las de test se evalúan una sola vez con los parámetros ya fijados.
ANIOS_VALIDACION = [2016, 2017, 2018, 2019, 2020]
ANIOS_TEST = [2021, 2022, 2023, 2024, 2025]

# Prior de abandono (DNF) al que se encoge la tasa individual del piloto
DNF_PRIOR = 0.12

# Parámetros del simulador afinados en validación (los escribe backtest.py y los leen api.py / demo)
RUTA_PARAMS = DIR_RESULTADOS / "params_simulacion.json"


def reglas_puntos(temporada: int) -> dict:
    """Reglas de puntos vigentes en la temporada (tablas, sprint y punto de vuelta rápida)."""
    sprint = PUNTOS_SPRINT_2021 if temporada == 2021 else PUNTOS_SPRINT
    return {
        "carrera": np.array(PUNTOS_CARRERA, dtype=float),
        "sprint": np.array(sprint, dtype=float),
        # +1 a la vuelta rápida (si termina en el top 10) existió de 2019 a 2024
        "vuelta_rapida": 1.0 if 2019 <= temporada <= 2024 else 0.0,
    }


def puntos_maximos_en_juego(temporada: int, n_carreras: int, n_sprints: int) -> float:
    """Cota superior de puntos que un piloto puede sumar en lo que resta de temporada."""
    r = reglas_puntos(temporada)
    return float(n_carreras * (r["carrera"][0] + r["vuelta_rapida"]) + n_sprints * r["sprint"][0])
