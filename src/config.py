# src/config.py
from pathlib import Path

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
# Temporadas de validación para elegir hiperparámetros (p. ej. tau) sin tocar 2021-2025
ANIOS_VALIDACION = [2016, 2017, 2018, 2019, 2020]

# Sistema de puntos F1 (P1 a P10) y Sprint (P1 a P8)
PUNTOS_CARRERA = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1] + [0] * 15
PUNTOS_SPRINT = [8, 7, 6, 5, 4, 3, 2, 1] + [0] * 17

# Semilla para reproducibilidad en LightGBM y Monte Carlo
RANDOM_SEED = 42