# Predictor de campeonatos de Fórmula 1 (F1_WDC_PREDICTOR)

Proyecto de Machine Learning. Estima, ronda por ronda, la **probabilidad de que cada piloto sea campeón** combinando:

1. **LightGBM LambdaRank** (learning to rank): puntaje de cada piloto en cada GP.
2. **Plackett–Luce** (truco de Gumbel): convierte puntajes en órdenes de llegada aleatorios.
3. **Monte Carlo**: simula el resto de la temporada y acumula puntos.

Evolución de una calculadora determinista de escenarios mínimos, que no distingue qué tan probable es cada escenario.

> Resultados preliminares: solo hay 5 campeonatos de prueba (2021–2025). Ver *Limitaciones*.

## Estructura

```
f1_ml_predictor/
├── src/
│   ├── ingesta.py            # descarga de la API Jolpica (2014-2025)
│   ├── features.py           # variables sin fuga de información
│   ├── config.py             # reglas de puntos por temporada, años de validación/prueba
│   ├── definiciones.py       # listas de variables
│   ├── entrenar_modelo.py    # fase 3: ranking (LambdaRank vs clasificador, regresor, baselines)
│   ├── simulador.py          # motor determinista + Plackett-Luce + Monte Carlo
│   ├── backtest.py           # fase 6: afinación en validación + backtest 2021-2025
│   ├── api.py                # API FastAPI
│   ├── demo_what_if.py       # demo de escenarios «¿y si...?»
│   └── utils.py
├── data/processed/f1_features_2014_2025.csv   # 5,105 filas x 60 columnas
├── resultados/               # reportes, CSV, parámetros y modelos entrenados
└── frontend/                 # panel React + Vite
```

## Requisitos

Versiones con las que se obtuvieron los resultados reportados:

| Paquete | Versión |
|---|---|
| Python | 3.13.7 |
| pandas | 3.1.1 |
| numpy | 2.5.4 |
| lightgbm | 4.7.0 |
| scikit-learn | 1.9.1 |

Además: `scipy`, `fastapi`, `uvicorn`, `pydantic`, `matplotlib`. Para el panel: Node.js y npm.

```bash
pip install pandas numpy lightgbm scikit-learn scipy fastapi uvicorn pydantic matplotlib
```

## Cómo reproducir (en este orden)

Desde la raíz del proyecto:

```bash
# 1. Datos (requiere internet; API Jolpica)
python src/ingesta.py
python src/features.py

# 2. Ranking y modelos por temporada (fase 3). Genera modelos_entrenados.pkl
python src/entrenar_modelo.py

# 3. Afinación en validación + backtest (fase 6). Semilla 42, 3000 simulaciones en prueba
python src/backtest.py
```

Salidas principales en `resultados/`:

- `fase3_metricas_ranking.csv`: NDCG@10, NDCG@20, Spearman, Top-1.
- `fase5_metricas_campeonato.csv`, `fase5_evolucion_campeonato.csv`, `fase6_metricas_detalle.csv`: métricas y trayectorias del campeonato.
- `fase6_reporte.txt`: reporte completo (integridad, afinación, resultados, calibración, trayectorias, limitaciones).
- `params_simulacion.json`: τ, efectos comunes y modelo oficial elegidos en validación.
- `modelos_entrenados.pkl`: modelos por temporada (usado por la API).

La API **carga `params_simulacion.json` al arrancar**: no lo reemplaces por el de la corrida de sensibilidad.

## API y panel

```bash
cd src
python api.py                      # o: uvicorn api:app --port 8000
# en otra terminal:
cd frontend && npm install && npm run dev
```

Endpoints:

- `GET /api/resumen-metricas`: métricas de ranking y de campeonato (global 2021–2025).
- `GET /api/temporadas/{anio}/rondas`: rondas de una temporada.
- `GET /api/simular-historico/{anio}/{ronda}`: probabilidades de título en ese corte (2021–2025). La respuesta incluye `modelo_usado` y `tau_usado`; con la corrida oficial deben ser `lambdarank_sin_ctx` y `3.0`.
- `POST /api/simular-custom`: escenario libre. **Usa variables sintéticas: es ilustrativo y no está validado en el backtest.**

Las probabilidades del panel se recalculan en vivo (5000 simulaciones) y pueden diferir uno o dos puntos de las del reporte (3000 simulaciones, semilla 42). Para citar cifras, usa el reporte.

## Protocolo de evaluación

- **Entrenamiento:** ventana expansiva; para evaluar la temporada *T* se entrena con 2014 a *T* − 1.
- **Validación (solo afinar τ y efectos comunes del simulador):** 2016–2020 (oficial).
- **Prueba:** 2021–2025, cortes anteriores a la última carrera (109 cortes).
- **Métricas:** −log P(campeón) (piso 0.001), Brier multiclase, NDCG@10, Spearman, calibración por tramos.
- **Baselines:** motor determinista, líder en puntos (duro y suavizado), ritmo reciente + Monte Carlo, clasificador base + Monte Carlo.

### Corrida de sensibilidad

La primera corrida usó validación 2018–2020. Se repitió con 2016–2020 y τ hasta 3.0, y esta segunda se adoptó como **oficial**. La primera ya se había visto en prueba; se conserva como sensibilidad en `fase6_reporte_val18_20.txt` y `params_simulacion_val18_20.json`.

## Resultados (prueba 2021–2025, corrida oficial)

| Modelo | −log P(campeón) | Brier multiclase |
|---|---|---|
| Motor determinista | 1.842 | 0.682 |
| Líder en puntos (suavizado) | 0.738 | 0.401 |
| Clasificador base + MC | 0.596 | 0.369 |
| **LambdaRank (oficial) + MC** | **0.461** | **0.302** |
| Ritmo reciente + MC | 0.672 | 0.378 |
| Líder en puntos (duro) | 1.717 | 0.500 |
| LambdaRank con config. v1 | 0.452 | 0.309 |

Corregir el estado del campeonato en el corte redujo el −log P de 0.771 (v1) a 0.461 y el Brier de 0.427 a 0.302. ECE global: 0.0107.

## Limitaciones

- Solo 5 campeonatos de prueba y rondas muy autocorrelacionadas: diferencias pequeñas no son concluyentes.
- El ritmo reciente supera al LambdaRank en 2022–2024 (temporadas dominadas) y también en validación; el LambdaRank gana en 2021 y 2025.
- La afinación no aportó: los efectos comunes quedaron en cero y la config. v1 sin afinar (0.452) supera a la afinada (0.461).
- τ quedó en el borde superior de su rejilla (3.0) y κ del líder suavizado en el mínimo (2): no están identificados.
- Calibración coherente solo en los extremos; hay exceso de confianza al inicio de la temporada.
- No se modelan cambios de piloto o equipo ni el desarrollo del coche; la vuelta rápida se simula como +1 a un piloto al azar del top 10; no se modelan GP con puntos reducidos ni los puntos dobles de 2014.
- Las variables de contexto de campeonato quedan congeladas en el corte.

## Autores

Hernández Juárez Aldair, Miguel Angel Arrieta Flores, Juan Pablo Moreno Cruz, Facultad de Estudios Superiores Aragón, UNAM