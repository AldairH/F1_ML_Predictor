# Motor de Predicción de Campeonatos F1: Antes y Después de Machine Learning

**Materia:** Aprendizaje Automático (Machine Learning)  
**Autor:** Aldair  
**Enfoque Técnico:** *Learning to Rank* (`LightGBM LambdaRank`) + Modelo Probabilístico de Permutaciones (`Plackett-Luce`) + Simulación Estocástica de `Monte Carlo` (vía *Gumbel-Max Trick*).

---

## 1. Descripción del Proyecto

Este proyecto evoluciona un motor determinista de cálculo de campeonatos de Fórmula 1 hacia un **sistema híbrido determinista-probabilístico basado en Machine Learning**:

* **Antes (Motor Determinista):** Calcula exactamente cuántos puntos máximos quedan en disputa y qué combinaciones mínimas de posiciones necesita el Piloto A frente al Piloto B para ser campeón (ej. $4 \times \text{P1}$ y $2 \times \text{P2}$). Aunque es matemáticamente exacto, trata todos los escenarios como igual de posibles e ignora qué piloto conduce qué monoplaza, el circuito o la tasa de abandonos (DNF).
* **Después (Motor con Machine Learning):** Conserva el motor determinista como base lógica (corte de supervivencia matemática y techo de puntos) e integra un modelo **LightGBM (`lambdarank`)** entrenado con datos históricos de la Era Híbrida (**2014–2025**, 252 Grandes Premios, 5,105 registros piloto-carrera). Los *scores* de relevancia se acoplan a una distribución de **Plackett-Luce** para simular miles de temporadas completas coherentes (sin posiciones duplicadas) mediante **Monte Carlo**, respondiendo no solo *"¿qué tiene que pasar?"*, sino *"¿qué tan probable es que pase?"*.

---

## 2. Estructura del Repositorio

```text
f1_ml_predictor/
├── data/
│   ├── raw/
│   │   └── f1_dataset_2014_2025.csv         # Datos crudos descargados de Jolpica/Ergast API (2014-2025)
│   └── processed/
│       └── f1_features_2014_2025.csv        # Matriz de 37 features temporales estrictas (sin data leakage)
├── resultados/
│   ├── modelos_entrenados.pkl               # Modelos LightGBM (LambdaRank y Clasificador) por ventana anual
│   ├── fase3_metricas_ranking.csv           # Métricas por carrera: NDCG@10, NDCG@20, Spearman y Top-1 Acc
│   ├── fase5_evolucion_campeonato.csv       # Probabilidades de título ronda por ronda (2021-2025)
│   ├── fase5_metricas_campeonato.csv        # Evaluación Brier multiclase y -log P(campeón) contra Baselines
│   ├── fase5_validacion_tau.csv             # Selección de tau en 2016-2020 (grid de 7 valores)
│   ├── fig1_evolucion_probabilidades_2021_2025.png
│   └── fig2_comparacion_modelos_brier_logloss.png
├── src/
│   ├── config.py                            # Configuración global, rutas, semillas y sistema de puntos F1/Sprint
│   ├── ingesta.py                           # Fase 1: Extracción y limpieza de temporadas 2014-2025
│   ├── features.py                          # Fase 2: Ingeniería de características con ventanas móviles shift(1)
│   ├── entrenar_modelo.py                   # Fase 3: Entrenamiento LightGBM LambdaRank vs Clasificador Base
│   ├── simulador.py                         # Fase 4: Motor Determinista + Plackett-Luce + Monte Carlo
│   ├── backtest.py                          # Fase 5: Backtesting histórico ronda por ronda (2021-2025)
│   └── demo_what_if.py                      # Fase 6: Comparativa Antes/Después, casos "¿Y si...?" y gráficas
└── README.md
```

---

## 3. Instalación y Requisitos

1. Clonar o ubicarse en la carpeta raíz del proyecto y crear un entorno virtual en Python 3.10+:

```bash
python -m venv venv
# Activación en Windows:
venv\Scripts\activate
# Activación en Linux / macOS:
source venv/bin/activate
```

2. Instalar las dependencias necesarias:

```bash
pip install pandas numpy requests lightgbm scikit-learn scipy matplotlib
```

---

## 4. Guía de Ejecución Paso a Paso (Pipeline Completo)

El proyecto está diseñado de forma modular para ejecutarse secuencialmente desde la terminal:

### Fase 1: Ingesta y Limpieza de Datos (2014–2025)
Descarga las 12 temporadas de la era híbrida (resultados de Carrera Principal y carreras Sprint) y verifica que las tablas de puntos de los campeonatos cuadren exactamente sin valores nulos:
```bash
python src/ingesta.py
```

### Fase 2: Ingeniería de Características (*Strict Past-Only*)
Calcula 37 variables predictoras usando exclusivamente información previa a cada Gran Premio (`.shift(1)`) para evitar fuga de datos (*data leakage*): forma reciente del piloto (3, 5 y 10 carreras), potencia y fiabilidad del constructor, historial en el circuito y contexto de la tabla del mundial:
```bash
python src/features.py
```

### Fase 3: Entrenamiento y Evaluación de Ranking (`LambdaRank` vs Clasificador)
Ejecuta validación temporal expandible (entrenando con $[2014 \dots T-1]$ para predecir la temporada $T$ en $2021\text{–}2025$) y evalúa las predicciones de carrera con $\text{NDCG}@10$, $\text{NDCG}@20$, correlación de Spearman ($\rho$) y exactitud de ganador ($\text{Top-1 Accuracy}$):
```bash
python src/entrenar_modelo.py
```

### Fase 4: Simulador Acoplado Plackett-Luce + Monte Carlo
Transforma los *scores* de LightGBM en pesos de Plackett-Luce $w_i = \exp(s_i / \tau)$ y utiliza el **Gumbel-Max Trick** ($s_i / \tau + G_i$, con $G_i \sim \text{Gumbel}(0, 1)$) para muestrear $10,000$ permutaciones completas de forma vectorizada, integrando el filtro de viabilidad del motor determinista:
```bash
python src/simulador.py
```

### Fase 5: Backtesting Histórico de Campeonatos Ronda por Ronda
Simula el resto de la temporada después de cada una de las 114 rondas entre 2021 y 2025 ($342,000$ temporadas simuladas en total) y calcula el **Brier multiclase** y el **-log P(campeón)** frente a los dos *baselines* y al clasificador base. Antes, elige la temperatura $\tau$ de Plackett-Luce con las temporadas de validación 2016–2020 (`ANIOS_VALIDACION` en `config.py`), nunca con 2021–2025:
```bash
python src/backtest.py
```

### Fase 6: Demostración "Antes vs. Después", Casos "¿Y si...?" y Gráficas
Imprime la comparativa directa entre las condiciones mínimas del motor determinista y las probabilidades de Monte Carlo, ejecuta el análisis contrafactual (*What-If*) y exporta las gráficas en alta resolución (`.png`) dentro de `resultados/`:
```bash
python src/demo_what_if.py
```

---

## 5. Resumen de Resultados Principales

### A. Rendimiento en Ordenamiento por Carrera (Promedio 2021–2025, 114 Grandes Premios)

| Modelo Evaluado | Modalidad | NDCG@10 | NDCG@20 | Spearman ($\rho$) | Top-1 Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 1. Baseline: Orden Puntos Campeonato | Heurística | 0.8501 | 0.9324 | 0.5934 | 47.12% |
| 2. Baseline: Orden Parrilla de Salida | Heurística | 0.8653 | 0.9392 | 0.6283 | 54.32% |
| 3. Clasificador Base (`LGBMClassifier`) | Futuro (Sin Parrilla) | 0.8491 | 0.9285 | 0.6012 | 44.39% |
| **4. LightGBM `lambdarank` (Propuesto)** | **Futuro (Sin Parrilla)** | **0.8487** | **0.9300** | **0.5996** | **47.88%** |
| 5. Clasificador Base (`LGBMClassifier`) | Pre-GP (Con Parrilla) | 0.8718 | 0.9382 | **0.6643** | 44.32% |
| **6. LightGBM `lambdarank` (Propuesto)** | **Pre-GP (Con Parrilla)** | **0.8767** | **0.9422** | 0.6625 | **56.21%** |

### B. Calibración de Probabilidad de Campeonato (Backtesting Global 2021–2025, 114 Rondas)

| Enfoque de Predicción de Campeonato | Brier multiclase ($\downarrow$) | -log P(campeón) ($\downarrow$) | Reducción de Error (Brier vs Determinista) |
| :--- | :---: | :---: | :---: |
| 1. Baseline: Motor Determinista Actual | 0.6498 | 1.7793 | Referencia (0.0%) |
| 2. Baseline: "Gana el Líder en Puntos" | 0.4781 | 2.1875 | -26.4% |
| 3. Clasificador Base + Monte Carlo | 0.3804 | 0.6753 | -41.5% |
| **4. LightGBM `lambdarank` + Plackett-Luce MC** | **0.3620** | **0.6134** | **-44.3% (Mejor Modelo)** |

**Definiciones.** *Brier multiclase*: en cada ronda, $\sum_i (p_i - y_i)^2$ sobre todos los pilotos ($y_i = 1$ solo para el campeón real); se promedia sobre las 114 rondas. *-log P(campeón)*: logaritmo negativo de la probabilidad asignada al campeón real (recortada a $[10^{-4}, 1]$), promediado sobre las rondas. Las versiones binarias por fila piloto-ronda usadas antes (0.0295 y 0.1138 para el determinista) se conservan en el CSV como `Brier_Binario` y `LogLoss_Binario`.

**Nota de rigor.** Solo hay 5 campeonatos evaluados. Por temporada, el modelo 4 tiene menor -log P(campeón) que el clasificador base en 4 de 5 y que el baseline del líder en 3 de 5 (lo imprime `backtest.py`). La temperatura $\tau$ se elige en 2016–2020 sobre un grid de 7 valores; en esta corrida resultó 3.0, el valor máximo del grid, por lo que el óptimo podría estar fuera de él (ver `resultados/fase5_validacion_tau.csv`).