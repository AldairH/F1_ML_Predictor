# src/entrenar_modelo.py
import pickle
import warnings
import numpy as np
import pandas as pd
from lightgbm import LGBMRanker, LGBMClassifier
from sklearn.metrics import ndcg_score
from scipy.stats import spearmanr

from config import DIR_DATA_PROCESSED, DIR_RESULTADOS, RANDOM_SEED
from features import FEATURES_MODELO

warnings.filterwarnings("ignore")

# Features para simular carreras futuras donde aún no se corre la Qualy del sábado
FEATURES_FUTURO = [
    f for f in FEATURES_MODELO if f not in ("parrilla", "parrilla_vs_media_piloto")
]

ANIOS_EVALUACION = [2021, 2022, 2023, 2024, 2025]


def obtener_grupos_carrera(df: pd.DataFrame) -> np.ndarray:
    """Devuelve el conteo de pilotos por cada carrera para LightGBM lambdarank."""
    return df.groupby("race_id", sort=False).size().to_numpy()


def evaluar_predicciones_carrera(df_test: pd.DataFrame, col_score: str) -> dict:
    """
    Calcula NDCG@10, NDCG@20, Correlación de Spearman y Top-1 Accuracy
    promediados carrera por carrera.
    """
    ndcg_10_list = []
    ndcg_20_list = []
    spearman_list = []
    top1_aciertos = 0

    for _, grupo in df_test.groupby("race_id", sort=False):
        y_rel = grupo["target_relevancia"].to_numpy().reshape(1, -1)
        scores = grupo[col_score].to_numpy().reshape(1, -1)

        # NDCG (usa las ganancias de relevancia reales vs los scores predichos)
        ndcg_10_list.append(ndcg_score(y_rel, scores, k=10))
        ndcg_20_list.append(ndcg_score(y_rel, scores, k=20))

        # Correlación de Spearman entre orden predicho (-score) y posición final real
        pos_real = grupo["posicion_final"].to_numpy()
        rho, _ = spearmanr(-grupo[col_score].to_numpy(), pos_real)
        if not np.isnan(rho):
            spearman_list.append(rho)

        # ¿El piloto con mayor score ganó realmente la carrera (P1)?
        idx_pred_ganador = grupo[col_score].idxmax()
        if grupo.loc[idx_pred_ganador, "posicion_final"] == 1:
            top1_aciertos += 1

    total_carreras = df_test["race_id"].nunique()
    return {
        "NDCG@10": np.mean(ndcg_10_list),
        "NDCG@20": np.mean(ndcg_20_list),
        "Spearman_rho": np.mean(spearman_list),
        "Top1_Acc": (top1_aciertos / total_carreras) * 100.0,
    }


def entrenar_ranker(df_train: pd.DataFrame, features: list) -> LGBMRanker:
    """Entrena el modelo Learning to Rank (LightGBM con objetivo lambdarank)."""
    grupos_train = obtener_grupos_carrera(df_train)
    ranker = LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        ndcg_eval_at=[5, 10],
        n_estimators=150,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=4,
        min_child_samples=25,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    ranker.fit(
        df_train[features],
        df_train["target_relevancia"],
        group=grupos_train,
    )
    return ranker


def entrenar_clasificador_base(df_train: pd.DataFrame, features: list) -> LGBMClassifier:
    """Entrena un modelo base de clasificación (probabilidad de terminar en Top 10 / Puntos)."""
    clf = LGBMClassifier(
        objective="binary",
        n_estimators=150,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=4,
        min_child_samples=25,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(df_train[features], df_train["target_puntos"])
    return clf


def ejecutar_experimentos():
    print("=" * 72)
    print("INICIANDO FASE 3: LEARNING TO RANK (LAMBDARANK) VS MODELOS BASE")
    print("=" * 72)

    ruta_datos = DIR_DATA_PROCESSED / "f1_features_2014_2025.csv"
    df = pd.read_csv(ruta_datos)
    df = df.sort_values(["temporada", "ronda", "posicion_final"]).reset_index(drop=True)

    resultados_globales = []
    modelos_guardados = {}

    for anio_test in ANIOS_EVALUACION:
        df_train = df[df["temporada"] < anio_test].copy()
        df_test = df[df["temporada"] == anio_test].copy()

        print(f"-> Backtest Ranking {anio_test} (Train: 2014-{anio_test-1}, {len(df_train):,} filas | Test: {anio_test}, {df_test['race_id'].nunique()} GPs)...")

        # 1. Baselines Heurísticos en Test
        df_test["score_base_puntos"] = df_test["puntos_acum_previos"] - (df_test["piloto_pos_media_5"] * 0.01)
        df_test["score_base_parrilla"] = -df_test["parrilla"]

        # 2. Escenario A: Pre-GP (Con Parrilla de salida conocida - 37 features)
        ranker_full = entrenar_ranker(df_train, FEATURES_MODELO)
        clf_full = entrenar_clasificador_base(df_train, FEATURES_MODELO)

        df_test["score_lambdarank_full"] = ranker_full.predict(df_test[FEATURES_MODELO])
        df_test["score_clf_full"] = clf_full.predict_proba(df_test[FEATURES_MODELO])[:, 1]

        # 3. Escenario B: Simulación Futura / Monte Carlo (Sin Parrilla del día - 35 features)
        ranker_futuro = entrenar_ranker(df_train, FEATURES_FUTURO)
        clf_futuro = entrenar_clasificador_base(df_train, FEATURES_FUTURO)

        df_test["score_lambdarank_futuro"] = ranker_futuro.predict(df_test[FEATURES_FUTURO])
        df_test["score_clf_futuro"] = clf_futuro.predict_proba(df_test[FEATURES_FUTURO])[:, 1]

        # Guardar modelos de esta ventana temporal para Fase 4 y Fase 5
        modelos_guardados[anio_test] = {
            "ranker_full": ranker_full,
            "clf_full": clf_full,
            "ranker_futuro": ranker_futuro,
            "clf_futuro": clf_futuro,
            "features_full": FEATURES_MODELO,
            "features_futuro": FEATURES_FUTURO,
        }

        # Evaluar todos los enfoques en la temporada anio_test
        mapa_modelos = [
            ("1. Baseline: Orden Puntos Campeonato", "score_base_puntos", "Heurística"),
            ("2. Baseline: Orden Parrilla Salida", "score_base_parrilla", "Heurística"),
            ("3. Clasificador Base (Sin Parrilla)", "score_clf_futuro", "Futuro (Monte Carlo)"),
            ("4. LightGBM LambdaRank (Sin Parrilla)", "score_lambdarank_futuro", "Futuro (Monte Carlo)"),
            ("5. Clasificador Base (Con Parrilla)", "score_clf_full", "Pre-GP (Domingo)"),
            ("6. LightGBM LambdaRank (Con Parrilla)", "score_lambdarank_full", "Pre-GP (Domingo)"),
        ]

        for nombre_mod, col_sc, modalidad in mapa_modelos:
            metricas = evaluar_predicciones_carrera(df_test, col_sc)
            resultados_globales.append({
                "Temporada": anio_test,
                "Modalidad": modalidad,
                "Modelo": nombre_mod,
                **metricas,
            })

    df_res = pd.DataFrame(resultados_globales)
    ruta_csv_metricas = DIR_RESULTADOS / "fase3_metricas_ranking.csv"
    df_res.to_csv(ruta_csv_metricas, index=False)

    ruta_pkl_modelos = DIR_RESULTADOS / "modelos_entrenados.pkl"
    with open(ruta_pkl_modelos, "wb") as f:
        pickle.dump(modelos_guardados, f)

    # Imprimir Reporte Consolidado
    print("\n" + "=" * 72)
    print("REPORTE DE DIAGNÓSTICO - FASE 3 (EVALUACIÓN LEARNING TO RANK 2021-2025)")
    print("=" * 72)
    resumen = (
        df_res.groupby("Modelo", as_index=False)[["NDCG@10", "NDCG@20", "Spearman_rho", "Top1_Acc"]]
        .mean()
        .sort_values("Modelo")
    )
    print("\n--- Promedio Macro en 5 Temporadas de Prueba (2021-2025, 114 Grandes Premios) ---")
    print(f"{'Modelo':<40} | {'NDCG@10':>8} | {'NDCG@20':>8} | {'Spearman':>8} | {'Top-1 Acc':>9}")
    print("-" * 72)
    for _, row in resumen.iterrows():
        print(
            f"{row['Modelo']:<40} | {row['NDCG@10']:>8.4f} | {row['NDCG@20']:>8.4f} | "
            f"{row['Spearman_rho']:>8.4f} | {row['Top1_Acc']:>8.2f}%"
        )

    print("\n--- Desglose por Temporada: LightGBM LambdaRank (Con Parrilla vs Sin Parrilla) ---")
    for anio in ANIOS_EVALUACION:
        sub_full = df_res[(df_res["Temporada"] == anio) & (df_res["Modelo"].str.contains("6."))].iloc[0]
        sub_fut = df_res[(df_res["Temporada"] == anio) & (df_res["Modelo"].str.contains("4."))].iloc[0]
        print(
            f"  {anio} -> [Con Parrilla] NDCG@10: {sub_full['NDCG@10']:.4f}, Spearman: {sub_full['Spearman_rho']:.4f} | "
            f"[Sin Parrilla] NDCG@10: {sub_fut['NDCG@10']:.4f}, Spearman: {sub_fut['Spearman_rho']:.4f}"
        )

    # Importancia de variables del último modelo entrenado (2025)
    print("\n--- Top 10 Variables Más Importantes en LightGBM LambdaRank (Ganancia) ---")
    rk_2025 = modelos_guardados[2025]["ranker_full"]
    imp = pd.Series(
        rk_2025.booster_.feature_importance(importance_type="gain"),
        index=FEATURES_MODELO,
    ).sort_values(ascending=False)
    imp_pct = (imp / imp.sum()) * 100.0
    for feat, val in imp_pct.head(10).items():
        print(f"  {feat:<28} : {val:>6.2f}% de ganancia total")

    print("-" * 72)
    print(f"Modelos guardados en  : {ruta_pkl_modelos}")
    print(f"Métricas guardadas en : {ruta_csv_metricas}")
    print("=" * 72)


if __name__ == "__main__":
    ejecutar_experimentos()