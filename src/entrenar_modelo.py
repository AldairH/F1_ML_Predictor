# src/entrenar_modelo.py
"""
FASE 3 (v2): Learning to Rank vs modelos base.

Cambios respecto a v1:
  * Se entrenan también las temporadas de VALIDACION (2018-2020) para poder afinar el simulador
    sin tocar las temporadas de test (2021-2025).
  * Variantes extra del ranker: (a) sin contexto de campeonato, (b) relevancia = puntos de F1.
  * Baseline extra más justo: regresor de posición final (el clasificador de "terminar en puntos"
    no está diseñado para ordenar a los 20 pilotos).
  * subsample_freq=1: en LightGBM `subsample` no hace nada si subsample_freq=0.
  * Reporte de texto autocontenido en resultados/fase3_reporte.txt
"""
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker, LGBMRegressor
from scipy.stats import spearmanr
from sklearn.metrics import ndcg_score

from config import (
    ANIOS_TEST,
    ANIOS_VALIDACION,
    DIR_DATA_PROCESSED,
    DIR_RESULTADOS,
    PUNTOS_CARRERA,
    RANDOM_SEED,
)
from definiciones import FEATURES_FUTURO, FEATURES_FUTURO_SIN_CTX
from features import FEATURES_MODELO
from utils import capturar_reporte, progreso, titulo

warnings.filterwarnings("ignore")

PARAMS_LGBM = dict(
    n_estimators=150,
    learning_rate=0.03,
    num_leaves=15,
    max_depth=4,
    min_child_samples=25,
    subsample=0.8,
    subsample_freq=1,      # <- sin esto, subsample=0.8 era ignorado por LightGBM
    colsample_bytree=0.8,
    reg_alpha=1.0,
    reg_lambda=2.0,
    random_state=RANDOM_SEED,
    n_jobs=-1,
    verbose=-1,
)
LABEL_GAIN_PUNTOS = list(range(31))  # ganancia lineal en puntos (default de LightGBM es 2^i - 1)


def obtener_grupos_carrera(df: pd.DataFrame) -> np.ndarray:
    return df.groupby("race_id", sort=False).size().to_numpy()


def relevancia_puntos(df: pd.DataFrame) -> np.ndarray:
    """Relevancia = puntos de carrera que correspondían a la posición final (0 si DNF)."""
    tabla = np.array(PUNTOS_CARRERA, dtype=int)
    pos = np.clip(df["posicion_final"].to_numpy(), 1, len(tabla)) - 1
    return np.where(df["dnf"].to_numpy() == 1, 0, tabla[pos]).astype(int)


def evaluar_predicciones_carrera(df_test: pd.DataFrame, col_score: str) -> dict:
    ndcg_10, ndcg_20, spearman, top1 = [], [], [], 0
    for _, g in df_test.groupby("race_id", sort=False):
        y_rel = g["target_relevancia"].to_numpy().reshape(1, -1)
        sc = g[col_score].to_numpy().reshape(1, -1)
        ndcg_10.append(ndcg_score(y_rel, sc, k=10))
        ndcg_20.append(ndcg_score(y_rel, sc, k=20))
        rho, _ = spearmanr(-g[col_score].to_numpy(), g["posicion_final"].to_numpy())
        if not np.isnan(rho):
            spearman.append(rho)
        if g.loc[g[col_score].idxmax(), "posicion_final"] == 1:
            top1 += 1
    n = df_test["race_id"].nunique()
    return {
        "NDCG@10": float(np.mean(ndcg_10)),
        "NDCG@20": float(np.mean(ndcg_20)),
        "Spearman_rho": float(np.mean(spearman)),
        "Top1_Acc": top1 / n * 100.0,
    }


def entrenar_ranker(df_train, features, relevancia="posicion"):
    y = relevancia_puntos(df_train) if relevancia == "puntos" else df_train["target_relevancia"]
    extra = {"label_gain": LABEL_GAIN_PUNTOS} if relevancia == "puntos" else {}
    r = LGBMRanker(objective="lambdarank", metric="ndcg", **PARAMS_LGBM, **extra)
    r.fit(df_train[features], y, group=obtener_grupos_carrera(df_train))
    return r


def entrenar_clasificador_base(df_train, features):
    clf = LGBMClassifier(objective="binary", **PARAMS_LGBM)
    clf.fit(df_train[features], df_train["target_puntos"])
    return clf


def entrenar_regresor_posicion(df_train, features):
    reg = LGBMRegressor(objective="regression", **PARAMS_LGBM)
    reg.fit(df_train[features], df_train["pos_ajustada"])
    return reg


def _seguro(nombre, fn):
    """Si una variante falla (p. ej. versión de LightGBM), se omite sin tumbar todo el script."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        print(f"[AVISO] No se pudo entrenar '{nombre}': {type(e).__name__}: {e}")
        return None


def entrenar_modelos_anio(df, anio, completo):
    df_train = df[df["temporada"] < anio]
    m = {
        "features_full": FEATURES_MODELO,
        "features_futuro": FEATURES_FUTURO,
        "features_sin_ctx": FEATURES_FUTURO_SIN_CTX,
        "n_filas_train": len(df_train),
        "ranker_futuro": entrenar_ranker(df_train, FEATURES_FUTURO),
        "ranker_sin_ctx_futuro": entrenar_ranker(df_train, FEATURES_FUTURO_SIN_CTX),
        "ranker_pts_futuro": _seguro(
            "ranker_pts_futuro", lambda: entrenar_ranker(df_train, FEATURES_FUTURO, "puntos")
        ),
        "clf_futuro": entrenar_clasificador_base(df_train, FEATURES_FUTURO),
    }
    if completo:
        m["ranker_full"] = entrenar_ranker(df_train, FEATURES_MODELO)
        m["clf_full"] = entrenar_clasificador_base(df_train, FEATURES_MODELO)
        m["regresor_full"] = entrenar_regresor_posicion(df_train, FEATURES_MODELO)
        m["ranker_pts_full"] = _seguro(
            "ranker_pts_full", lambda: entrenar_ranker(df_train, FEATURES_MODELO, "puntos")
        )
    return m


def ejecutar_experimentos():
    titulo("FASE 3 (v2): LEARNING TO RANK VS MODELOS BASE")
    import lightgbm, sklearn  # noqa: E401
    print(f"Versiones: python {sys.version.split()[0]} | pandas {pd.__version__} | numpy {np.__version__} "
          f"| lightgbm {lightgbm.__version__} | sklearn {sklearn.__version__}")
    print(f"Validación (solo afinar simulador): {ANIOS_VALIDACION} | Test: {ANIOS_TEST}")

    df = pd.read_csv(DIR_DATA_PROCESSED / "f1_features_2014_2025.csv")
    df = df.sort_values(["temporada", "ronda", "posicion_final"]).reset_index(drop=True)
    print(f"Dataset: {df.shape[0]:,} filas x {df.shape[1]} columnas | temporadas {df['temporada'].min()}-{df['temporada'].max()}")

    modelos, filas = {}, []
    for anio in ANIOS_VALIDACION + ANIOS_TEST:
        es_test = anio in ANIOS_TEST
        progreso(f"-> Entrenando modelos para {anio} (train 2014-{anio-1})...")
        modelos[anio] = entrenar_modelos_anio(df, anio, completo=es_test)
        if not es_test:
            continue

        d = df[df["temporada"] == anio].copy()
        M = modelos[anio]
        d["s_puntos"] = d["puntos_acum_previos"] - d["piloto_pos_media_5"] * 0.01
        d["s_parrilla"] = -d["parrilla"]
        d["s_clf_fut"] = M["clf_futuro"].predict_proba(d[FEATURES_FUTURO])[:, 1]
        d["s_lr_fut"] = M["ranker_futuro"].predict(d[FEATURES_FUTURO])
        d["s_clf_full"] = M["clf_full"].predict_proba(d[FEATURES_MODELO])[:, 1]
        d["s_lr_full"] = M["ranker_full"].predict(d[FEATURES_MODELO])
        d["s_reg_full"] = -M["regresor_full"].predict(d[FEATURES_MODELO])
        mapa = [
            ("1. Baseline: Orden Puntos Campeonato", "s_puntos", "Heurística"),
            ("2. Baseline: Orden Parrilla Salida", "s_parrilla", "Heurística"),
            ("3. Clasificador Base (Sin Parrilla)", "s_clf_fut", "Futuro (Monte Carlo)"),
            ("4. LightGBM LambdaRank (Sin Parrilla)", "s_lr_fut", "Futuro (Monte Carlo)"),
            ("5. Clasificador Base (Con Parrilla)", "s_clf_full", "Pre-GP (Domingo)"),
            ("6. LightGBM LambdaRank (Con Parrilla)", "s_lr_full", "Pre-GP (Domingo)"),
            ("7. Regresor de Posición (Con Parrilla)", "s_reg_full", "Pre-GP (Domingo)"),
        ]
        if M["ranker_pts_futuro"] is not None:
            d["s_lrp_fut"] = M["ranker_pts_futuro"].predict(d[FEATURES_FUTURO])
            mapa.append(("8. LambdaRank Relevancia=Puntos (Sin Parrilla)", "s_lrp_fut", "Futuro (Monte Carlo)"))
        if M["ranker_pts_full"] is not None:
            d["s_lrp_full"] = M["ranker_pts_full"].predict(d[FEATURES_MODELO])
            mapa.append(("9. LambdaRank Relevancia=Puntos (Con Parrilla)", "s_lrp_full", "Pre-GP (Domingo)"))
        for nombre, col, modalidad in mapa:
            filas.append({"Temporada": anio, "Modalidad": modalidad, "Modelo": nombre,
                          **evaluar_predicciones_carrera(d, col)})

    res = pd.DataFrame(filas)
    res.to_csv(DIR_RESULTADOS / "fase3_metricas_ranking.csv", index=False)
    with open(DIR_RESULTADOS / "modelos_entrenados.pkl", "wb") as f:
        pickle.dump(modelos, f)

    n_gp = df[df["temporada"].isin(ANIOS_TEST)]["race_id"].nunique()
    titulo(f"RESULTADOS DE RANKING (promedio macro de {len(ANIOS_TEST)} temporadas de test, {n_gp} GPs)")
    macro = res.groupby("Modelo")[["NDCG@10", "NDCG@20", "Spearman_rho", "Top1_Acc"]].mean()
    print(macro.to_string(float_format=lambda x: f"{x:8.4f}"))

    titulo("NDCG@10 POR TEMPORADA", ch="-")
    print(res.pivot(index="Modelo", columns="Temporada", values="NDCG@10").to_string(float_format=lambda x: f"{x:.4f}"))
    titulo("SPEARMAN POR TEMPORADA", ch="-")
    print(res.pivot(index="Modelo", columns="Temporada", values="Spearman_rho").to_string(float_format=lambda x: f"{x:.4f}"))
    titulo("TOP-1 ACC (%) POR TEMPORADA  (ojo: solo 22-24 carreras por temporada, muy ruidoso)", ch="-")
    print(res.pivot(index="Modelo", columns="Temporada", values="Top1_Acc").to_string(float_format=lambda x: f"{x:.1f}"))

    titulo("CUANTAS TEMPORADAS GANA EL RANKER AL CLASIFICADOR (mismo conjunto de features)", ch="-")
    pv = res.pivot(index="Temporada", columns="Modelo", values="NDCG@10")
    ps = res.pivot(index="Temporada", columns="Modelo", values="Spearman_rho")
    for etiqueta, a, b in [("Con parrilla", "6. LightGBM LambdaRank (Con Parrilla)", "5. Clasificador Base (Con Parrilla)"),
                           ("Sin parrilla", "4. LightGBM LambdaRank (Sin Parrilla)", "3. Clasificador Base (Sin Parrilla)")]:
        print(f"  {etiqueta}: NDCG@10 gana en {(pv[a] > pv[b]).sum()}/{len(pv)} temporadas | "
              f"Spearman gana en {(ps[a] > ps[b]).sum()}/{len(ps)} temporadas")

    titulo("TOP 10 FEATURES POR GANANCIA (ranker_full, modelo de 2025)", ch="-")
    try:
        rk = modelos[2025]["ranker_full"]
        imp = pd.Series(rk.booster_.feature_importance(importance_type="gain"), index=FEATURES_MODELO)
        print((imp / imp.sum() * 100).sort_values(ascending=False).head(10).to_string(float_format=lambda x: f"{x:6.2f} %"))
    except Exception as e:  # noqa: BLE001
        print(f"(no disponible: {type(e).__name__})")

    print(f"\nModelos guardados en: {DIR_RESULTADOS / 'modelos_entrenados.pkl'}")
    print(f"Métricas en        : {DIR_RESULTADOS / 'fase3_metricas_ranking.csv'}")


if __name__ == "__main__":
    with capturar_reporte(DIR_RESULTADOS / "fase3_reporte.txt"):
        ejecutar_experimentos()
    print(f"\n>>> Reporte guardado en {DIR_RESULTADOS / 'fase3_reporte.txt'}", file=sys.stderr)
