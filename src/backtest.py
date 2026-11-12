# src/backtest.py
import pickle
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from config import DIR_DATA_PROCESSED, DIR_RESULTADOS
from simulador import SimuladorPlackettLuceMC

warnings.filterwarnings("ignore")

ANIOS_BACKTEST = [2021, 2022, 2023, 2024, 2025]
EPS = 1e-4  # Suavizado de Laplace para evitar log(0) en Log-Loss


class WrapperClasificadorRanker:
    """
    Adaptador para que el Clasificador Base (LGBMClassifier) pueda conectarse
    al mismo motor de Monte Carlo convirtiendo probabilidades en logits.
    """

    def __init__(self, clf):
        self.clf = clf

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        probs = np.clip(self.clf.predict_proba(X)[:, 1], 1e-3, 1.0 - 1e-3)
        return np.log(probs / (1.0 - probs))


def normalizar_con_suavizado(probs: np.ndarray) -> np.ndarray:
    """Aplica recorte seguro y re-normaliza para cálculo exacto de Log-Loss."""
    p = np.clip(probs, EPS, 1.0 - EPS)
    return p / np.sum(p)


# Reemplaza calcular_baseline_lider_puntos en src/backtest.py por:
def calcular_baseline_lider_puntos(
    pts_actuales: np.ndarray, vivos_mask: np.ndarray, progreso_temporada: float
) -> np.ndarray:
    """
    Baseline 'Gana el que va primero en puntos' (Sección 6 del documento):
    Asigna la predicción de campeón al piloto que lidera actualmente la tabla de puntos
    (o reparte entre líderes si hay empate en P1).
    """
    max_pts = np.max(pts_actuales)
    es_lider = (pts_actuales == max_pts).astype(float)
    return es_lider / np.sum(es_lider)


def ejecutar_backtest_completo():
    print("=" * 78)
    print("INICIANDO FASE 5: BACKTESTING HISTÓRICO RONDA POR RONDA (2021-2025)")
    print("=" * 78)

    df = pd.read_csv(DIR_DATA_PROCESSED / "f1_features_2014_2025.csv")
    with open(DIR_RESULTADOS / "modelos_entrenados.pkl", "rb") as f:
        modelos = pickle.load(f)

    # Usamos 3,000 simulaciones por cada una de las 114 rondas (= 342,000 temporadas simuladas)
    sim_lambdarank = SimuladorPlackettLuceMC(temperatura=1.15, n_simulaciones=3000)
    sim_clasificador = SimuladorPlackettLuceMC(temperatura=1.10, n_simulaciones=3000)

    historial_rondas = []

    for anio in ANIOS_BACKTEST:
        df_temp = df[df["temporada"] == anio].copy()
        rondas = sorted(df_temp["ronda"].unique())
        total_rondas = len(rondas)

        # Identificar al verdadero campeón del mundo al final de esa temporada
        pts_finales = df_temp.groupby("piloto_id")["puntos_totales_finde"].sum()
        campeon_real_id = pts_finales.idxmax()
        campeon_nombre = (
            df_temp[df_temp["piloto_id"] == campeon_real_id]["piloto_nombre"].iloc[0]
        )

        rk_fut = modelos[anio]["ranker_futuro"]
        clf_fut_wrapper = WrapperClasificadorRanker(modelos[anio]["clf_futuro"])
        feats_fut = modelos[anio]["features_futuro"]

        print(
            f"-> Simulando temporada {anio} ({total_rondas} rondas | Campeón real: {campeon_nombre})...",
            flush=True,
        )

        for r in rondas:
            progreso = r / total_rondas

            # 1. Simulación con LightGBM LambdaRank + Plackett-Luce + Monte Carlo
            res_lr = sim_lambdarank.simular_resto_temporada(df_temp, r, rk_fut, feats_fut)

            # 2. Simulación con Clasificador Base + Monte Carlo
            res_clf = sim_clasificador.simular_resto_temporada(
                df_temp, r, clf_fut_wrapper, feats_fut
            )
            mapa_prob_clf = dict(zip(res_clf["piloto_id"], res_clf["prob_campeon_mc"]))

            pts_act = res_lr["puntos_actuales"].to_numpy()
            vivos = res_lr["matematicamente_vivo"].to_numpy()
            prob_base_lider = calcular_baseline_lider_puntos(pts_act, vivos, progreso)

            gp_nombre = df_temp[df_temp["ronda"] == r]["gp_nombre"].iloc[0]

            for idx_row, fila in res_lr.iterrows():
                pid = fila["piloto_id"]
                es_campeon = 1 if pid == campeon_real_id else 0

                historial_rondas.append({
                    "temporada": anio,
                    "ronda": r,
                    "total_rondas": total_rondas,
                    "progreso": progreso,
                    "gp_nombre": gp_nombre,
                    "piloto_id": pid,
                    "piloto_codigo": fila["piloto_codigo"],
                    "piloto_nombre": fila["piloto_nombre"],
                    "constructor_nombre": fila["constructor_nombre"],
                    "puntos_actuales": fila["puntos_actuales"],
                    "techo_maximo": fila["techo_maximo"],
                    "matematicamente_vivo": int(fila["matematicamente_vivo"]),
                    "es_campeon_real": es_campeon,
                    "prob_base_determinista": fila["prob_baseline_determinista"],
                    "prob_base_lider_pts": prob_base_lider[idx_row],
                    "prob_clf_mc": mapa_prob_clf.get(pid, 0.0),
                    "prob_lambdarank_mc": fila["prob_campeon_mc"],
                    "pts_esperados_mc": fila["pts_esperados_mc"],
                    "pts_p10_mc": fila["pts_p10_mc"],
                    "pts_p90_mc": fila["pts_p90_mc"],
                })

    df_bt = pd.DataFrame(historial_rondas)
    ruta_bt_csv = DIR_RESULTADOS / "fase5_evolucion_campeonato.csv"
    df_bt.to_csv(ruta_bt_csv, index=False)

    # =========================================================================
    # CÁLCULO DE MÉTRICAS DE PROBABILIDAD (BRIER SCORE Y LOG-LOSS)
    # =========================================================================
    modelos_eval = [
        ("1. Baseline: Motor Determinista Actual", "prob_base_determinista"),
        ("2. Baseline: Líder en Puntos Actual", "prob_base_lider_pts"),
        ("3. Clasificador Base + Monte Carlo", "prob_clf_mc"),
        ("4. LightGBM LambdaRank + Plackett-Luce MC", "prob_lambdarank_mc"),
    ]

    filas_metricas = []
    for anio in ANIOS_BACKTEST + ["GLOBAL (2021-2025)"]:
        sub = df_bt if anio == "GLOBAL (2021-2025)" else df_bt[df_bt["temporada"] == anio]
        y_true = sub["es_campeon_real"].to_numpy()

        for nombre_m, col_p in modelos_eval:
            probs_raw = sub[col_p].to_numpy()
            probs_clip = np.clip(probs_raw, EPS, 1.0 - EPS)

            # Brier Score sobre todos los pilotos-ronda
            brier_global = np.mean((probs_raw - y_true) ** 2)
            # Log-Loss binario por piloto-ronda
            ll_global = log_loss(y_true, probs_clip, labels=[0, 1])

            # Probabilidad media asignada al verdadero campeón a lo largo del año
            prob_media_campeon = sub[sub["es_campeon_real"] == 1][col_p].mean() * 100.0

            # Acierto de campeón en la primera mitad de temporada (Rondas <= 50%)
            sub_mitad1 = sub[sub["progreso"] <= 0.50]
            aciertos_m1 = 0
            total_r_m1 = 0
            for (_, _), grp in sub_mitad1.groupby(["temporada", "ronda"]):
                total_r_m1 += 1
                idx_max = grp[col_p].idxmax()
                if grp.loc[idx_max, "es_campeon_real"] == 1:
                    aciertos_m1 += 1
            acc_mitad1 = (aciertos_m1 / max(1, total_r_m1)) * 100.0

            filas_metricas.append({
                "Periodo": str(anio),
                "Modelo": nombre_m,
                "Brier_Score": brier_global,
                "Log_Loss": ll_global,
                "Prob_Media_Campeon": prob_media_campeon,
                "Acc_Primera_Mitad": acc_mitad1,
            })

    df_met = pd.DataFrame(filas_metricas)
    ruta_met_csv = DIR_RESULTADOS / "fase5_metricas_campeonato.csv"
    df_met.to_csv(ruta_met_csv, index=False)

    # Imprimir Reporte en Consola
    print("\n" + "=" * 78)
    print("REPORTE DE DIAGNÓSTICO - FASE 5 (EVALUACIÓN DE PROBABILIDAD DE CAMPEONATO)")
    print("=" * 78)

    df_glob = df_met[df_met["Periodo"] == "GLOBAL (2021-2025)"]
    print("\n--- RESULTADO GLOBAL (114 Rondas evaluadas entre 2021 y 2025) ---")
    print("Nota: Menor Brier Score y menor Log-Loss indican mejor calibración probabilística.")
    print("-" * 78)
    print(
        f"{'Modelo':<43} | {'Brier':>7} | {'LogLoss':>7} | {'Prob Campeón':>12} | {'Acc 1ª Mitad':>12}"
    )
    print("-" * 78)
    for _, r in df_glob.iterrows():
        print(
            f"{r['Modelo']:<43} | {r['Brier_Score']:>7.4f} | {r['Log_Loss']:>7.4f} | "
            f"{r['Prob_Media_Campeon']:>11.2f}% | {r['Acc_Primera_Mitad']:>11.2f}%"
        )

    print("\n--- Brier Score Desglosado por Temporada (Menor es mejor) ---")
    piv_brier = df_met[df_met["Periodo"] != "GLOBAL (2021-2025)"].pivot(
        index="Modelo", columns="Periodo", values="Brier_Score"
    )
    print(piv_brier.to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n--- Evolución Muestra: Temporada 2021 (Verstappen vs Hamilton) ---")
    sub_2021 = df_bt[
        (df_bt["temporada"] == 2021)
        & (df_bt["piloto_id"].isin(["max_verstappen", "hamilton"]))
        & (df_bt["ronda"].isin([1, 5, 10, 15, 19, 21, 22]))
    ]
    piv_2021 = sub_2021.pivot(
        index=["ronda", "gp_nombre"], columns="piloto_codigo", values=["puntos_actuales", "prob_lambdarank_mc"]
    )
    for (rnd, gp_nom), row in piv_2021.iterrows():
        pts_ver = row[("puntos_actuales", "VER")]
        pts_ham = row[("puntos_actuales", "HAM")]
        pr_ver = row[("prob_lambdarank_mc", "VER")] * 100
        pr_ham = row[("prob_lambdarank_mc", "HAM")] * 100
        print(
            f"  R{rnd:02d} ({gp_nom:<24}): VER {pts_ver:5.1f} pts ({pr_ver:6.2f}%) | "
            f"HAM {pts_ham:5.1f} pts ({pr_ham:6.2f}%)"
        )

    print("-" * 78)
    print(f"Evolución completa guardada en : {ruta_bt_csv}")
    print(f"Métricas Brier/LogLoss en      : {ruta_met_csv}")
    print("=" * 78)


if __name__ == "__main__":
    ejecutar_backtest_completo()