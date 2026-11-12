# src/api.py
import pickle
from typing import List, Optional
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import DIR_DATA_PROCESSED, DIR_RESULTADOS, PUNTOS_CARRERA, PUNTOS_SPRINT
from simulador import SimuladorPlackettLuceMC, MotorDeterministaF1
from demo_what_if import calcular_condicion_determinista_exacta

app = FastAPI(title="F1 ML Championship Predictor API", version="1.0.0")

# Permitir peticiones desde el frontend de React (Vite corre en el puerto 5173)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cargar datos y modelos en memoria al iniciar el servidor
DF_FEATURES = pd.read_csv(DIR_DATA_PROCESSED / "f1_features_2014_2025.csv")
DF_EVOLUCION = pd.read_csv(DIR_RESULTADOS / "fase5_evolucion_campeonato.csv")
DF_METRICAS_RANK = pd.read_csv(DIR_RESULTADOS / "fase3_metricas_ranking.csv")
DF_METRICAS_CAMP = pd.read_csv(DIR_RESULTADOS / "fase5_metricas_campeonato.csv")

with open(DIR_RESULTADOS / "modelos_entrenados.pkl", "rb") as f:
    MODELOS = pickle.load(f)


# Esquemas Pydantic para el simulador personalizado / temporada actual
class PilotoCustomInput(BaseModel):
    piloto_id: str
    piloto_codigo: str
    piloto_nombre: str
    constructor_nombre: str
    puntos_actuales: float
    ritmo_posicion_media: float = 5.0   # Ej: 1.5 (domina) a 18.0 (fondo)
    parrilla_media: float = 5.0         # Clasificación promedio
    tasa_dnf: float = 0.08              # 0.0 a 0.40


class SimulacionCustomRequest(BaseModel):
    carreras_restantes: int = 5
    sprints_restantes: int = 2
    n_simulaciones: int = 5000
    temperatura: float = 1.15
    piloto_foco_id: Optional[str] = None
    pilotos: List[PilotoCustomInput]


@app.get("/api/resumen-metricas")
def obtener_metricas():
    """Devuelve las tablas oficiales de Fase 3 y Fase 5 para mostrar en el Dashboard."""
    rank_macro = (
        DF_METRICAS_RANK.groupby("Modelo", as_index=False)[
            ["NDCG@10", "NDCG@20", "Spearman_rho", "Top1_Acc"]
        ]
        .mean()
        .sort_values("Modelo")
        .to_dict(orient="records")
    )
    camp_global = DF_METRICAS_CAMP[
        DF_METRICAS_CAMP["Periodo"] == "GLOBAL (2021-2025)"
    ].to_dict(orient="records")
    return {"ranking_macro": rank_macro, "campeonato_global": camp_global}


@app.get("/api/temporadas/{anio}/rondas")
def listar_rondas_temporada(anio: int):
    sub = DF_FEATURES[DF_FEATURES["temporada"] == anio]
    if sub.empty:
        raise HTTPException(status_code=404, detail="Temporada no encontrada")
    rondas = (
        sub[["ronda", "gp_nombre", "fecha"]]
        .drop_duplicates()
        .sort_values("ronda")
        .to_dict(orient="records")
    )
    return {"temporada": anio, "total_rondas": len(rondas), "rondas": rondas}


@app.get("/api/simular-historico/{anio}/{ronda}")
def simular_corte_historico(
    anio: int,
    ronda: int,
    n_simulaciones: int = 5000,
    temperatura: float = 1.15,
    solo_vivos: bool = False,
):
    """
    Ejecuta en vivo el motor Determinista + LightGBM LambdaRank + Plackett-Luce MC
    para cualquier temporada (2021-2025) y ronda seleccionada.
    """
    if anio not in MODELOS:
        raise HTTPException(status_code=400, detail="Usa una temporada entre 2021 y 2025")

    df_temp = DF_FEATURES[DF_FEATURES["temporada"] == anio].copy()
    rk_fut = MODELOS[anio]["ranker_futuro"]
    feats_fut = MODELOS[anio]["features_futuro"]

    sim = SimuladorPlackettLuceMC(temperatura=temperatura, n_simulaciones=n_simulaciones)
    tabla = sim.simular_resto_temporada(df_temp, ronda, rk_fut, feats_fut)

    df_futuro = df_temp[df_temp["ronda"] > ronda]
    n_carreras_rest = int(df_futuro["ronda"].nunique())
    n_sprints_rest = int(
        (df_futuro.groupby("ronda")["puntos_sprint"].max() > 0).sum()
        if not df_futuro.empty
        else 0
    )
    max_pts_rest = float(n_carreras_rest * 25 + n_sprints_rest * 8)
    pts_lider = float(tabla["puntos_actuales"].max())

    # Añadir la condición determinista exacta para cada piloto frente al líder
    condiciones = []
    for _, row in tabla.iterrows():
        cond = calcular_condicion_determinista_exacta(
            float(row["puntos_actuales"]), pts_lider, n_carreras_rest, n_sprints_rest
        )
        condiciones.append(cond)
    tabla["condicion_determinista"] = condiciones

    if solo_vivos:
        tabla = tabla[tabla["matematicamente_vivo"]].copy()

    # Evolución histórica de los 4 primeros pilotos para la gráfica de línea
    top_ids = tabla.head(4)["piloto_id"].tolist()
    evolucion = (
        DF_EVOLUCION[
            (DF_EVOLUCION["temporada"] == anio)
            & (DF_EVOLUCION["piloto_id"].isin(top_ids))
        ][["ronda", "gp_nombre", "piloto_codigo", "piloto_nombre", "puntos_actuales", "prob_lambdarank_mc", "prob_base_determinista"]]
        .sort_values(["ronda", "piloto_codigo"])
        .to_dict(orient="records")
    )

    gp_actual = df_temp[df_temp["ronda"] == ronda]["gp_nombre"].iloc[0]

    return {
        "temporada": anio,
        "ronda": ronda,
        "gp_nombre": gp_actual,
        "carreras_restantes": n_carreras_rest,
        "sprints_restantes": n_sprints_rest,
        "puntos_maximos_en_juego": max_pts_rest,
        "total_pilotos": len(df_temp["piloto_id"].unique()),
        "pilotos_vivos": int(tabla["matematicamente_vivo"].sum()),
        "resultados": tabla.to_dict(orient="records"),
        "evolucion_top": evolucion,
    }


@app.post("/api/simular-custom")
def simular_temporada_custom(req: SimulacionCustomRequest):
    """
    Recibe datos ingresados por el usuario (temporada actual o escenario '¿Y si...?'),
    construye el vector de 35 features para el modelo LightGBM 2025, obtiene los scores
    y corre el acoplamiento Plackett-Luce + Monte Carlo en tiempo real.
    """
    rk_2025 = MODELOS[2025]["ranker_futuro"]
    feats_fut = MODELOS[2025]["features_futuro"]

    df_pil = pd.DataFrame([p.model_dump() for p in req.pilotos])
    if df_pil.empty:
        raise HTTPException(status_code=400, detail="Debes enviar al menos 2 pilotos")

    max_pts_rest = float(req.carreras_restantes * 25 + req.sprints_restantes * 8)
    pts_series = pd.Series(df_pil["puntos_actuales"].values, index=df_pil["piloto_id"])
    df_det = MotorDeterministaF1.evaluar_supervivencia_matematica(pts_series, max_pts_rest)

    # Mapear el ritmo de posición (1..20) a puntos medios esperados por carrera para alimentar las features de LightGBM
    mapa_pts_aprox = np.interp(
        df_pil["ritmo_posicion_media"],
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20],
        [24, 18, 15, 12, 10, 8, 6, 4, 2, 1, 0.4, 0.1, 0.0],
    )

    max_pts_act = max(1.0, float(df_pil["puntos_actuales"].max()))

    # Construir matriz sintética de las 35 features que espera LightGBM LambdaRank
    X_custom = pd.DataFrame(index=df_pil.index)
    X_custom["ronda"] = 15
    X_custom["puntos_acum_previos"] = df_pil["puntos_actuales"]
    X_custom["victorias_temp_previas"] = np.maximum(0, np.round((df_pil["puntos_actuales"] / 25.0) * (3.0 / df_pil["ritmo_posicion_media"])))
    X_custom["podios_temp_previos"] = np.maximum(0, np.round((df_pil["puntos_actuales"] / 15.0) * (4.0 / df_pil["ritmo_posicion_media"])))
    X_custom["gap_puntos_lider"] = max_pts_act - df_pil["puntos_actuales"]
    X_custom["ratio_puntos_lider"] = df_pil["puntos_actuales"] / max_pts_act
    X_custom["pos_campeonato_previa"] = df_pil["puntos_actuales"].rank(ascending=False, method="min")
    X_custom["piloto_carreras_previas"] = 80

    for w in [3, 5, 10]:
        X_custom[f"piloto_pos_media_{w}"] = df_pil["ritmo_posicion_media"]
        X_custom[f"piloto_pts_media_{w}"] = mapa_pts_aprox
        X_custom[f"piloto_dnf_rate_{w}"] = df_pil["tasa_dnf"]

    X_custom["piloto_pos_ewma_5"] = df_pil["ritmo_posicion_media"]
    X_custom["piloto_parrilla_media_3"] = df_pil["parrilla_media"]
    X_custom["piloto_parrilla_media_5"] = df_pil["parrilla_media"]
    X_custom["piloto_delta_pos_media_5"] = df_pil["parrilla_media"] - df_pil["ritmo_posicion_media"]

    for w in [3, 5]:
        X_custom[f"equipo_pos_media_{w}"] = df_pil["ritmo_posicion_media"]
        X_custom[f"equipo_mejor_pos_{w}"] = np.maximum(1.0, df_pil["ritmo_posicion_media"] - 1.0)
        X_custom[f"equipo_pts_media_{w}"] = mapa_pts_aprox * 1.75
        X_custom[f"equipo_parrilla_media_{w}"] = df_pil["parrilla_media"]

    X_custom["equipo_dnf_rate_10"] = df_pil["tasa_dnf"]
    X_custom["equipo_pts_temp_previos"] = df_pil["puntos_actuales"] * 1.6
    X_custom["piloto_circuito_visitas"] = 4
    X_custom["piloto_circuito_pos_media"] = df_pil["ritmo_posicion_media"]
    X_custom["equipo_circuito_pos_media"] = df_pil["ritmo_posicion_media"]
    X_custom["piloto_vs_equipo_pos_5"] = 0.0

    # Predecir scores con LightGBM LambdaRank
    scores_lgbm = rk_2025.predict(X_custom[feats_fut])

    # Simular N temporadas restantes con Plackett-Luce + Monte Carlo
    sim = SimuladorPlackettLuceMC(temperatura=req.temperatura, n_simulaciones=req.n_simulaciones)
    n_pil = len(df_pil)
    acumulado_mc = np.tile(df_pil["puntos_actuales"].to_numpy(dtype=np.float32), (req.n_simulaciones, 1))
    tasas_dnf = df_pil["tasa_dnf"].to_numpy()

    for _ in range(req.sprints_restantes):
        acumulado_mc += sim.simular_carrera_plackett_luce(scores_lgbm, tasas_dnf=None, es_sprint=True)

    for _ in range(req.carreras_restantes):
        acumulado_mc += sim.simular_carrera_plackett_luce(scores_lgbm, tasas_dnf=tasas_dnf, es_sprint=False)

    desempate = df_pil["puntos_actuales"].to_numpy(dtype=np.float32) * 1e-4
    ganadores = np.argmax(acumulado_mc + desempate, axis=1)
    conteo = np.bincount(ganadores, minlength=n_pil)
    prob_mc = conteo / req.n_simulaciones

    res = df_pil.merge(df_det, on="piloto_id")
    res["score_lambdarank"] = np.round(scores_lgbm, 3)
    res["prob_victoria_gp_pl"] = sim.probabilidades_victoria_plackett_luce(scores_lgbm)
    res["pts_esperados_mc"] = acumulado_mc.mean(axis=0)
    res["pts_p10_mc"] = np.percentile(acumulado_mc, 10, axis=0)
    res["pts_p90_mc"] = np.percentile(acumulado_mc, 90, axis=0)
    res["prob_campeon_mc"] = np.where(res["matematicamente_vivo"], prob_mc, 0.0)
    if res["prob_campeon_mc"].sum() > 0:
        res["prob_campeon_mc"] /= res["prob_campeon_mc"].sum()

    pts_objetivo = float(res["puntos_actuales"].max())
    if req.piloto_foco_id and req.piloto_foco_id in res["piloto_id"].values:
        # Si eligió un rival o piloto foco, comparamos también contra el líder
        pass

    res["condicion_determinista"] = [
        calcular_condicion_determinista_exacta(
            float(r["puntos_actuales"]),
            pts_objetivo,
            req.carreras_restantes,
            req.sprints_restantes,
        )
        for _, r in res.iterrows()
    ]

    res = res.sort_values(["prob_campeon_mc", "puntos_actuales"], ascending=False).reset_index(drop=True)
    return {
        "puntos_maximos_en_juego": max_pts_rest,
        "pilotos_vivos": int(res["matematicamente_vivo"].sum()),
        "resultados": res.to_dict(orient="records"),
    }


if __name__ == "__main__":
    import uvicorn
    print("Iniciando servidor FastAPI en http://127.0.0.1:8000 ...")
    uvicorn.run(app, host="127.0.0.1", port=8000)