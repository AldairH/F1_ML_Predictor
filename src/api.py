# src/api.py  (v2)
import pickle
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import DIR_DATA_PROCESSED, DIR_RESULTADOS, puntos_maximos_en_juego, reglas_puntos
from demo_what_if import calcular_condicion_determinista_exacta
from simulador import (
    Escenario,
    MotorDeterministaF1,
    SimuladorPlackettLuceMC,
    cargar_config_simulacion,
    obtener_predictor_oficial,
    simular_escenario,
)

app = FastAPI(title="F1 ML Championship Predictor API", version="2.0.0")

# Con allow_origins=["*"] el navegador rechaza credenciales; el frontend no las usa.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

DF_FEATURES = pd.read_csv(DIR_DATA_PROCESSED / "f1_features_2014_2025.csv").sort_values(["race_id", "posicion_final"]).reset_index(drop=True)
DF_EVOLUCION = pd.read_csv(DIR_RESULTADOS / "fase5_evolucion_campeonato.csv")
DF_METRICAS_RANK = pd.read_csv(DIR_RESULTADOS / "fase3_metricas_ranking.csv")
DF_METRICAS_CAMP = pd.read_csv(DIR_RESULTADOS / "fase5_metricas_campeonato.csv")
with open(DIR_RESULTADOS / "modelos_entrenados.pkl", "rb") as f:
    MODELOS = pickle.load(f)
CFG_SIM = cargar_config_simulacion() 


class PilotoCustomInput(BaseModel):
    piloto_id: str
    piloto_codigo: str
    piloto_nombre: str
    constructor_nombre: str
    puntos_actuales: float
    ritmo_posicion_media: float = 5.0
    parrilla_media: float = 5.0
    tasa_dnf: float = 0.08


class SimulacionCustomRequest(BaseModel):
    carreras_restantes: int = 5
    sprints_restantes: int = 2
    n_simulaciones: int = 5000
    temperatura: float = 1.15          # se mantiene por compatibilidad; se usa la temperatura afinada
    piloto_foco_id: Optional[str] = None
    pilotos: List[PilotoCustomInput]


@app.get("/api/resumen-metricas")
def obtener_metricas():
    rank_macro = (
        DF_METRICAS_RANK.groupby("Modelo", as_index=False)[["NDCG@10", "NDCG@20", "Spearman_rho", "Top1_Acc"]]
        .mean().sort_values("Modelo").to_dict(orient="records")
    )
    camp_global = DF_METRICAS_CAMP[DF_METRICAS_CAMP["Periodo"] == "GLOBAL (2021-2025)"].to_dict(orient="records")
    return {"ranking_macro": rank_macro, "campeonato_global": camp_global}


@app.get("/api/temporadas/{anio}/rondas")
def listar_rondas_temporada(anio: int):
    sub = DF_FEATURES[DF_FEATURES["temporada"] == anio]
    if sub.empty:
        raise HTTPException(status_code=404, detail="Temporada no encontrada")
    rondas = sub[["ronda", "gp_nombre", "fecha"]].drop_duplicates().sort_values("ronda").to_dict(orient="records")
    return {"temporada": anio, "total_rondas": len(rondas), "rondas": rondas}


@app.get("/api/simular-historico/{anio}/{ronda}")
def simular_corte_historico(anio: int, ronda: int, n_simulaciones: int = 5000, solo_vivos: bool = False):
    """Motor determinista + modelo oficial + Plackett-Luce + Monte Carlo con efectos comunes."""
    if anio not in MODELOS or anio < 2021:
        raise HTTPException(status_code=400, detail="Usa una temporada entre 2021 y 2025")
    df_temp = DF_FEATURES[DF_FEATURES["temporada"] == anio]
    if ronda not in set(df_temp["ronda"]):
        raise HTTPException(status_code=404, detail="Ronda no encontrada")

    pred, feats, params, clave = obtener_predictor_oficial(MODELOS[anio], CFG_SIM)
    sim = SimuladorPlackettLuceMC(params=params, n_simulaciones=n_simulaciones)
    tabla = sim.simular_resto_temporada(DF_FEATURES, anio, ronda, pred, feats)

    df_futuro = df_temp[df_temp["ronda"] > ronda]
    n_carreras_rest = int(df_futuro["ronda"].nunique())
    n_sprints_rest = int((df_futuro.groupby("ronda")["puntos_sprint"].max() > 0).sum()) if not df_futuro.empty else 0
    max_pts_rest = puntos_maximos_en_juego(anio, n_carreras_rest, n_sprints_rest)
    pts_lider = float(tabla["puntos_actuales"].max())

    tabla["condicion_determinista"] = [
        calcular_condicion_determinista_exacta(float(r["puntos_actuales"]), pts_lider, n_carreras_rest, n_sprints_rest, temporada=anio)
        for _, r in tabla.iterrows()
    ]
    if solo_vivos:
        tabla = tabla[tabla["matematicamente_vivo"]].copy()

    top_ids = tabla.head(4)["piloto_id"].tolist()
    evolucion = (
        DF_EVOLUCION[(DF_EVOLUCION["temporada"] == anio) & (DF_EVOLUCION["piloto_id"].isin(top_ids))]
        [["ronda", "gp_nombre", "piloto_codigo", "piloto_nombre", "puntos_actuales", "prob_lambdarank_mc", "prob_base_determinista"]]
        .sort_values(["ronda", "piloto_codigo"]).to_dict(orient="records")
    )
    gp_actual = df_temp[df_temp["ronda"] == ronda]["gp_nombre"].iloc[0]
    return {
        "temporada": anio, "ronda": ronda, "gp_nombre": gp_actual,
        "carreras_restantes": n_carreras_rest, "sprints_restantes": n_sprints_rest,
        "puntos_maximos_en_juego": max_pts_rest,
        "total_pilotos": len(tabla), "pilotos_vivos": int(tabla["matematicamente_vivo"].sum()),
        "resultados": tabla.to_dict(orient="records"), "evolucion_top": evolucion,
        "modelo_usado": clave,
        "tau_usado": params["tau"]
    }


@app.post("/api/simular-custom")
def simular_temporada_custom(req: SimulacionCustomRequest):

    if len(req.pilotos) < 2:
        raise HTTPException(status_code=400, detail="Debes enviar al menos 2 pilotos")
    pred, feats, params, clave = obtener_predictor_oficial(MODELOS[2025], CFG_SIM)

    df_pil = pd.DataFrame([p.model_dump() for p in req.pilotos])
    n_pil = len(df_pil)
    R = max(0, int(req.carreras_restantes))
    n_sp = min(max(0, int(req.sprints_restantes)), R)
    max_pts_rest = puntos_maximos_en_juego(2025, R, n_sp)
    pts_series = pd.Series(df_pil["puntos_actuales"].values, index=pd.Index(df_pil["piloto_id"], name="piloto_id"))
    df_det = MotorDeterministaF1.evaluar_supervivencia_matematica(pts_series, max_pts_rest).drop(columns=["puntos_actuales"])

    mapa_pts_aprox = np.interp(
        df_pil["ritmo_posicion_media"], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20], [24, 18, 15, 12, 10, 8, 6, 4, 2, 1, 0.4, 0.1, 0.0]
    )
    max_pts_act = max(1.0, float(df_pil["puntos_actuales"].max()))
    X = pd.DataFrame(index=df_pil.index)
    X["ronda"] = 15
    X["puntos_acum_previos"] = df_pil["puntos_actuales"]
    X["victorias_temp_previas"] = np.maximum(0, np.round((df_pil["puntos_actuales"] / 25.0) * (3.0 / df_pil["ritmo_posicion_media"])))
    X["podios_temp_previos"] = np.maximum(0, np.round((df_pil["puntos_actuales"] / 15.0) * (4.0 / df_pil["ritmo_posicion_media"])))
    X["gap_puntos_lider"] = max_pts_act - df_pil["puntos_actuales"]
    X["ratio_puntos_lider"] = df_pil["puntos_actuales"] / max_pts_act
    X["pos_campeonato_previa"] = df_pil["puntos_actuales"].rank(ascending=False, method="min")
    X["piloto_carreras_previas"] = 80
    for w in [3, 5, 10]:
        X[f"piloto_pos_media_{w}"] = df_pil["ritmo_posicion_media"]
        X[f"piloto_pts_media_{w}"] = mapa_pts_aprox
        X[f"piloto_dnf_rate_{w}"] = df_pil["tasa_dnf"]
    X["piloto_pos_ewma_5"] = df_pil["ritmo_posicion_media"]
    X["piloto_parrilla_media_3"] = df_pil["parrilla_media"]
    X["piloto_parrilla_media_5"] = df_pil["parrilla_media"]
    X["piloto_delta_pos_media_5"] = df_pil["parrilla_media"] - df_pil["ritmo_posicion_media"]
    for w in [3, 5]:
        X[f"equipo_pos_media_{w}"] = df_pil["ritmo_posicion_media"]
        X[f"equipo_mejor_pos_{w}"] = np.maximum(1.0, df_pil["ritmo_posicion_media"] - 1.0)
        X[f"equipo_pts_media_{w}"] = mapa_pts_aprox * 1.75
        X[f"equipo_parrilla_media_{w}"] = df_pil["parrilla_media"]
    X["equipo_dnf_rate_10"] = df_pil["tasa_dnf"]
    X["equipo_pts_temp_previos"] = df_pil["puntos_actuales"] * 1.6
    X["piloto_circuito_visitas"] = 4
    X["piloto_circuito_pos_media"] = df_pil["ritmo_posicion_media"]
    X["equipo_circuito_pos_media"] = df_pil["ritmo_posicion_media"]
    X["piloto_vs_equipo_pos_5"] = 0.0

    scores = np.asarray(pred.predict(X[feats]), dtype=float)
    codigos, _ = pd.factorize(df_pil["constructor_nombre"])
    sprint = np.zeros(R, dtype=bool)
    sprint[:n_sp] = True
    esc = Escenario(
        reglas=reglas_puntos(2025), pts_actuales=df_pil["puntos_actuales"].to_numpy(dtype=float),
        idx_act=np.arange(n_pil), equipo_act=codigos, n_equipos=int(codigos.max()) + 1,
        S=np.tile(scores, (R, 1)), p_dnf=np.clip(df_pil["tasa_dnf"].to_numpy(dtype=float), 0.03, 0.25), sprint=sprint,
    )
    r = simular_escenario(esc, params, req.n_simulaciones, detalle=True)

    res = df_pil.merge(df_det, on="piloto_id")
    res["score_lambdarank"] = np.round(scores, 3)
    res["prob_victoria_gp_pl"] = SimuladorPlackettLuceMC.probabilidades_victoria_plackett_luce(scores, params["tau"])
    res["pts_esperados_mc"] = r["pts_esp"]
    res["pts_p10_mc"] = r["p10"]
    res["pts_p90_mc"] = r["p90"]
    res["prob_campeon_mc"] = r["prob"]

    pts_objetivo = float(res["puntos_actuales"].max())
    res["condicion_determinista"] = [
        calcular_condicion_determinista_exacta(float(x["puntos_actuales"]), pts_objetivo, R, n_sp, temporada=2025)
        for _, x in res.iterrows()
    ]
    res = res.sort_values(["prob_campeon_mc", "puntos_actuales"], ascending=False).reset_index(drop=True)
    return {
        "advertencia": "Escenario libre con features sintéticas; no validado en el backtest.",
        "puntos_maximos_en_juego": max_pts_rest,
        "pilotos_vivos": int(res["matematicamente_vivo"].sum()),
        "resultados": res.to_dict(orient="records"),
        "modelo_usado": clave,
        "tau_usado": params["tau"],
    }

if __name__ == "__main__":
    import uvicorn
    print("Iniciando servidor FastAPI en http://127.0.0.1:8000 ...")
    uvicorn.run(app, host="127.0.0.1", port=8000)
