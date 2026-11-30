# src/simulador.py
"""
FASE 4 (v2): motor determinista + simulador LightGBM -> Plackett-Luce -> Monte Carlo.

Cambios clave respecto a v1:
  1. El estado de cada piloto/equipo en el corte se calcula con la MISMA definición que en el
     entrenamiento (ventanas sobre el historial completo, cruzando temporadas). Antes solo se usaba
     la temporada en curso, de modo que en la ronda 1 la "forma" era una sola carrera.
  2. Sin información del futuro: la alineación futura = pilotos que corrieron en la ronda de corte;
     las features de circuito salen solo del historial; del calendario futuro solo se usa
     (ronda, circuito, si hay sprint).
  3. Efectos aleatorios COMUNES por simulación (equipo y piloto persistentes en lo que resta de la
     temporada + choque por equipo en cada GP). Antes cada carrera era independiente y los scores
     fijos, lo que da probabilidades sobreconfiadas.
  4. Reglas de puntos por temporada (vuelta rápida 2019-2024, sprint 3-2-1 en 2021).
  5. tau y sigmas se afinan en validación (backtest.py) en lugar de fijarse a mano.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import (
    DNF_PRIOR,
    RANDOM_SEED,
    RUTA_PARAMS,
    puntos_maximos_en_juego,
    reglas_puntos,
)
from definiciones import COLS_CIRCUITO, FEATURES_FUTURO, FEATURES_FUTURO_SIN_CTX

PARAMS_DEFAULT = {"tau": 1.0, "sigma_equipo_temp": 0.4, "sigma_piloto_temp": 0.15, "sigma_equipo_gp": 0.15}
PARAMS_V1 = {"tau": 1.15, "sigma_equipo_temp": 0.0, "sigma_piloto_temp": 0.0, "sigma_equipo_gp": 0.0}

ETIQUETAS_MODELOS = {
    "lambdarank": "LambdaRank (original)",
    "lambdarank_sin_ctx": "LambdaRank (sin contexto de campeonato)",
    "lambdarank_pts": "LambdaRank (relevancia = puntos)",
    "clasificador": "Clasificador base",
    "ritmo": "Baseline ritmo reciente (media de puntos 10 GP)",
}
CLAVES_RANKERS = ["lambdarank", "lambdarank_sin_ctx", "lambdarank_pts"]


# =============================================================================
# MOTOR DETERMINISTA
# =============================================================================
class MotorDeterministaF1:
    @staticmethod
    def calcular_puntos_maximos_restantes(rondas_restantes_df: pd.DataFrame, temporada: int | None = None) -> float:
        if rondas_restantes_df.empty:
            return 0.0
        if temporada is None:
            temporada = int(rondas_restantes_df["temporada"].iloc[0])
        n_carreras = rondas_restantes_df["ronda"].nunique()
        sprints = rondas_restantes_df.groupby("ronda")["puntos_sprint"].max()
        return puntos_maximos_en_juego(temporada, n_carreras, int((sprints > 0).sum()))

    @staticmethod
    def evaluar_supervivencia_matematica(puntos_actuales: pd.Series, max_pts_restantes: float) -> pd.DataFrame:
        pts_lider = puntos_actuales.max()
        techo_piloto = puntos_actuales + max_pts_restantes
        vivos = techo_piloto >= pts_lider

        margen = np.maximum(0.0, techo_piloto - pts_lider + 1.0) * vivos.astype(float)
        if margen.sum() > 0:
            prob_determinista = margen / margen.sum()
        else:
            prob_determinista = (puntos_actuales == pts_lider).astype(float)

        return pd.DataFrame({
            "puntos_actuales": puntos_actuales,
            "techo_maximo": techo_piloto,
            "gap_lider": pts_lider - puntos_actuales,
            "matematicamente_vivo": vivos,
            "prob_baseline_determinista": prob_determinista,
        })


# =============================================================================
# PREDICTORES (todos exponen .predict(X) -> score, mayor = mejor)
# =============================================================================
class PredictorClasificador:
    """Convierte P(terminar en puntos) en logit para usarlo en Plackett-Luce."""

    def __init__(self, clf):
        self.clf = clf

    def predict(self, X):
        p = np.clip(self.clf.predict_proba(X)[:, 1], 1e-3, 1 - 1e-3)
        return np.log(p / (1 - p))


class PredictorRitmo:
    """Baseline sin ML pesado: score = log(0.5 + media de puntos de los últimos 10 GP)."""

    def predict(self, X):
        return np.log(0.5 + X["piloto_pts_media_10"].to_numpy(dtype=float))


def construir_predictores(m: dict) -> dict:
    """{clave: (predictor, lista_de_features)} con los modelos disponibles de un año."""
    out = {
        "lambdarank": (m["ranker_futuro"], m["features_futuro"]),
        "clasificador": (PredictorClasificador(m["clf_futuro"]), m["features_futuro"]),
        "ritmo": (PredictorRitmo(), m["features_futuro"]),
    }
    if m.get("ranker_sin_ctx_futuro") is not None:
        out["lambdarank_sin_ctx"] = (m["ranker_sin_ctx_futuro"], m.get("features_sin_ctx", FEATURES_FUTURO_SIN_CTX))
    if m.get("ranker_pts_futuro") is not None:
        out["lambdarank_pts"] = (m["ranker_pts_futuro"], m["features_futuro"])
    return out


def cargar_config_simulacion():
    if RUTA_PARAMS.exists():
        with open(RUTA_PARAMS, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def obtener_predictor_oficial(modelos_anio: dict, cfg: dict | None = None):
    """(predictor, features, params, clave) del modelo oficial elegido en validación (o el original)."""
    preds = construir_predictores(modelos_anio)
    if cfg is None:
        print("AVISO: cfg es None; usando modelo 'lambdarank' y PARAMS_DEFAULT.")
        clave = "lambdarank"
        params = dict(PARAMS_DEFAULT)
    else:
        clave = cfg.get("modelo_oficial", "lambdarank")
        if clave not in preds:
            raise ValueError(
                f"Modelo oficial '{clave}' no disponible. Claves disponibles: {sorted(preds.keys())}"
            )
        params = {**PARAMS_DEFAULT, **(cfg.get("params", {}).get(clave, {}))}
    pred, feats = preds[clave]
    return pred, feats, params, clave


# =============================================================================
# ESTADO EN EL CORTE (misma definición que features.py, pero "después" de la ronda de corte)
# =============================================================================
def _cola(df: pd.DataFrame, clave: str, col: str, w: int) -> pd.Series:
    """Media de las últimas w filas por grupo (df debe venir ordenado cronológicamente)."""
    return df.groupby(clave).tail(w).groupby(clave)[col].mean()


def _estado_desde_historial(h: pd.DataFrame, temporada: int, activos: list, pts_all: pd.Series):
    hp = h[h["piloto_id"].isin(activos)]
    g = hp.groupby("piloto_id")
    est = g.agg(constructor_id=("constructor_id", "last"), piloto_carreras_previas=("race_id", "size"))

    for w in (3, 5, 10):
        est[f"piloto_pos_media_{w}"] = _cola(hp, "piloto_id", "pos_ajustada", w)
        est[f"piloto_pts_media_{w}"] = _cola(hp, "piloto_id", "puntos_carrera", w)
        est[f"piloto_dnf_rate_{w}"] = _cola(hp, "piloto_id", "dnf", w)
    for w in (3, 5):
        est[f"piloto_parrilla_media_{w}"] = _cola(hp, "piloto_id", "parrilla", w)
    est["piloto_pos_ewma_5"] = g["pos_ajustada"].apply(lambda s: s.ewm(span=5, min_periods=1).mean().iloc[-1])
    est["piloto_delta_pos_media_5"] = _cola(hp, "piloto_id", "delta_pos", 5)

    # --- contexto de campeonato (solo temporada en curso)
    hc = hp[hp["temporada"] == temporada]
    est["victorias_temp_previas"] = hc.groupby("piloto_id")["posicion_final"].apply(lambda s: int((s == 1).sum()))
    est["podios_temp_previos"] = hc.groupby("piloto_id")["posicion_final"].apply(lambda s: int((s <= 3).sum()))
    est[["victorias_temp_previas", "podios_temp_previos"]] = est[["victorias_temp_previas", "podios_temp_previos"]].fillna(0)
    est["puntos_acum_previos"] = pts_all.reindex(est.index).fillna(0.0)
    max_pts = float(pts_all.max())
    est["gap_puntos_lider"] = max_pts - est["puntos_acum_previos"]
    est["ratio_puntos_lider"] = est["puntos_acum_previos"] / max_pts if max_pts > 0 else 1.0
    est["pos_campeonato_previa"] = pts_all.rank(ascending=False, method="min").reindex(est.index)

    # --- equipo (agregado por GP, como en features.py)
    he = h[h["constructor_id"].isin(est["constructor_id"].unique())]
    eq = (
        he.groupby(["constructor_id", "temporada", "ronda", "race_id"], as_index=False)
        .agg(eq_pos=("pos_ajustada", "mean"), eq_mejor=("pos_ajustada", "min"),
             eq_pts=("puntos_totales_finde", "sum"), eq_grid=("parrilla", "mean"), eq_dnf=("dnf", "mean"))
        .sort_values(["constructor_id", "race_id"])
    )
    for w in (3, 5):
        for nom, col in (("pos_media", "eq_pos"), ("mejor_pos", "eq_mejor"),
                         ("pts_media", "eq_pts"), ("parrilla_media", "eq_grid")):
            est[f"equipo_{nom}_{w}"] = est["constructor_id"].map(_cola(eq, "constructor_id", col, w))
    est["equipo_dnf_rate_10"] = est["constructor_id"].map(_cola(eq, "constructor_id", "eq_dnf", 10))
    pts_eq_temp = eq[eq["temporada"] == temporada].groupby("constructor_id")["eq_pts"].sum()
    est["equipo_pts_temp_previos"] = est["constructor_id"].map(pts_eq_temp).fillna(0.0)
    est["piloto_vs_equipo_pos_5"] = est["piloto_pos_media_5"] - est["equipo_pos_media_5"]
    return est, eq, hp


def _aplicar_modificaciones(est: pd.DataFrame, mods: dict):
    """Contrafactuales del modo '¿Y si...?'. Devuelve dict piloto_id -> p_dnf forzada."""
    p_dnf_forzada = {}
    for pid, m in mods.items():
        if pid not in est.index:
            continue
        if "ritmo_pts_override" in m:
            for w in (3, 5, 10):
                est.loc[pid, f"piloto_pts_media_{w}"] = m["ritmo_pts_override"]
        if "ritmo_pos_override" in m:
            for w in (3, 5, 10):
                est.loc[pid, f"piloto_pos_media_{w}"] = m["ritmo_pos_override"]
            est.loc[pid, "piloto_pos_ewma_5"] = m["ritmo_pos_override"]
        if "parrilla_override" in m:
            est.loc[pid, "piloto_parrilla_media_3"] = m["parrilla_override"]
            est.loc[pid, "piloto_parrilla_media_5"] = m["parrilla_override"]
        if "equipo_pts_override" in m:
            est.loc[pid, "equipo_pts_media_3"] = m["equipo_pts_override"]
            est.loc[pid, "equipo_pts_media_5"] = m["equipo_pts_override"]
        if "dnf_override" in m:
            for w in (3, 5, 10):
                est.loc[pid, f"piloto_dnf_rate_{w}"] = m["dnf_override"]
            p_dnf_forzada[pid] = float(m["dnf_override"])
    est["piloto_vs_equipo_pos_5"] = est["piloto_pos_media_5"] - est["equipo_pos_media_5"]
    return p_dnf_forzada


@dataclass
class BaseEscenario:
    """Todo lo que NO depende del modelo: estado en el corte, calendario futuro y matriz de features."""
    temporada: int
    ronda_corte: int
    info: pd.DataFrame          # índice piloto_id; codigo, nombre, constructor_nombre, puntos_actuales
    det: pd.DataFrame           # salida del motor determinista (índice piloto_id)
    idx_act: np.ndarray         # posiciones (en info) de los pilotos que correrán lo que resta
    equipo_act: np.ndarray      # equipo (0..n_equipos-1) de cada piloto activo
    n_equipos: int
    X: pd.DataFrame             # (R * n_act) filas, race-major, columnas FEATURES_FUTURO
    sprint: np.ndarray          # (R,) bool
    p_dnf: np.ndarray           # (n_act,)
    reglas: dict
    n_carreras_rest: int
    n_sprints_rest: int
    max_pts_rest: float

    @property
    def n_rest(self) -> int:
        return self.n_carreras_rest


def preparar_base(df: pd.DataFrame, temporada: int, ronda_corte: int, modificaciones: dict | None = None) -> BaseEscenario:
    """
    df: dataset completo de features (todas las temporadas). Solo se usan filas con race_id <= corte
    para resultados; del futuro únicamente (ronda, circuito_id, puntos_sprint>0) del calendario.
    """
    mods = modificaciones or {}
    sel = df[(df["temporada"] == temporada) & (df["ronda"] == ronda_corte)]
    if sel.empty:
        raise ValueError(f"No existe la ronda {ronda_corte} de {temporada}")
    rid = int(sel["race_id"].iloc[0])
    h = df[df["race_id"] <= rid].sort_values(["race_id", "posicion_final"])
    assert h["race_id"].max() == rid, "El historial contiene carreras posteriores al corte"
    futuro = df[(df["temporada"] == temporada) & (df["ronda"] > ronda_corte)]
    reglas = reglas_puntos(temporada)

    activos = list(dict.fromkeys(sel["piloto_id"].tolist()))
    pas_t = h[h["temporada"] == temporada]
    info = pas_t.groupby("piloto_id").agg(
        piloto_codigo=("piloto_codigo", "last"),
        piloto_nombre=("piloto_nombre", "last"),
        constructor_nombre=("constructor_nombre", "last"),
    )
    pts_all = pas_t.groupby("piloto_id")["puntos_totales_finde"].sum().reindex(info.index).fillna(0.0)
    for pid, m in mods.items():
        if "delta_puntos_inmediato" in m and pid in pts_all.index:
            pts_all.loc[pid] += float(m["delta_puntos_inmediato"])
    pts_all.index.name = "piloto_id"
    info["puntos_actuales"] = pts_all

    est, eq, hp = _estado_desde_historial(h, temporada, activos, pts_all)
    est = est.loc[activos]
    p_dnf = np.clip(0.5 * est["piloto_dnf_rate_10"] + 0.5 * DNF_PRIOR, 0.03, 0.25).copy()
    forzadas = _aplicar_modificaciones(est, mods)
    for pid, v in forzadas.items():
        p_dnf.loc[pid] = v

    # --- calendario futuro (sin resultados)
    cal = futuro.groupby("ronda").agg(circuito_id=("circuito_id", "first"), sp=("puntos_sprint", "max")).sort_index()
    R = len(cal)

    # --- tablas de circuito SOLO con historial
    pc = hp.groupby(["piloto_id", "circuito_id"])["pos_ajustada"].agg(["mean", "size"])
    pc_media, pc_n = pc["mean"].to_dict(), pc["size"].to_dict()
    eq_c = eq.merge(h[["race_id", "circuito_id"]].drop_duplicates("race_id"), on="race_id", how="left")
    ec_media = eq_c.groupby(["constructor_id", "circuito_id"])["eq_pos"].mean().to_dict()

    cols_est = [c for c in FEATURES_FUTURO if c != "ronda" and c not in COLS_CIRCUITO]
    bloques = []
    for ronda_k, circ in zip(cal.index, cal["circuito_id"]):
        b = est[cols_est].copy()
        b["ronda"] = int(ronda_k)
        b["piloto_circuito_visitas"] = [pc_n.get((p, circ), 0) for p in b.index]
        b["piloto_circuito_pos_media"] = [pc_media.get((p, circ), np.nan) for p in b.index]
        b["equipo_circuito_pos_media"] = [ec_media.get((c, circ), np.nan) for c in est["constructor_id"]]
        b["piloto_circuito_pos_media"] = b["piloto_circuito_pos_media"].fillna(est["piloto_pos_media_5"])
        b["equipo_circuito_pos_media"] = b["equipo_circuito_pos_media"].fillna(est["equipo_pos_media_5"])
        bloques.append(b)
    X = pd.concat(bloques, ignore_index=True)[FEATURES_FUTURO] if bloques else pd.DataFrame(columns=FEATURES_FUTURO)

    sprint = (cal["sp"].to_numpy() > 0) if R else np.zeros(0, dtype=bool)
    n_sp = int(sprint.sum())
    max_rest = puntos_maximos_en_juego(temporada, R, n_sp)
    det = MotorDeterministaF1.evaluar_supervivencia_matematica(pts_all, max_rest)
    codigos, _ = pd.factorize(est["constructor_id"])
    return BaseEscenario(
        temporada=temporada, ronda_corte=ronda_corte, info=info, det=det,
        idx_act=info.index.get_indexer(activos), equipo_act=codigos, n_equipos=int(codigos.max()) + 1,
        X=X, sprint=sprint, p_dnf=p_dnf.to_numpy(dtype=float), reglas=reglas,
        n_carreras_rest=R, n_sprints_rest=n_sp, max_pts_rest=max_rest,
    )


# =============================================================================
# ESCENARIO (base + modelo) Y SIMULACIÓN
# =============================================================================
@dataclass
class Escenario:
    reglas: dict
    pts_actuales: np.ndarray    # (n_tot,)
    idx_act: np.ndarray         # (n_act,)
    equipo_act: np.ndarray      # (n_act,)
    n_equipos: int
    S: np.ndarray               # (R, n_act) scores
    p_dnf: np.ndarray           # (n_act,)
    sprint: np.ndarray          # (R,) bool


def crear_escenario(base: BaseEscenario, predictor, features: list) -> Escenario:
    n_act = len(base.idx_act)
    R = base.n_carreras_rest
    if R > 0:
        S = np.asarray(predictor.predict(base.X[features]), dtype=float).reshape(R, n_act)
    else:
        S = np.zeros((0, n_act))
    return Escenario(
        reglas=base.reglas, pts_actuales=base.info["puntos_actuales"].to_numpy(dtype=float),
        idx_act=base.idx_act, equipo_act=base.equipo_act, n_equipos=base.n_equipos,
        S=S, p_dnf=base.p_dnf, sprint=base.sprint,
    )


def _tabla(arr: np.ndarray, n: int) -> np.ndarray:
    return np.pad(arr[:n], (0, max(0, n - len(arr))))


def _puntos_desde_utilidad(util: np.ndarray, tabla: np.ndarray):
    orden = np.argsort(-util, axis=1)
    pts = np.zeros(util.shape)
    np.put_along_axis(pts, orden, np.broadcast_to(tabla, util.shape), axis=1)
    return pts, orden


def simular_escenario(esc: Escenario, params: dict | None, n_sim: int, seed: int = RANDOM_SEED, detalle: bool = False) -> dict:
    p = {**PARAMS_DEFAULT, **(params or {})}
    rng = np.random.default_rng(seed)
    n_tot, n_act, R = len(esc.pts_actuales), len(esc.idx_act), esc.S.shape[0]

    if R == 0:
        lider = (esc.pts_actuales == esc.pts_actuales.max()).astype(float)
        out = {"prob": lider / lider.sum()}
        if detalle:
            out.update(pts_esp=esc.pts_actuales.copy(), p10=esc.pts_actuales.copy(), p90=esc.pts_actuales.copy())
        return out

    acum = np.tile(esc.pts_actuales, (n_sim, 1))
    tau = p["tau"]
    persist = np.zeros((n_sim, n_act))
    if p["sigma_equipo_temp"] > 0:   # el coche "sube o baja" para toda la temporada restante
        persist += rng.normal(0, p["sigma_equipo_temp"], (n_sim, esc.n_equipos))[:, esc.equipo_act]
    if p["sigma_piloto_temp"] > 0:
        persist += rng.normal(0, p["sigma_piloto_temp"], (n_sim, n_act))

    tabla_c = _tabla(esc.reglas["carrera"], n_act)
    tabla_s = _tabla(esc.reglas["sprint"], n_act)
    fl = esc.reglas["vuelta_rapida"]
    k_fl = min(10, n_act)
    filas = np.arange(n_sim)

    for r in range(R):
        util_fin = esc.S[r][None, :] / tau + persist
        if p["sigma_equipo_gp"] > 0:  # fin de semana bueno/malo compartido por el equipo
            util_fin = util_fin + rng.normal(0, p["sigma_equipo_gp"], (n_sim, esc.n_equipos))[:, esc.equipo_act]
        if esc.sprint[r]:
            pts_s, _ = _puntos_desde_utilidad(util_fin + rng.gumbel(size=(n_sim, n_act)), tabla_s)
            acum[:, esc.idx_act] += pts_s
        util = util_fin + rng.gumbel(size=(n_sim, n_act))
        dnf = rng.random((n_sim, n_act)) < esc.p_dnf[None, :]
        util = np.where(dnf, util - 1e3, util)
        pts, orden = _puntos_desde_utilidad(util, tabla_c)
        pts[dnf] = 0.0
        if fl > 0:
            pil = orden[filas, rng.integers(0, k_fl, n_sim)]
            pts[filas, pil] += fl * (~dnf[filas, pil])
        acum[:, esc.idx_act] += pts

    ganadores = np.argmax(acum + esc.pts_actuales[None, :] * 1e-6, axis=1)
    out = {"prob": np.bincount(ganadores, minlength=n_tot) / n_sim}
    if detalle:
        out.update(pts_esp=acum.mean(axis=0), p10=np.percentile(acum, 10, axis=0), p90=np.percentile(acum, 90, axis=0))
    return out


def tabla_resultados(base: BaseEscenario, res: dict) -> pd.DataFrame:
    det = base.det.reset_index()
    t = base.info.reset_index()[["piloto_id", "piloto_codigo", "piloto_nombre", "constructor_nombre"]].merge(det, on="piloto_id")
    t["prob_campeon_mc"] = res["prob"]
    t["pts_esperados_mc"] = res.get("pts_esp", t["puntos_actuales"].to_numpy())
    t["pts_p10_mc"] = res.get("p10", t["puntos_actuales"].to_numpy())
    t["pts_p90_mc"] = res.get("p90", t["puntos_actuales"].to_numpy())
    return t.sort_values(["prob_campeon_mc", "puntos_actuales"], ascending=False).reset_index(drop=True)


class SimuladorPlackettLuceMC:
    """Interfaz de alto nivel (la usan la API y el demo '¿Y si...?')."""

    def __init__(self, params: dict | None = None, n_simulaciones: int = 10000, seed: int = RANDOM_SEED):
        self.params = {**PARAMS_DEFAULT, **(params or {})}
        self.n_simulaciones = n_simulaciones
        self.seed = seed

    @staticmethod
    def probabilidades_victoria_plackett_luce(scores: np.ndarray, tau: float) -> np.ndarray:
        z = (scores - np.max(scores)) / tau
        w = np.exp(z)
        return w / w.sum()

    def simular_resto_temporada(self, df: pd.DataFrame, temporada: int, ronda_corte: int,
                                predictor, features: list, modificaciones: dict | None = None) -> pd.DataFrame:
        base = preparar_base(df, temporada, ronda_corte, modificaciones)
        esc = crear_escenario(base, predictor, features)
        res = simular_escenario(esc, self.params, self.n_simulaciones, self.seed, detalle=True)
        return tabla_resultados(base, res)
