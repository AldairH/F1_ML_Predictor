# src/backtest.py
"""
FASE 5 (v2): afinación en VALIDACIÓN (2016-2020) + backtest ronda por ronda en TEST (2021-2025).

Uso:
    python backtest.py            # corrida completa (varios minutos)
    python backtest.py --rapido   # prueba de humo (grid y simulaciones reducidos)

Genera: resultados/fase6_reporte.txt  <- ESTE es el archivo que hay que enviar para revisión.
"""
import argparse
import itertools
import json
import pickle
import shutil
import sys
import warnings

import numpy as np
import pandas as pd

from config import ANIOS_TEST, ANIOS_VALIDACION, DIR_DATA_PROCESSED, DIR_RESULTADOS, RANDOM_SEED, RUTA_PARAMS
from simulador import (
    CLAVES_RANKERS,
    ETIQUETAS_MODELOS,
    PARAMS_V1,
    construir_predictores,
    crear_escenario,
    preparar_base,
    simular_escenario,
)
from utils import PISO_PROB, capturar_reporte, progreso, titulo

warnings.filterwarnings("ignore")

GRID_COMPLETO = [
    dict(tau=t, sigma_equipo_temp=se, sigma_piloto_temp=sp, sigma_equipo_gp=sg)
    for t, se, sp, sg in itertools.product((0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0), (0.0, 0.4, 0.8, 1.2), (0.0, 0.3), (0.0, 0.3))
]
GRID_RAPIDO = [
    dict(tau=t, sigma_equipo_temp=se, sigma_piloto_temp=0.3, sigma_equipo_gp=0.3)
    for t, se in itertools.product((0.75, 1.5), (0.0, 0.8))
]
KAPPAS = (2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0)
CLAVE_V1 = "lr_cfg_v1"   # LambdaRank oficial pero con tau=1.15 y sin efectos comunes (config original)
MODELOS_CAMPEONATO = [   # filas que consume el dashboard (fase5_metricas_campeonato.csv)
    ("1. Baseline: Motor Determinista Actual", "prob_base_determinista"),
    ("2. Baseline: Líder en Puntos (suavizado)", "prob_base_lider_suave"),
    ("3. Clasificador Base + Monte Carlo", "prob_clf_mc"),
    ("4. LightGBM LambdaRank + Plackett-Luce MC", "prob_lambdarank_mc"),
    ("5. Baseline: Ritmo Reciente + Monte Carlo", "prob_ritmo_mc"),
    ("6. Baseline: Líder en Puntos (duro)", "prob_base_lider_pts"),
]


# -----------------------------------------------------------------------------
# utilidades
# -----------------------------------------------------------------------------
def nll_champ(p):
    return -np.log(max(float(p), PISO_PROB))


def campeon_de(df, t):
    pts = df[df["temporada"] == t].groupby("piloto_id")["puntos_totales_finde"].sum().sort_values(ascending=False)
    return pts.index[0], pts


def afinar(esc_por_corte, champ_pos, grid, n_sim, extra_combos=()):
    """Grid search del NLL medio del campeón. Devuelve (mejor_combo, nll_mejor, lista_completa)."""
    todos = []
    for combo in list(grid) + list(extra_combos):
        nlls = []
        for (t, r), esc in esc_por_corte.items():
            pos = champ_pos[(t, r)]
            p = simular_escenario(esc, combo, n_sim, seed=RANDOM_SEED + 1000 * (t - 2000) + r)["prob"][pos] if pos >= 0 else 0.0
            nlls.append(nll_champ(p))
        todos.append((combo, float(np.mean(nlls))))
    mejor = min(todos[:len(grid)], key=lambda x: x[1])
    return mejor[0], mejor[1], todos


def prob_lider_duro(pts):
    m = (pts == pts.max()).astype(float)
    return m / m.sum()


def prob_lider_suave(pts, vivo, n_c, n_s, kappa):
    s = kappa * np.sqrt(n_c + 0.3 * n_s) + 0.5
    w = np.exp(-(pts.max() - pts) / s) * vivo
    return w / w.sum() if w.sum() > 0 else prob_lider_duro(pts)


def metricas_por_ronda(df, col):
    filas = []
    for (t, r), g in df.groupby(["temporada", "ronda"], sort=True):
        p = g[col].to_numpy(float)
        y = g["es_campeon_real"].to_numpy()
        if p.sum() > 0:
            p = p / p.sum()
        pc = float(p[y == 1].sum())
        filas.append(dict(temporada=t, ronda=r, progreso=float(g["progreso"].iloc[0]), nll=nll_champ(pc),
                          brier=float(((p - y) ** 2).sum()), pc=pc, top1=int(y[int(np.argmax(p))] == 1)))
    m = pd.DataFrame(filas)
    m["tramo"] = pd.cut(m["progreso"], [0, .25, .5, .75, 1.0], labels=["0-25%", "25-50%", "50-75%", "75-100%"])
    return m


def tabla_calibracion(df, col, solo_antes=None):
    d = df if solo_antes is None else df[df["progreso"] <= solo_antes]
    bins = [-1e-9, .02, .1, .3, .5, .7, .9, 1.0 + 1e-9]
    b = pd.cut(d[col], bins)
    t = d.groupby(b, observed=True).agg(n=(col, "size"), p_media=(col, "mean"), frec_obs=("es_campeon_real", "mean"))
    ece = float((t["n"] * (t["p_media"] - t["frec_obs"]).abs()).sum() / t["n"].sum())
    return t, ece


def volatilidad(df, col, umbral=0.05, hasta=0.75):
    d = df.sort_values(["temporada", "piloto_id", "ronda"]).copy()
    d["dp"] = d.groupby(["temporada", "piloto_id"])[col].diff().abs()
    s = d[(d[col] > umbral) & (d["progreso"] <= hasta)]["dp"].dropna()
    return float(s.mean()), float((s > 0.3).mean()), len(s)


def perturbar_futuro(df, t, r, seed=0):
    """Mezcla al azar TODO lo que no sea calendario en las carreras posteriores al corte."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    keep = {"temporada", "ronda", "race_id", "circuito_id", "gp_nombre", "fecha", "puntos_sprint"}
    mask = (out["temporada"] == t) & (out["ronda"] > r)
    idx = out.index[mask]
    for c in out.columns:
        if c not in keep:
            out.loc[idx, c] = out.loc[idx, c].to_numpy()[rng.permutation(len(idx))]
    return out


# -----------------------------------------------------------------------------
# principal
# -----------------------------------------------------------------------------
def ejecutar_backtest_completo(rapido=False, n_sim_test=3000, n_sim_tuning=800, paso_val=2):
    if rapido:
        n_sim_test, n_sim_tuning = 400, 200
    grid = GRID_RAPIDO if rapido else GRID_COMPLETO
    kappas = KAPPAS[:3] if rapido else KAPPAS

    df = pd.read_csv(DIR_DATA_PROCESSED / "f1_features_2014_2025.csv")
    df = df.sort_values(["race_id", "posicion_final"]).reset_index(drop=True)
    with open(DIR_RESULTADOS / "modelos_entrenados.pkl", "rb") as f:
        modelos = pickle.load(f)

    # respaldo de la corrida v1 para la comparación antes/después
    ruta_evo = DIR_RESULTADOS / "fase5_evolucion_campeonato.csv"
    ruta_v1 = DIR_RESULTADOS / "fase5_evolucion_campeonato_v1.csv"
    if ruta_evo.exists() and not ruta_v1.exists():
        shutil.copy(ruta_evo, ruta_v1)

    rondas = {t: sorted(df[df["temporada"] == t]["ronda"].unique()) for t in ANIOS_VALIDACION + ANIOS_TEST}
    champ, champ_pts = {}, {}
    for t in rondas:
        champ[t], champ_pts[t] = campeon_de(df, t)

    # ---------------- bases (independientes del modelo)
    cortes_val = [(t, r) for t in ANIOS_VALIDACION for r in rondas[t][:-1][::paso_val]]
    cortes_test = [(t, r) for t in ANIOS_TEST for r in rondas[t]]
    bases = {}
    for i, (t, r) in enumerate(cortes_val + cortes_test):
        if i % 25 == 0:
            progreso(f"-> Preparando estados ({i}/{len(cortes_val) + len(cortes_test)})...")
        bases[(t, r)] = preparar_base(df, t, r)
    preds = {t: construir_predictores(modelos[t]) for t in ANIOS_VALIDACION + ANIOS_TEST}
    claves_mc = [k for k in ETIQUETAS_MODELOS if all(k in preds[t] for t in ANIOS_VALIDACION + ANIOS_TEST)]
    champ_pos = {k: (bases[k].info.index.get_loc(champ[k[0]]) if champ[k[0]] in bases[k].info.index else -1) for k in bases}

    # ---------------- afinación en validación
    tuning = {}
    extra = [PARAMS_V1, {**PARAMS_V1, "tau": 0.85}]
    for k in claves_mc:
        progreso(f"-> Afinando '{k}' en validación ({len(grid)} combinaciones x {len(cortes_val)} cortes)...")
        escs = {c: crear_escenario(bases[c], *preds[c[0]][k]) for c in cortes_val}
        mejor, nll_m, todos = afinar(escs, champ_pos, grid, n_sim_tuning, extra_combos=extra)
        sin_sigma = [x for x in todos[:len(grid)] if x[0]["sigma_equipo_temp"] == 0 and x[0]["sigma_piloto_temp"] == 0 and x[0]["sigma_equipo_gp"] == 0]
        tuning[k] = dict(best=mejor, nll_val=nll_m, nll_v1=todos[len(grid)][1], nll_sin_sigma=(min(x[1] for x in sin_sigma) if sin_sigma else float("nan")),
                         nll_peor=max(x[1] for x in todos[:len(grid)]))
    rankers_disp = [k for k in CLAVES_RANKERS if k in claves_mc]
    oficial = min(rankers_disp, key=lambda k: tuning[k]["nll_val"])

    # baseline líder suavizado: afinar kappa
    nll_kappa = {}
    for kap in kappas:
        v = []
        for (t, r) in cortes_val:
            b = bases[(t, r)]
            p = prob_lider_suave(b.info["puntos_actuales"].to_numpy(float), b.det["matematicamente_vivo"].to_numpy(float),
                                 b.n_carreras_rest, b.n_sprints_rest, kap)
            pos = champ_pos[(t, r)]
            v.append(nll_champ(p[pos] if pos >= 0 else 0.0))
        nll_kappa[kap] = float(np.mean(v))
    kappa = min(nll_kappa, key=nll_kappa.get)

    # ---------------- backtest en test
    filas = []
    for i, (t, r) in enumerate(cortes_test):
        if i % 20 == 0:
            progreso(f"-> Backtest test ({i}/{len(cortes_test)})...")
        b = bases[(t, r)]
        total_r = len(rondas[t])
        probs = {}
        for k in claves_mc:
            esc = crear_escenario(b, *preds[t][k])
            res = simular_escenario(esc, tuning[k]["best"], n_sim_test, seed=RANDOM_SEED + 1000 * (t - 2000) + r, detalle=(k == oficial))
            probs[k] = res["prob"]
            if k == oficial:
                det_of = res
                probs[CLAVE_V1] = simular_escenario(esc, PARAMS_V1, n_sim_test, seed=RANDOM_SEED + 1000 * (t - 2000) + r)["prob"]
        pts = b.info["puntos_actuales"].to_numpy(float)
        vivo = b.det["matematicamente_vivo"].to_numpy(float)
        d = pd.DataFrame({
            "temporada": t, "ronda": r, "total_rondas": total_r, "progreso": r / total_r,
            "gp_nombre": df[(df["temporada"] == t) & (df["ronda"] == r)]["gp_nombre"].iloc[0],
            "piloto_id": b.info.index, "piloto_codigo": b.info["piloto_codigo"].to_numpy(),
            "piloto_nombre": b.info["piloto_nombre"].to_numpy(), "constructor_nombre": b.info["constructor_nombre"].to_numpy(),
            "puntos_actuales": pts, "techo_maximo": b.det["techo_maximo"].to_numpy(), "matematicamente_vivo": vivo.astype(int),
            "es_campeon_real": (b.info.index == champ[t]).astype(int),
            "prob_base_determinista": b.det["prob_baseline_determinista"].to_numpy(),
            "prob_base_lider_pts": prob_lider_duro(pts),
            "prob_base_lider_suave": prob_lider_suave(pts, vivo, b.n_carreras_rest, b.n_sprints_rest, kappa),
            "prob_ritmo_mc": probs["ritmo"], "prob_clf_mc": probs["clasificador"],
            "prob_lambdarank_mc": probs[oficial], "prob_lr_cfg_v1": probs[CLAVE_V1],
            "pts_esperados_mc": det_of["pts_esp"], "pts_p10_mc": det_of["p10"], "pts_p90_mc": det_of["p90"],
            "modelo_oficial": oficial,
        })
        for k in CLAVES_RANKERS:
            if k in probs:
                d[f"prob_var_{k}"] = probs[k]
        filas.append(d)
    bt = pd.concat(filas, ignore_index=True)
    bt.to_csv(ruta_evo, index=False)
    ev = bt[bt["ronda"] < bt["total_rondas"]].copy()   # métricas: antes de la última carrera (después ya no hay incertidumbre)

    # ---------------- métricas
    cols_det = [(nombre, col) for nombre, col in MODELOS_CAMPEONATO]
    cols_det += [(f"7. Variante {ETIQUETAS_MODELOS[k]} + MC", f"prob_var_{k}") for k in CLAVES_RANKERS if f"prob_var_{k}" in ev.columns]
    cols_det += [("8. LambdaRank oficial con config v1 (tau=1.15, sin efectos comunes)", "prob_lr_cfg_v1")]
    filas_m = []
    for periodo in ANIOS_TEST + ["GLOBAL (2021-2025)"]:
        sub = ev if isinstance(periodo, str) else ev[ev["temporada"] == periodo]
        for nombre, col in cols_det:
            m = metricas_por_ronda(sub, col)
            filas_m.append({"Periodo": str(periodo), "Modelo": nombre, "Brier_Score": m["brier"].mean(), "Log_Loss": m["nll"].mean(),
                            "Prob_Media_Campeon": m["pc"].mean() * 100.0,
                            "Acc_Primera_Mitad": m[m["progreso"] <= 0.5]["top1"].mean() * 100.0, "Acc_Total": m["top1"].mean() * 100.0})
    met = pd.DataFrame(filas_m)
    met.to_csv(DIR_RESULTADOS / "fase6_metricas_detalle.csv", index=False)
    nombres_dash = {n for n, _ in MODELOS_CAMPEONATO}
    met[met["Modelo"].isin(nombres_dash)].to_csv(DIR_RESULTADOS / "fase5_metricas_campeonato.csv", index=False)

    cfg = {"modelo_oficial": oficial, "kappa_lider_suave": kappa,
           "params": {k: tuning[k]["best"] for k in claves_mc}, "nll_validacion": {k: tuning[k]["nll_val"] for k in claves_mc}}
    with open(RUTA_PARAMS, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    # =========================================================================
    # REPORTE
    # =========================================================================
    imprimir_reporte(df, ev, bt, met, tuning, nll_kappa, kappa, oficial, claves_mc, champ, champ_pts, bases, preds, cortes_val,
                     grid, n_sim_tuning, n_sim_test, rapido, ruta_v1)


def imprimir_reporte(df, ev, bt, met, tuning, nll_kappa, kappa, oficial, claves_mc, champ, champ_pts, bases, preds, cortes_val,
                     grid, n_sim_tuning, n_sim_test, rapido, ruta_v1):
    import lightgbm, sklearn  # noqa: E401
    titulo("REPORTE FASE 6 (v2): AFINACION EN VALIDACION + BACKTEST 2021-2025" + ("  [MODO RAPIDO: NO CONCLUYENTE]" if rapido else ""))
    print(f"Versiones: python {sys.version.split()[0]} | pandas {pd.__version__} | numpy {np.__version__} | lightgbm {lightgbm.__version__} | sklearn {sklearn.__version__}")
    print(f"Validación (afinar tau/sigmas): {ANIOS_VALIDACION}, {len(cortes_val)} cortes | Test: {ANIOS_TEST}")
    print(f"Grid: {len(grid)} combinaciones | n_sim tuning={n_sim_tuning} | n_sim test={n_sim_test} | semilla={RANDOM_SEED}")
    print("Métricas sobre cortes antes de la última carrera de cada temporada (después no hay incertidumbre).")
    print(f"Piso de probabilidad en log-score: {PISO_PROB} (igual para todos los modelos).")

    # 1. integridad
    titulo("1. CHEQUEOS DE INTEGRIDAD", ch="-")
    for t in ANIOS_TEST:
        pts = champ_pts[t]
        nom = df[df["piloto_id"] == pts.index[0]]["piloto_nombre"].iloc[0]
        nom2 = df[df["piloto_id"] == pts.index[1]]["piloto_nombre"].iloc[0]
        print(f"  {t}: {df[df['temporada'] == t]['ronda'].nunique()} GP | campeón por puntos: {nom} ({pts.iloc[0]:.1f}) | 2º: {nom2} ({pts.iloc[1]:.1f})")
    modelos_probs = [("determinista", "prob_base_determinista"), ("lider duro", "prob_base_lider_pts"), ("lider suave", "prob_base_lider_suave"),
                     ("ritmo MC", "prob_ritmo_mc"), ("clasificador MC", "prob_clf_mc"), ("lambdarank MC (oficial)", "prob_lambdarank_mc")]
    sums = bt.groupby(["temporada", "ronda"])[[c for _, c in modelos_probs]].sum()
    print(f"  Suma de probabilidades por ronda: min={sums.min().min():.4f} max={sums.max().max():.4f} (esperado 1.0000)")
    for nombre, col in modelos_probs:
        masa = bt[bt["matematicamente_vivo"] == 0].groupby(["temporada", "ronda"])[col].sum()
        print(f"  Masa de probabilidad en pilotos matemáticamente eliminados [{nombre}]: max={masa.max() if len(masa) else 0:.4f}")
    n_muerto = int(((bt["es_campeon_real"] == 1) & (bt["matematicamente_vivo"] == 0)).sum())
    print(f"  Veces que el campeón real aparece como matemáticamente eliminado: {n_muerto} (esperado 0)")
    print("  Test de invariancia al futuro (los scores NO deben cambiar si se mezclan los resultados posteriores al corte):")
    for t in ANIOS_TEST:
        r = len(bt[bt["temporada"] == t]["ronda"].unique()) // 2
        base_a = bases[(t, r)]
        base_b = preparar_base(perturbar_futuro(df, t, r, seed=t), t, r)
        pred, feats = preds[t][oficial]
        sa = crear_escenario(base_a, pred, feats).S
        sb = crear_escenario(base_b, pred, feats).S
        dif = float(np.max(np.abs(sa - sb))) if sa.size else 0.0
        print(f"    {t} (corte R{r}): max|dScore| = {dif:.2e}  -> {'OK' if dif < 1e-9 else 'FUGA DE FUTURO'}")

    # 2. afinación
    titulo("2. AFINACION EN VALIDACION (NLL medio del campeón, menor es mejor)", ch="-")
    print("  Referencia: NLL=ln(20)=3.00 equivale a repartir igual entre 20 pilotos.")
    filas = []
    for k, v in tuning.items():
        b = v["best"]
        filas.append({"modelo": ETIQUETAS_MODELOS[k], "NLL_val_mejor": v["nll_val"], "NLL_val_config_v1": v["nll_v1"], "NLL_val_mejor_sin_sigmas": v["nll_sin_sigma"],
                      "tau": b["tau"], "s_eq_temp": b["sigma_equipo_temp"], "s_pil_temp": b["sigma_piloto_temp"], "s_eq_gp": b["sigma_equipo_gp"]})
    print(pd.DataFrame(filas).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"  Líder suavizado: NLL_val por kappa = " + ", ".join(f"{k:g}:{v:.3f}" for k, v in nll_kappa.items()) + f" -> kappa elegido = {kappa:g}")
    print(f"  Modelo oficial (mejor ranker en VALIDACION): {ETIQUETAS_MODELOS[oficial]}")

    # 3. resultado principal
    titulo("3. RESULTADO PRINCIPAL EN TEST (2021-2025)", ch="-")
    g = met[met["Periodo"] == "GLOBAL (2021-2025)"].set_index("Modelo")[["Log_Loss", "Brier_Score", "Prob_Media_Campeon", "Acc_Primera_Mitad", "Acc_Total"]]
    g.columns = ["NLL_campeon", "Brier_multiclase", "P_media_campeon_%", "Top1_1a_mitad_%", "Top1_total_%"]
    print(g.to_string(float_format=lambda x: f"{x:8.3f}"))
    print("\n  NLL del campeón por temporada:")
    print(met[met["Periodo"] != "GLOBAL (2021-2025)"].pivot(index="Modelo", columns="Periodo", values="Log_Loss").to_string(float_format=lambda x: f"{x:.3f}"))
    piv = met[met["Periodo"] != "GLOBAL (2021-2025)"].pivot(index="Modelo", columns="Periodo", values="Log_Loss")
    n4 = "4. LightGBM LambdaRank + Plackett-Luce MC"
    print(f"\n  Temporadas (de {piv.shape[1]}) donde el modelo 4 tiene MENOR NLL que cada alternativa:")
    for n in piv.index:
        if n != n4 and not np.allclose(piv.loc[n4], piv.loc[n]):
            print(f"    vs {n:<70}: {(piv.loc[n4] < piv.loc[n]).sum()}/{piv.shape[1]}")
    print("\n  NLL del campeón por tramo de temporada (cortes agrupados por % de temporada ya corrido):")
    tramos = {}
    for nombre, col in MODELOS_CAMPEONATO + [("8. cfg v1", "prob_lr_cfg_v1")]:
        m = metricas_por_ronda(ev, col)
        tramos[nombre[:48]] = m.groupby("tramo", observed=True)["nll"].mean()
    print(pd.DataFrame(tramos).T.to_string(float_format=lambda x: f"{x:.3f}"))

    # 4. antes vs después
    titulo("4. ANTES (v1) VS DESPUES (v2): MISMO PROTOCOLO, MISMOS CORTES", ch="-")
    if ruta_v1.exists():
        v1 = pd.read_csv(ruta_v1)
        v1 = v1[v1["ronda"] < v1["total_rondas"]]
        cols = {"v1 LambdaRank + MC": ("prob_lambdarank_mc", v1), "v1 Clasificador + MC": ("prob_clf_mc", v1),
                "v2 LambdaRank + MC (oficial)": ("prob_lambdarank_mc", ev), "v2 Clasificador + MC": ("prob_clf_mc", ev)}
        out = {}
        for nombre, (col, d) in cols.items():
            m = metricas_por_ronda(d, col)
            s = m.groupby("tramo", observed=True)["nll"].mean()
            s["GLOBAL"] = m["nll"].mean()
            s["Brier_multi"] = m["brier"].mean()
            out[nombre] = s
        print(pd.DataFrame(out).T.to_string(float_format=lambda x: f"{x:.3f}"))
    else:
        print("  (no se encontró fase5_evolucion_campeonato_v1.csv)")

    # 5. calibración
    titulo("5. CALIBRACION (todas las filas piloto-corte; p_media debe parecerse a frec_obs)", ch="-")
    for nombre, d, col in [("v2 oficial, todos los cortes", ev, "prob_lambdarank_mc"), ("v2 oficial, solo primera mitad", ev[ev['progreso'] <= .5], "prob_lambdarank_mc")] + \
                          ([("v1 LambdaRank, todos los cortes", v1, "prob_lambdarank_mc"), ("v1 LambdaRank, solo primera mitad", v1[v1['progreso'] <= .5], "prob_lambdarank_mc")] if ruta_v1.exists() else []):
        t, ece = tabla_calibracion(d, col)
        print(f"\n  [{nombre}]  ECE={ece:.4f}")
        print(t.to_string(float_format=lambda x: f"{x:.3f}"))

    # 6. inicio de temporada
    titulo("6. INICIO DE TEMPORADA (rondas 1-3): piloto con mayor probabilidad y prob. del campeón real", ch="-")
    for t in ANIOS_TEST:
        for r in (1, 2, 3):
            s = bt[(bt["temporada"] == t) & (bt["ronda"] == r)]
            top = s.loc[s["prob_lambdarank_mc"].idxmax()]
            pc = s.loc[s["es_campeon_real"] == 1, "prob_lambdarank_mc"].sum()
            lin = f"  {t} R{r}: v2 top={top['piloto_codigo']} {top['prob_lambdarank_mc']*100:5.1f}% | campeón real {pc*100:5.1f}%"
            if ruta_v1.exists():
                s1 = v1[(v1["temporada"] == t) & (v1["ronda"] == r)]
                if len(s1):
                    t1 = s1.loc[s1["prob_lambdarank_mc"].idxmax()]
                    lin += f" || v1 top={t1['piloto_codigo']} {t1['prob_lambdarank_mc']*100:5.1f}% | campeón {s1.loc[s1['es_campeon_real'] == 1, 'prob_lambdarank_mc'].sum()*100:5.1f}%"
            print(lin)

    # 7. volatilidad
    titulo("7. VOLATILIDAD (|cambio de prob.| entre rondas consecutivas, pilotos con p>5%, primer 75% de temporada)", ch="-")
    for nombre, d, col in [("v2 LambdaRank oficial", ev, "prob_lambdarank_mc"), ("v2 Ritmo reciente MC", ev, "prob_ritmo_mc"), ("v2 Líder suavizado", ev, "prob_base_lider_suave")] + \
                          ([("v1 LambdaRank", v1, "prob_lambdarank_mc")] if ruta_v1.exists() else []):
        mu, pct, n = volatilidad(d, col)
        print(f"  {nombre:<26}: salto medio={mu:.3f} | % de saltos > 0.30 = {pct*100:.1f}% | n={n}")

    # 8. trayectorias
    titulo("8. TRAYECTORIAS DEL MODELO OFICIAL (% de título por ronda; campeón real y subcampeón)", ch="-")
    for t in ANIOS_TEST:
        for pid in list(champ_pts[t].index[:2]):
            s = bt[(bt["temporada"] == t) & (bt["piloto_id"] == pid)].sort_values("ronda")
            nom = s["piloto_codigo"].iloc[0]
            print(f"  {t} {nom}: " + " ".join(f"{x*100:.0f}" for x in s["prob_lambdarank_mc"]))

    # 9. limitaciones
    titulo("9. NOTAS Y LIMITACIONES (texto fijo)", ch="-")
    for linea in [
        "Solo hay 5 campeonatos en test (n=5 desenlaces); las 114 rondas están fuertemente autocorrelacionadas.",
        "Diferencias pequeñas de NLL/Brier entre modelos NO son concluyentes; mirar en cuántas temporadas gana cada uno.",
        "Alineación futura = pilotos que corrieron en la ronda de corte; no se modelan cambios de piloto/equipo ni desarrollo del coche.",
        "Vuelta rápida simulada como +1 a un piloto al azar del top 10; GPs a medios puntos (Spa 2021) y puntos dobles (2014) no se modelan.",
        "Variables de contexto de campeonato quedan congeladas en el corte para todas las carreras simuladas.",
    ]:
        print("  - " + linea)
    print(f"\nArchivos: {DIR_RESULTADOS / 'fase5_evolucion_campeonato.csv'} | {DIR_RESULTADOS / 'fase6_metricas_detalle.csv'} | {RUTA_PARAMS}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true", help="prueba de humo (no concluyente)")
    args = ap.parse_args()
    with capturar_reporte(DIR_RESULTADOS / "fase6_reporte.txt"):
        ejecutar_backtest_completo(rapido=args.rapido)
    print(f"\n>>> Reporte guardado en {DIR_RESULTADOS / 'fase6_reporte.txt'}  (envíame este archivo)", file=sys.stderr)
