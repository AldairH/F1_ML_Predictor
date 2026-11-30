# src/demo_what_if.py  (v2)
import pickle
import textwrap
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DIR_DATA_PROCESSED, DIR_RESULTADOS, puntos_maximos_en_juego
from simulador import SimuladorPlackettLuceMC, cargar_config_simulacion, obtener_predictor_oficial

warnings.filterwarnings("ignore")


def calcular_condicion_determinista_exacta(pts_a: float, pts_b: float, n_carreras: int, n_sprints: int, temporada: int | None = None) -> str:
    """
    Condición determinista aproximada (A necesita X victorias frente a B). Con `temporada` usa las
    reglas correctas (vuelta rápida 2019-2024, sprint 3-2-1 de 2021); sin ella usa 25 + 8 por sprint.
    """
    pts_max_rest = (
        puntos_maximos_en_juego(temporada, n_carreras, n_sprints) if temporada is not None else n_carreras * 25 + n_sprints * 8
    )
    deficit = pts_b - pts_a
    if deficit < 0:
        ventaja = abs(deficit)
        return f"Líder actual (+{ventaja:.1f} pts). Asegura título sumando {pts_max_rest - ventaja + 1:.0f} pts más que el rival."
    if deficit > pts_max_rest:
        return "Matemáticamente eliminado (déficit mayor a los puntos en juego)."

    victorias_vs_p2 = int(np.ceil((deficit + 0.5) / 7.0))
    victorias_vs_p3 = int(np.ceil((deficit + 0.5) / 10.0))
    if victorias_vs_p2 <= n_carreras:
        resto = n_carreras - victorias_vs_p2
        return f"A necesita {victorias_vs_p2} x P1 y {resto} x P2 | si B hace {victorias_vs_p2} x P2 y {resto} x P2 o peor"
    elif victorias_vs_p3 <= n_carreras:
        resto = n_carreras - victorias_vs_p3
        return f"A necesita {victorias_vs_p3} x P1 y {resto} x P3 | si B hace {victorias_vs_p3} x P3 y {resto} x P4 o peor"
    victorias_req = min(n_carreras, int(np.ceil((deficit + 1) / 25.0)))
    return f"A necesita {victorias_req} x P1 seguidas | y que B sufra al menos {victorias_req - (n_carreras - victorias_req)} DNFs / fuera de puntos"


def simular_escenario_what_if(df, temporada, ronda_corte, predictor, features, modificaciones_pilotos, params=None, n_simulaciones=10000):
    """Escenario '¿Y si...?': mismas mecánicas del simulador oficial, con el estado de ciertos pilotos modificado."""
    sim = SimuladorPlackettLuceMC(params=params, n_simulaciones=n_simulaciones)
    return sim.simular_resto_temporada(df, temporada, ronda_corte, predictor, features, modificaciones=modificaciones_pilotos)


def generar_graficas_informe():
    df_bt = pd.read_csv(DIR_RESULTADOS / "fase5_evolucion_campeonato.csv")
    df_met = pd.read_csv(DIR_RESULTADOS / "fase5_metricas_campeonato.csv")
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, anio, series, marcador in [
        (axes[0], 2021, [("max_verstappen", "Max Verstappen (Red Bull)", "#1E41FF"), ("hamilton", "Lewis Hamilton (Mercedes)", "#00D2BE")], "o"),
        (axes[1], 2025, [("norris", "Lando Norris (McLaren)", "#FF8700"), ("piastri", "Oscar Piastri (McLaren)", "#47C7FC"),
                         ("max_verstappen", "Max Verstappen (Red Bull)", "#1E41FF")], "s"),
    ]:
        sub = df_bt[df_bt["temporada"] == anio]
        for pid, nombre, color in series:
            d = sub[sub["piloto_id"] == pid]
            ax.plot(d["ronda"], d["prob_lambdarank_mc"] * 100, marker=marcador, linewidth=2.2, label=nombre, color=color)
        ax.set_title(f"Temporada {anio}: Probabilidad de Campeonato (ML + Monte Carlo v2)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Ronda del Campeonato")
        ax.set_ylabel("Probabilidad de Título (%)")
        ax.set_ylim(-5, 105)
        ax.legend(loc="center left")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    ruta_fig1 = DIR_RESULTADOS / "fig1_evolucion_probabilidades_2021_2025.png"
    plt.savefig(ruta_fig1, dpi=300)
    plt.close()

    df_glob = df_met[df_met["Periodo"] == "GLOBAL (2021-2025)"].copy()
    fig, ax = plt.subplots(figsize=(11, 5.2))
    x = np.arange(len(df_glob))
    width = 0.36
    b1 = ax.bar(x - width / 2, df_glob["Brier_Score"], width, label="Brier multiclase (menor es mejor)", color="#2B5B84")
    b2 = ax.bar(x + width / 2, df_glob["Log_Loss"], width, label="-log P(campeón) (menor es mejor)", color="#E06D53")
    ax.set_title("Evaluación de probabilidad de campeonato (test 2021-2025, antes de la última carrera)", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([textwrap.fill(n.split(". ", 1)[-1], 22) for n in df_glob["Modelo"]], fontsize=8.5)
    ax.set_ylabel("Error probabilístico")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, fontweight="bold")
    plt.tight_layout()
    ruta_fig2 = DIR_RESULTADOS / "fig2_comparacion_modelos_brier_logloss.png"
    plt.savefig(ruta_fig2, dpi=300)
    plt.close()
    return ruta_fig1, ruta_fig2


def _restantes(df, anio, ronda):
    fut = df[(df["temporada"] == anio) & (df["ronda"] > ronda)]
    n_c = int(fut["ronda"].nunique())
    n_s = int((fut.groupby("ronda")["puntos_sprint"].max() > 0).sum()) if n_c else 0
    return n_c, n_s


def ejecutar_fase6():
    print("=" * 80)
    print("FASE 6: COMPARATIVA ANTES VS DESPUÉS, CASO '¿Y SI...?' Y REPORTE FINAL")
    print("=" * 80)
    df = pd.read_csv(DIR_DATA_PROCESSED / "f1_features_2014_2025.csv").sort_values(["race_id", "posicion_final"]).reset_index(drop=True)
    with open(DIR_RESULTADOS / "modelos_entrenados.pkl", "rb") as f:
        modelos = pickle.load(f)
    cfg = cargar_config_simulacion()
    if cfg is None:
        print("[AVISO] No existe params_simulacion.json: se usan parámetros por defecto (ejecuta backtest.py primero).")

    def sim_para(anio, n=10000):
        pred, feats, params, clave = obtener_predictor_oficial(modelos[anio], cfg)
        return SimuladorPlackettLuceMC(params=params, n_simulaciones=n), pred, feats, params

    # 1. ANTES VS DESPUÉS
    anio, corte = 2025, 18
    n_c, n_s = _restantes(df, anio, corte)
    pts_juego = puntos_maximos_en_juego(anio, n_c, n_s)
    print(f"\n[1] MOTOR DETERMINISTA VS MOTOR CON ML. Corte: {anio} tras Ronda {corte} (faltan {n_c} GPs y {n_s} Sprints = {pts_juego:.0f} pts)")
    print("-" * 80)
    sim, pred, feats, params = sim_para(anio)
    tabla = sim.simular_resto_temporada(df, anio, corte, pred, feats)
    pts_lider = tabla["puntos_actuales"].max()
    for _, row in tabla.head(5).iterrows():
        cond = calcular_condicion_determinista_exacta(row["puntos_actuales"], pts_lider, n_c, n_s, temporada=anio)
        print(f"Piloto: {row['piloto_nombre']:<18} ({row['constructor_nombre']}) | Puntos actuales: {row['puntos_actuales']:.0f}")
        print(f"  -> [ANTES - Motor Determinista] : {cond}")
        print(f"  -> [DESPUÉS - ML + MC]          : Probabilidad de título = {row['prob_campeon_mc']*100:6.2f}% "
              f"(Pts esperados: {row['pts_esperados_mc']:.1f} [{row['pts_p10_mc']:.0f}-{row['pts_p90_mc']:.0f}])\n")

    # 2. WHAT-IF
    print("=" * 80)
    print("[2] CASO '¿Y SI...?' (ANÁLISIS CONTRAFACTUAL EN MONTE CARLO)")
    print("=" * 80)
    mods_2025 = {
        "max_verstappen": {"ritmo_pts_override": 23.5, "ritmo_pos_override": 1.3, "parrilla_override": 1.5, "equipo_pts_override": 32.0, "dnf_override": 0.02},
        "norris": {"ritmo_pts_override": 20.5, "ritmo_pos_override": 2.0, "parrilla_override": 1.8, "dnf_override": 0.03},
        "piastri": {"ritmo_pts_override": 12.0, "ritmo_pos_override": 4.8, "parrilla_override": 5.0, "dnf_override": 0.12},
    }
    wi = simular_escenario_what_if(df, anio, corte, pred, feats, mods_2025, params)
    print(f"\n>>> Escenario A ({anio} tras Ronda {corte}): Verstappen a ritmo de victoria, Norris al mando de McLaren, Piastri cae a P4/P5 de ritmo.")
    print("-" * 80)
    print(f"{'Piloto':<20} | {'Pts':>6} | {'Prob Original':>14} | {'Prob ¿Y si...?':>15} | {'Pts Esp (¿Y si...?)':>20}")
    orig = dict(zip(tabla["piloto_id"], tabla["prob_campeon_mc"]))
    for _, r in wi.head(3).iterrows():
        print(f"{r['piloto_nombre']:<20} | {r['puntos_actuales']:>6.1f} | {orig.get(r['piloto_id'], 0)*100:>13.2f}% | {r['prob_campeon_mc']*100:>14.2f}% | "
              f"{r['pts_esperados_mc']:5.1f} ({r['pts_p10_mc']:3.0f}-{r['pts_p90_mc']:3.0f})")

    anio, corte = 2021, 15
    sim, pred, feats, params = sim_para(anio)
    t21 = sim.simular_resto_temporada(df, anio, corte, pred, feats)
    mods_2021 = {
        "max_verstappen": {"delta_puntos_inmediato": 25.0, "ritmo_pts_override": 21.0, "ritmo_pos_override": 1.8, "dnf_override": 0.03},
        "hamilton": {"delta_puntos_inmediato": 0.0},
    }
    w21 = simular_escenario_what_if(df, anio, corte, pred, feats, mods_2021, params)
    print(f"\n>>> Escenario B ({anio} tras Ronda {corte}): Hamilton abandona la siguiente carrera mientras Verstappen gana (+25) y mejora su fiabilidad.")
    print("-" * 80)
    orig = dict(zip(t21["piloto_id"], t21["prob_campeon_mc"]))
    for _, r in w21.head(2).iterrows():
        p0, p1 = orig.get(r["piloto_id"], 0) * 100, r["prob_campeon_mc"] * 100
        print(f"{r['piloto_nombre']:<20} | {r['puntos_actuales']:>6.1f} | {p0:>13.2f}% | {p1:>14.2f}% | {p1 - p0:+.2f}%")

    fig1, fig2 = generar_graficas_informe()
    print("\n" + "=" * 80)
    print(f"Gráficas: {fig1}\n          {fig2}")
    print("=" * 80)


if __name__ == "__main__":
    ejecutar_fase6()
