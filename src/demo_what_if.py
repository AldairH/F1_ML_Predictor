# src/demo_what_if.py
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import DIR_DATA_PROCESSED, DIR_RESULTADOS, PUNTOS_CARRERA
from simulador import SimuladorPlackettLuceMC, MotorDeterministaF1

warnings.filterwarnings("ignore")


def calcular_condicion_determinista_exacta(
    pts_a: float, pts_b: float, n_carreras: int, n_sprints: int
) -> str:
    """
    Replica la salida del motor determinista original (Sección 1 del PDF):
    Calcula qué combinación mínima de victorias (P1) necesita el Piloto A
    frente a posiciones del Piloto B para superarlo matemáticamente.
    """
    pts_max_rest = n_carreras * 25 + n_sprints * 8
    deficit = pts_b - pts_a
    if deficit < 0:
        ventaja = abs(deficit)
        return f"Líder actual (+{ventaja:.1f} pts). Asegura título sumando {pts_max_rest - ventaja + 1:.0f} pts más que el rival."

    if deficit > pts_max_rest:
        return "Matemáticamente eliminado (déficit mayor a los puntos en juego)."

    # Calcular cuántas victorias (P1 = 25 pts) necesita A si B queda en P2 (18 pts -> recorta 7 pts/carrera)
    # o si B queda en P3 (15 pts -> recorta 10 pts/carrera)
    victorias_vs_p2 = int(np.ceil((deficit + 0.5) / 7.0))
    victorias_vs_p3 = int(np.ceil((deficit + 0.5) / 10.0))

    if victorias_vs_p2 <= n_carreras:
        resto = n_carreras - victorias_vs_p2
        return (
            f"A necesita {victorias_vs_p2} x P1 y {resto} x P2 | "
            f"si B hace {victorias_vs_p2} x P2 y {resto} x P2 o peor"
        )
    elif victorias_vs_p3 <= n_carreras:
        resto = n_carreras - victorias_vs_p3
        return (
            f"A necesita {victorias_vs_p3} x P1 y {resto} x P3 | "
            f"si B hace {victorias_vs_p3} x P3 y {resto} x P4 o peor"
        )
    else:
        victorias_req = min(n_carreras, int(np.ceil((deficit + 1) / 25.0)))
        return (
            f"A necesita {victorias_req} x P1 seguidas | "
            f"y que B sufra al menos {victorias_req - (n_carreras - victorias_req)} DNFs / fuera de puntos"
        )


def simular_escenario_what_if(
    df_temporada: pd.DataFrame,
    ronda_corte: int,
    ranker_futuro,
    features_futuro: list,
    modificaciones_pilotos: dict,
    temperatura: float = 1.15,
    n_simulaciones: int = 10000,
) -> pd.DataFrame:
    """
    Ejecuta el simulador Plackett-Luce + Monte Carlo alterando el estado post-ronda
    según un escenario hipotético '¿Y si...?' (mejoras de coche, penalizaciones, racha de victorias o DNF).
    """
    sim = SimuladorPlackettLuceMC(temperatura=temperatura, n_simulaciones=n_simulaciones)
    df_pasado = df_temporada[df_temporada["ronda"] <= ronda_corte].copy()
    df_futuro = df_temporada[df_temporada["ronda"] > ronda_corte].copy()

    pilotos_info = (
        df_temporada.groupby("piloto_id", as_index=False)
        .last()[["piloto_id", "piloto_codigo", "piloto_nombre", "constructor_nombre"]]
    )

    pts_actuales = (
        df_pasado.groupby("piloto_id")["puntos_totales_finde"]
        .sum()
        .reindex(pilotos_info["piloto_id"], fill_value=0.0)
    )

    # Aplicar ajustes de puntos inmediatos si el escenario incluye un resultado forzado en la siguiente ronda
    for pid, mods in modificaciones_pilotos.items():
        if "delta_puntos_inmediato" in mods and pid in pts_actuales.index:
            pts_actuales.loc[pid] += mods["delta_puntos_inmediato"]

    max_pts_rest = MotorDeterministaF1.calcular_puntos_maximos_restantes(df_futuro)
    df_det = MotorDeterministaF1.evaluar_supervivencia_matematica(pts_actuales, max_pts_rest)

    estado_actual = sim._construir_estado_post_ronda(df_pasado)

    # Aplicar modificaciones contrafactuales sobre las features de forma/ritmo/fiabilidad
    for pid, mods in modificaciones_pilotos.items():
        mask = estado_actual["piloto_id"] == pid
        if not mask.any():
            continue
        if "ritmo_pts_override" in mods:
            for w in [3, 5, 10]:
                estado_actual.loc[mask, f"piloto_pts_media_{w}"] = mods["ritmo_pts_override"]
        if "ritmo_pos_override" in mods:
            for w in [3, 5, 10]:
                estado_actual.loc[mask, f"piloto_pos_media_{w}"] = mods["ritmo_pos_override"]
            estado_actual.loc[mask, "piloto_pos_ewma_5"] = mods["ritmo_pos_override"]
        if "parrilla_override" in mods:
            estado_actual.loc[mask, "piloto_parrilla_media_3"] = mods["parrilla_override"]
            estado_actual.loc[mask, "piloto_parrilla_media_5"] = mods["parrilla_override"]
        if "equipo_pts_override" in mods:
            estado_actual.loc[mask, "equipo_pts_media_3"] = mods["equipo_pts_override"]
            estado_actual.loc[mask, "equipo_pts_media_5"] = mods["equipo_pts_override"]
        if "dnf_override" in mods:
            for w in [3, 5, 10]:
                estado_actual.loc[mask, f"piloto_dnf_rate_{w}"] = mods["dnf_override"]

    # Recalcular variables relativas de campeonato tras las modificaciones
    estado_actual["puntos_acum_previos"] = estado_actual["piloto_id"].map(pts_actuales)
    max_pts = estado_actual["puntos_acum_previos"].max()
    estado_actual["gap_puntos_lider"] = max_pts - estado_actual["puntos_acum_previos"]
    estado_actual["ratio_puntos_lider"] = np.where(
        max_pts > 0, estado_actual["puntos_acum_previos"] / max_pts, 1.0
    )
    estado_actual["pos_campeonato_previa"] = estado_actual["puntos_acum_previos"].rank(
        ascending=False, method="min"
    )

    n_pilotos = len(pilotos_info)
    mapa_idx = {pid: i for i, pid in enumerate(pilotos_info["piloto_id"])}
    acumulado_mc = np.tile(pts_actuales.to_numpy(dtype=np.float32), (n_simulaciones, 1))

    for _, gp_df in df_futuro.groupby("ronda"):
        gp_df = gp_df.reset_index(drop=True)
        cols_circuito = [
            "piloto_id",
            "ronda",
            "piloto_circuito_visitas",
            "piloto_circuito_pos_media",
            "equipo_circuito_pos_media",
        ]
        gp_sim = gp_df[cols_circuito].copy()
        cols_estaticas = [c for c in features_futuro if c not in cols_circuito]

        gp_sim = gp_sim.merge(
            estado_actual[["piloto_id"] + cols_estaticas],
            on="piloto_id",
            how="left",
        )
        for col in features_futuro:
            if gp_sim[col].isna().any():
                gp_sim[col] = gp_sim[col].fillna(gp_df[col])

        scores_gp = ranker_futuro.predict(gp_sim[features_futuro])
        tasas_dnf = gp_sim["piloto_dnf_rate_10"].to_numpy()
        indices_pilotos_gp = [mapa_idx[pid] for pid in gp_sim["piloto_id"]]

        if gp_df["puntos_sprint"].max() > 0:
            pts_sp = sim.simular_carrera_plackett_luce(scores_gp, tasas_dnf=None, es_sprint=True)
            acumulado_mc[:, indices_pilotos_gp] += pts_sp

        pts_dom = sim.simular_carrera_plackett_luce(scores_gp, tasas_dnf=tasas_dnf, es_sprint=False)
        acumulado_mc[:, indices_pilotos_gp] += pts_dom

    desempate = pts_actuales.to_numpy(dtype=np.float32) * 1e-4
    ganadores_sim = np.argmax(acumulado_mc + desempate, axis=1)
    conteo_titulos = np.bincount(ganadores_sim, minlength=n_pilotos)
    prob_mc = conteo_titulos / n_simulaciones

    res = pilotos_info.merge(df_det, on="piloto_id")
    res["pts_esperados_mc"] = acumulado_mc.mean(axis=0)
    res["pts_p10_mc"] = np.percentile(acumulado_mc, 10, axis=0)
    res["pts_p90_mc"] = np.percentile(acumulado_mc, 90, axis=0)
    res["prob_campeon_mc"] = np.where(res["matematicamente_vivo"], prob_mc, 0.0)
    if res["prob_campeon_mc"].sum() > 0:
        res["prob_campeon_mc"] /= res["prob_campeon_mc"].sum()

    return res.sort_values(["prob_campeon_mc", "puntos_actuales"], ascending=False).reset_index(drop=True)


def generar_graficas_informe():
    """Genera gráficas en alta resolución para incluir en el reporte final."""
    df_bt = pd.read_csv(DIR_RESULTADOS / "fase5_evolucion_campeonato.csv")
    df_met = pd.read_csv(DIR_RESULTADOS / "fase5_metricas_campeonato.csv")

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # 1. Gráfica Evolución Campeonato 2021 y 2025 (Lado a Lado)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Panel A: 2021 (Verstappen vs Hamilton)
    sub_21 = df_bt[df_bt["temporada"] == 2021]
    for pid, nombre, color in [
        ("max_verstappen", "Max Verstappen (Red Bull)", "#1E41FF"),
        ("hamilton", "Lewis Hamilton (Mercedes)", "#00D2BE"),
    ]:
        datos_p = sub_21[sub_21["piloto_id"] == pid]
        axes[0].plot(
            datos_p["ronda"],
            datos_p["prob_lambdarank_mc"] * 100,
            marker="o",
            linewidth=2.2,
            label=nombre,
            color=color,
        )
    axes[0].set_title("Temporada 2021: Probabilidad de Campeonato (ML + Monte Carlo)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Ronda del Campeonato")
    axes[0].set_ylabel("Probabilidad de Título (%)")
    axes[0].set_ylim(-5, 105)
    axes[0].legend(loc="center left")
    axes[0].grid(True, alpha=0.3)

    # Panel B: 2025 (Norris vs Piastri vs Verstappen)
    sub_25 = df_bt[df_bt["temporada"] == 2025]
    for pid, nombre, color in [
        ("norris", "Lando Norris (McLaren)", "#FF8700"),
        ("piastri", "Oscar Piastri (McLaren)", "#47C7FC"),
        ("max_verstappen", "Max Verstappen (Red Bull)", "#1E41FF"),
    ]:
        datos_p = sub_25[sub_25["piloto_id"] == pid]
        axes[1].plot(
            datos_p["ronda"],
            datos_p["prob_lambdarank_mc"] * 100,
            marker="s",
            linewidth=2.2,
            label=nombre,
            color=color,
        )
    axes[1].set_title("Temporada 2025: Probabilidad de Campeonato (ML + Monte Carlo)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Ronda del Campeonato")
    axes[1].set_ylabel("Probabilidad de Título (%)")
    axes[1].set_ylim(-5, 105)
    axes[1].legend(loc="center left")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    ruta_fig1 = DIR_RESULTADOS / "fig1_evolucion_probabilidades_2021_2025.png"
    plt.savefig(ruta_fig1, dpi=300)
    plt.close()

    # 2. Gráfica Comparativa de Brier Score y Log-Loss Global
    df_glob = df_met[df_met["Periodo"] == "GLOBAL (2021-2025)"].copy()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(df_glob))
    width = 0.36

    b1 = ax.bar(x - width / 2, df_glob["Brier_Score"], width, label="Brier multiclase (Menor es mejor)", color="#2B5B84")
    b2 = ax.bar(x + width / 2, df_glob["Log_Loss"], width, label="-log P(campeón) (Menor es mejor)", color="#E06D53")

    ax.set_title("Evaluación Global de Probabilidad de Campeonato (2021-2025, 114 Rondas)", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(
        ["Baseline 1:\nMotor Determinista", "Baseline 2:\nLíder en Puntos", "Clasificador Base\n+ Monte Carlo", "LightGBM LambdaRank\n+ Plackett-Luce MC"],
        fontsize=9.5,
    )
    ax.set_ylabel("Error de Calibración Probabilística")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    plt.tight_layout()
    ruta_fig2 = DIR_RESULTADOS / "fig2_comparacion_modelos_brier_logloss.png"
    plt.savefig(ruta_fig2, dpi=300)
    plt.close()

    return ruta_fig1, ruta_fig2


def ejecutar_fase6():
    print("=" * 80)
    print("INICIANDO FASE 6: COMPARATIVA ANTES VS DESPUÉS, CASO '¿Y SI...?' Y REPORTE FINAL")
    print("=" * 80)

    df = pd.read_csv(DIR_DATA_PROCESSED / "f1_features_2014_2025.csv")
    with open(DIR_RESULTADOS / "modelos_entrenados.pkl", "rb") as f:
        modelos = pickle.load(f)

    sim_base = SimuladorPlackettLuceMC(temperatura=1.15, n_simulaciones=10000)

    # =========================================================================
    # 1. DEMOSTRACIÓN ANTES (MOTOR DETERMINISTA) VS DESPUÉS (ML + MONTE CARLO)
    # =========================================================================
    print("\n[1] DEMOSTRACIÓN: MOTOR DETERMINISTA ACTUAL VS MOTOR CON MACHINE LEARNING")
    print("    Corte: Temporada 2025 tras Ronda 18 (GP de Singapur - Faltan 6 GPs y 3 Sprints = 174 pts)")
    print("-" * 80)

    df_2025 = df[df["temporada"] == 2025].copy()
    rk_25 = modelos[2025]["ranker_futuro"]
    feats_25 = modelos[2025]["features_futuro"]

    tabla_25_r18 = sim_base.simular_resto_temporada(df_2025, 18, rk_25, feats_25)
    pts_lider_25 = tabla_25_r18["puntos_actuales"].max()

    for _, row in tabla_25_r18.head(5).iterrows():
        cond_det = calcular_condicion_determinista_exacta(
            row["puntos_actuales"], pts_lider_25, n_carreras=6, n_sprints=3
        )
        print(f"Piloto: {row['piloto_nombre']:<18} ({row['constructor_nombre']}) | Puntos actuales: {row['puntos_actuales']:.0f}")
        print(f"  -> [ANTES - Motor Determinista] : {cond_det}")
        print(
            f"  -> [DESPUÉS - LightGBM + MC]    : Probabilidad real de título = {row['prob_campeon_mc']*100:6.2f}% "
            f"(Pts esperados: {row['pts_esperados_mc']:.1f} [{row['pts_p10_mc']:.0f}-{row['pts_p90_mc']:.0f}])\n"
        )

    # =========================================================================
    # 2. SIMULACIÓN INTERACTIVA CASO "¿Y SI...?" (WHAT-IF)
    # =========================================================================
    print("=" * 80)
    print("[2] CASO DE ESTUDIO '¿Y SI...?' (ANÁLISIS CONTRAFACTUAL EN MONTE CARLO)")
    print("=" * 80)

    # Caso What-If 1: El cierre de infarto de 2025 (Ronda 18 -> Final)
    # En Ronda 18 Piastri lideraba (336 pts) sobre Norris (314) y Verstappen (273).
    # ¿Qué pasa si simulamos el despertar de Verstappen + mejora de Norris y bache de Piastri?
    mods_2025_cierre = {
        "max_verstappen": {
            "ritmo_pts_override": 23.5,
            "ritmo_pos_override": 1.3,
            "parrilla_override": 1.5,
            "equipo_pts_override": 32.0,
            "dnf_override": 0.02,
        },
        "norris": {
            "ritmo_pts_override": 20.5,
            "ritmo_pos_override": 2.0,
            "parrilla_override": 1.8,
            "dnf_override": 0.03,
        },
        "piastri": {
            "ritmo_pts_override": 12.0,
            "ritmo_pos_override": 4.8,
            "parrilla_override": 5.0,
            "dnf_override": 0.12,
        },
    }
    tabla_25_whatif = simular_escenario_what_if(
        df_2025, 18, rk_25, feats_25, mods_2025_cierre
    )

    print("\n>>> Escenario ¿Y si...? A (Temporada 2025 tras Ronda 18 - Faltan 6 carreras):")
    print("    Hipótesis: Red Bull actualiza el RB21 de Verstappen a ritmo de victoria (P1/P2),")
    print("               Norris toma el mando de McLaren y Piastri cae al 4°/5° lugar de ritmo.")
    print("-" * 80)
    print(f"{'Piloto':<20} | {'Pts R18':>8} | {'Prob Original':>14} | {'Prob ¿Y si...?':>15} | {'Pts Esp (¿Y si...?)':>20}")
    print("-" * 80)
    mapa_orig_25 = dict(zip(tabla_25_r18["piloto_id"], tabla_25_r18["prob_campeon_mc"]))
    for _, r in tabla_25_whatif.head(3).iterrows():
        p_orig = mapa_orig_25.get(r["piloto_id"], 0.0) * 100
        p_new = r["prob_campeon_mc"] * 100
        pts_str = f"{r['pts_esperados_mc']:5.1f} ({r['pts_p10_mc']:3.0f}-{r['pts_p90_mc']:3.0f})"
        print(f"{r['piloto_nombre']:<20} | {r['puntos_actuales']:>8.1f} | {p_orig:>13.2f}% | {p_new:>14.2f}% | {pts_str:>20}")

    # Caso What-If 2: Temporada 2021 tras Ronda 15 (Rusia)
    df_2021 = df[df["temporada"] == 2021].copy()
    rk_21 = modelos[2021]["ranker_futuro"]
    feats_21 = modelos[2021]["features_futuro"]
    tabla_21_r15 = sim_base.simular_resto_temporada(df_2021, 15, rk_21, feats_21)

    mods_2021_whatif = {
        "max_verstappen": {
            "delta_puntos_inmediato": 25.0,  # Gana la siguiente carrera mientras Hamilton abandona
            "ritmo_pts_override": 21.0,
            "ritmo_pos_override": 1.8,
            "dnf_override": 0.03,
        },
        "hamilton": {
            "delta_puntos_inmediato": 0.0,   # DNF en la siguiente carrera
        },
    }
    tabla_21_whatif = simular_escenario_what_if(
        df_2021, 15, rk_21, feats_21, mods_2021_whatif
    )

    print("\n>>> Escenario ¿Y si...? B (Temporada 2021 tras Ronda 15 - GP de Rusia):")
    print("    Hipótesis: ¿Qué pasaba con las probabilidades si Hamilton sufría un DNF en la siguiente")
    print("               carrera mientras Verstappen ganaba (25 pts) y estabilizaba su fiabilidad?")
    print("-" * 80)
    print(f"{'Piloto':<20} | {'Pts R15':>8} | {'Prob Original':>14} | {'Prob ¿Y si...?':>15} | {'Cambio Neto':>14}")
    print("-" * 80)
    mapa_orig_21 = dict(zip(tabla_21_r15["piloto_id"], tabla_21_r15["prob_campeon_mc"]))
    for _, r in tabla_21_whatif.head(2).iterrows():
        p_orig = mapa_orig_21.get(r["piloto_id"], 0.0) * 100
        p_new = r["prob_campeon_mc"] * 100
        diff = p_new - p_orig
        signo = "+" if diff >= 0 else ""
        print(f"{r['piloto_nombre']:<20} | {r['puntos_actuales']:>8.1f} | {p_orig:>13.2f}% | {p_new:>14.2f}% | {signo}{diff:>12.2f}%")

    # =========================================================================
    # 3. GENERAR GRÁFICAS Y RESUMEN final
    # =========================================================================
    fig1, fig2 = generar_graficas_informe()
    print("\n" + "=" * 80)
    print("ARCHIVOS GENERADOS PARA TU DOCUMENTO E INFORME FINAL:")
    print(f"  1. Gráfica Evolución 2021 y 2025 : {fig1}")
    print(f"  2. Gráfica Comparativa Modelos   : {fig2}")
    print("=" * 80)


if __name__ == "__main__":
    ejecutar_fase6()