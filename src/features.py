# src/features.py
import numpy as np
import pandas as pd
from config import DIR_DATA_RAW, DIR_DATA_PROCESSED

# Valores por defecto neutrales para debutantes (Rookies) o circuitos nuevos
POS_NEUTRAL = 12.0
DNF_NEUTRAL = 0.15

def construir_features(df: pd.DataFrame) -> pd.DataFrame:
    print("=" * 65)
    print("INICIANDO FASE 2: INGENIERÍA DE CARACTERÍSTICAS (SIN LEAKAGE)")
    print("=" * 65)

    # 1. Orden cronológico estricto por carrera
    df = df.sort_values(["temporada", "ronda", "posicion_final"]).reset_index(drop=True)

    # Identificador secuencial único de carrera (1 a 252)
    carreras_unicas = df[["temporada", "ronda"]].drop_duplicates().reset_index(drop=True)
    carreras_unicas["race_id"] = np.arange(1, len(carreras_unicas) + 1)
    df = df.merge(carreras_unicas, on=["temporada", "ronda"], how="left")

    # Posición penalizada en caso de DNF (para que un abandono en P12 cuente como P20 en ritmo)
    df["pos_ajustada"] = np.where(df["dnf"] == 1, 20, df["posicion_final"].clip(upper=20))
    df["delta_pos"] = df["parrilla"] - df["posicion_final"]

    # =========================================================================
    # A. CONTEXTO DEL CAMPEONATO (Acumulado en la temporada ANTES de la carrera)
    # =========================================================================
    print("-> Calculando estado del campeonato previo a cada GP...")
    df["puntos_acum_previos"] = (
        df.groupby(["temporada", "piloto_id"])["puntos_totales_finde"]
        .transform(lambda s: s.shift(1, fill_value=0.0).cumsum())
    )
    df["victorias_temp_previas"] = (
        df.groupby(["temporada", "piloto_id"])["posicion_final"]
        .transform(lambda s: (s.shift(1) == 1).astype(int).cumsum())
    )
    df["podios_temp_previos"] = (
        df.groupby(["temporada", "piloto_id"])["posicion_final"]
        .transform(lambda s: (s.shift(1) <= 3).astype(int).cumsum())
    )

    # Líder del mundial y brecha de puntos al llegar a la ronda R
    max_pts_ronda = df.groupby("race_id")["puntos_acum_previos"].transform("max")
    df["gap_puntos_lider"] = max_pts_ronda - df["puntos_acum_previos"]
    df["ratio_puntos_lider"] = np.where(
        max_pts_ronda > 0, df["puntos_acum_previos"] / max_pts_ronda, 1.0
    )
    df["pos_campeonato_previa"] = (
        df.groupby("race_id")["puntos_acum_previos"]
        .rank(ascending=False, method="min")
    )

    # =========================================================================
    # B. FORMA RECIENTE DEL PILOTO (Rolling windows con shift(1))
    # =========================================================================
    print("-> Calculando forma reciente e historial por piloto...")
    df = df.sort_values(["piloto_id", "race_id"]).reset_index(drop=True)
    g_piloto = df.groupby("piloto_id", group_keys=False)

    df["piloto_carreras_previas"] = g_piloto.cumcount()

    for w in [3, 5, 10]:
        df[f"piloto_pos_media_{w}"] = (
            g_piloto["pos_ajustada"]
            .apply(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
            .fillna(POS_NEUTRAL)
        )
        df[f"piloto_pts_media_{w}"] = (
            g_piloto["puntos_carrera"]
            .apply(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
            .fillna(0.0)
        )
        df[f"piloto_parrilla_media_{w}"] = (
            g_piloto["parrilla"]
            .apply(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
            .fillna(POS_NEUTRAL)
        )
        df[f"piloto_dnf_rate_{w}"] = (
            g_piloto["dnf"]
            .apply(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
            .fillna(DNF_NEUTRAL)
        )

    # Promedio móvil exponencial (EWMA) de posición y ritmo de remontada
    df["piloto_pos_ewma_5"] = (
        g_piloto["pos_ajustada"]
        .apply(lambda s: s.shift(1).ewm(span=5, min_periods=1).mean())
        .fillna(POS_NEUTRAL)
    )
    df["piloto_delta_pos_media_5"] = (
        g_piloto["delta_pos"]
        .apply(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
        .fillna(0.0)
    )

    # =========================================================================
    # C. RENDIMIENTO DEL EQUIPO / CONSTRUCTOR (Agregado por GP para evitar sesgo)
    # =========================================================================
    print("-> Calculando potencia y fiabilidad reciente del constructor...")
    equipo_gp = (
        df.groupby(["constructor_id", "temporada", "ronda", "race_id"], as_index=False)
        .agg(
            eq_pos_media_gp=("pos_ajustada", "mean"),
            eq_mejor_pos_gp=("pos_ajustada", "min"),
            eq_pts_gp=("puntos_totales_finde", "sum"),
            eq_parrilla_media_gp=("parrilla", "mean"),
            eq_dnf_rate_gp=("dnf", "mean"),
        )
        .sort_values(["constructor_id", "race_id"])
        .reset_index(drop=True)
    )

    g_eq = equipo_gp.groupby("constructor_id", group_keys=False)
    for w in [3, 5]:
        equipo_gp[f"equipo_pos_media_{w}"] = (
            g_eq["eq_pos_media_gp"]
            .apply(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
            .fillna(POS_NEUTRAL)
        )
        equipo_gp[f"equipo_mejor_pos_{w}"] = (
            g_eq["eq_mejor_pos_gp"]
            .apply(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
            .fillna(POS_NEUTRAL)
        )
        equipo_gp[f"equipo_pts_media_{w}"] = (
            g_eq["eq_pts_gp"]
            .apply(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
            .fillna(0.0)
        )
        equipo_gp[f"equipo_parrilla_media_{w}"] = (
            g_eq["eq_parrilla_media_gp"]
            .apply(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
            .fillna(POS_NEUTRAL)
        )

    equipo_gp["equipo_dnf_rate_10"] = (
        g_eq["eq_dnf_rate_gp"]
        .apply(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
        .fillna(DNF_NEUTRAL)
    )

    # Puntos acumulados del constructor en la temporada actual antes del GP
    equipo_gp["equipo_pts_temp_previos"] = (
        equipo_gp.groupby(["temporada", "constructor_id"])["eq_pts_gp"]
        .transform(lambda s: s.shift(1, fill_value=0.0).cumsum())
    )

    cols_equipo_merge = [
        "constructor_id", "race_id",
        "equipo_pos_media_3", "equipo_pos_media_5",
        "equipo_mejor_pos_3", "equipo_mejor_pos_5",
        "equipo_pts_media_3", "equipo_pts_media_5",
        "equipo_parrilla_media_3", "equipo_parrilla_media_5",
        "equipo_dnf_rate_10", "equipo_pts_temp_previos"
    ]
    df = df.merge(equipo_gp[cols_equipo_merge], on=["constructor_id", "race_id"], how="left")

    # =========================================================================
    # D. HISTORIAL EN EL CIRCUITO (Piloto y Constructor en ese trazado)
    # =========================================================================
    print("-> Calculando afinidad histórica con el circuito...")
    df = df.sort_values(["piloto_id", "circuito_id", "race_id"]).reset_index(drop=True)
    g_pil_circ = df.groupby(["piloto_id", "circuito_id"], group_keys=False)

    df["piloto_circuito_visitas"] = g_pil_circ.cumcount()
    df["piloto_circuito_pos_media"] = (
        g_pil_circ["pos_ajustada"]
        .apply(lambda s: s.shift(1).expanding(min_periods=1).mean())
    )
    # Si nunca ha corrido en ese circuito, imputar con su forma reciente (pos_media_5)
    df["piloto_circuito_pos_media"] = df["piloto_circuito_pos_media"].fillna(df["piloto_pos_media_5"])

    # Historial del equipo en ese circuito
    eq_circ = (
         equipo_gp.merge(
            df[["race_id", "circuito_id"]].drop_duplicates(), on="race_id", how="left"
        )
        .sort_values(["constructor_id", "circuito_id", "race_id"])
        .reset_index(drop=True)
    )
    eq_circ["equipo_circuito_pos_media"] = (
        eq_circ.groupby(["constructor_id", "circuito_id"], group_keys=False)["eq_pos_media_gp"]
        .apply(lambda s: s.shift(1).expanding(min_periods=1).mean())
    )
    df = df.merge(
        eq_circ[["constructor_id", "race_id", "equipo_circuito_pos_media"]],
        on=["constructor_id", "race_id"],
        how="left",
    )
    df["equipo_circuito_pos_media"] = df["equipo_circuito_pos_media"].fillna(df["equipo_pos_media_5"])

    # =========================================================================
    # E. INTERACCIONES Y VARIABLES DEL FIN DE SEMANA
    # =========================================================================
    # Diferencia entre la parrilla actual y su promedio reciente (¿clasificó mejor de lo normal?)
    df["parrilla_vs_media_piloto"] = df["parrilla"] - df["piloto_parrilla_media_5"]
    # Diferencia de ritmo reciente entre el piloto y la media de su propio equipo (dominio interno)
    df["piloto_vs_equipo_pos_5"] = df["piloto_pos_media_5"] - df["equipo_pos_media_5"]

    # =========================================================================
    # F. ETIQUETAS (TARGETS) PARA LEARNING TO RANK Y CLASIFICACIÓN BASE
    # =========================================================================
    # Relevancia entera para LightGBM lambdarank: P1 -> 19, P2 -> 18, ..., P20 o DNF -> 0
    df["target_relevancia"] = np.where(
        df["dnf"] == 1, 0, np.clip(20 - df["posicion_final"], 0, 19)
    ).astype(int)

    df["target_ganador"] = (df["posicion_final"] == 1).astype(int)
    df["target_podio"] = (df["posicion_final"] <= 3).astype(int)
    df["target_puntos"] = (df["puntos_carrera"] > 0).astype(int)

    # Reordenar cronológicamente para que los query_groups de LightGBM queden alineados
    df = df.sort_values(["temporada", "ronda", "posicion_final"]).reset_index(drop=True)
    return df

# Lista oficial de features que usará el modelo en Fase 3 y Fase 4
FEATURES_MODELO = [
    "parrilla",
    "parrilla_vs_media_piloto",
    "ronda",
    "puntos_acum_previos",
    "victorias_temp_previas",
    "podios_temp_previos",
    "gap_puntos_lider",
    "ratio_puntos_lider",
    "pos_campeonato_previa",
    "piloto_carreras_previas",
    "piloto_pos_media_3",
    "piloto_pos_media_5",
    "piloto_pos_media_10",
    "piloto_pos_ewma_5",
    "piloto_pts_media_3",
    "piloto_pts_media_5",
    "piloto_pts_media_10",
    "piloto_parrilla_media_3",
    "piloto_parrilla_media_5",
    "piloto_dnf_rate_3",
    "piloto_dnf_rate_5",
    "piloto_dnf_rate_10",
    "piloto_delta_pos_media_5",
    "equipo_pos_media_3",
    "equipo_pos_media_5",
    "equipo_mejor_pos_3",
    "equipo_mejor_pos_5",
    "equipo_pts_media_3",
    "equipo_pts_media_5",
    "equipo_parrilla_media_3",
    "equipo_parrilla_media_5",
    "equipo_dnf_rate_10",
    "equipo_pts_temp_previos",
    "piloto_circuito_visitas",
    "piloto_circuito_pos_media",
    "equipo_circuito_pos_media",
    "piloto_vs_equipo_pos_5",
]

def imprimir_reporte_features(df: pd.DataFrame, ruta_salida):
    nulos_features = df[FEATURES_MODELO].isna().sum().sum()
    print("\n" + "=" * 65)
    print("REPORTE DE DIAGNÓSTICO - FASE 2 (FEATURE ENGINEERING)")
    print("=" * 65)
    print(f"Archivo guardado en     : {ruta_salida}")
    print(f"Dimensiones del dataset : {df.shape[0]:,} filas x {df.shape[1]} columnas")
    print(f"Total features de ML    : {len(FEATURES_MODELO)} variables predictoras")
    print(f"Nulos en features de ML : {nulos_features}")
    print(f"Rango target_relevancia : [{df['target_relevancia'].min()}, {df['target_relevancia'].max()}]")

    # Verificación anti-leakage: En Ronda 1 de cualquier año, puntos_acum_previos DEBE ser 0.0
    max_pts_r1 = df[df["ronda"] == 1]["puntos_acum_previos"].max()
    print(f"Check Anti-Leakage R1   : Max puntos previos en Ronda 1 = {max_pts_r1:.1f} (Esperado: 0.0)")

    # Correlación de Spearman rápida de cada feature con la posición final real
    print("\n--- Top 10 Features con mayor correlación con Posición Final ---")
    correlaciones = (
        df[FEATURES_MODELO]
        .apply(lambda x: x.corr(df["posicion_final"], method="spearman"))
        .abs()
        .sort_values(ascending=False)
    )
    for feat, val in correlaciones.head(10).items():
        print(f"  {feat:<28} : |rho| = {val:.4f}")
    print("=" * 65)

if __name__ == "__main__":
    ruta_raw = DIR_DATA_RAW / "f1_dataset_2014_2025.csv"
    df_raw = pd.read_csv(ruta_raw)
    df_feat = construir_features(df_raw)

    ruta_proc = DIR_DATA_PROCESSED / "f1_features_2014_2025.csv"
    df_feat.to_csv(ruta_proc, index=False)
    imprimir_reporte_features(df_feat, ruta_proc)