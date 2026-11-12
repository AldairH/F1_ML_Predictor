# src/simulador.py
import pickle
import numpy as np
import pandas as pd
from config import (
    DIR_DATA_PROCESSED,
    DIR_RESULTADOS,
    PUNTOS_CARRERA,
    PUNTOS_SPRINT,
    RANDOM_SEED,
)


class MotorDeterministaF1:
    """
    Representa el motor matemático determinista actual (Secciones 1 y 5 del documento).
    Calcula puntos máximos restantes, viabilidad matemática y condiciones mínimas.
    """

    @staticmethod
    def calcular_puntos_maximos_restantes(rondas_restantes_df: pd.DataFrame) -> float:
        if rondas_restantes_df.empty:
            return 0.0
        n_carreras = rondas_restantes_df["ronda"].nunique()
        sprints_por_ronda = rondas_restantes_df.groupby("ronda")["puntos_sprint"].max()
        n_sprints = int((sprints_por_ronda > 0).sum())
        return float(n_carreras * 25 + n_sprints * 8)

    @staticmethod
    def evaluar_supervivencia_matematica(
        puntos_actuales: pd.Series, max_pts_restantes: float
    ) -> pd.DataFrame:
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


class SimuladorPlackettLuceMC:
    """
    Simulador probabilístico acoplado: LightGBM (scores) -> Plackett-Luce -> Monte Carlo.
    Utiliza el Gumbel-Max Trick para muestrear permutaciones completas sin reemplazo.
    """

    def __init__(self, temperatura: float = 1.15, n_simulaciones: int = 10000, seed: int = RANDOM_SEED):
        self.temperatura = temperatura
        self.n_simulaciones = n_simulaciones
        self.rng = np.random.default_rng(seed)

    def probabilidades_victoria_plackett_luce(self, scores: np.ndarray) -> np.ndarray:
        logits = (scores - np.max(scores)) / self.temperatura
        pesos = np.exp(logits)
        return pesos / np.sum(pesos)

    def simular_carrera_plackett_luce(
        self, scores: np.ndarray, tasas_dnf: np.ndarray = None, es_sprint: bool = False
    ) -> np.ndarray:
        n_pilotos = len(scores)
        logits = (scores / self.temperatura).reshape(1, n_pilotos)

        ruido_gumbel = self.rng.gumbel(loc=0.0, scale=1.0, size=(self.n_simulaciones, n_pilotos))
        utilidad = logits + ruido_gumbel

        if tasas_dnf is not None and not es_sprint:
            prob_dnf = np.clip(tasas_dnf, 0.03, 0.25).reshape(1, n_pilotos)
            matriz_dnf = self.rng.random((self.n_simulaciones, n_pilotos)) < prob_dnf
            utilidad = np.where(matriz_dnf, utilidad - 100.0, utilidad)

        orden_llegada = np.argsort(-utilidad, axis=1)

        tabla_pts = np.array(
            PUNTOS_SPRINT[:n_pilotos] if es_sprint else PUNTOS_CARRERA[:n_pilotos],
            dtype=np.float32,
        )
        if len(tabla_pts) < n_pilotos:
            tabla_pts = np.pad(tabla_pts, (0, n_pilotos - len(tabla_pts)), constant_values=0.0)

        puntos_simulados = np.zeros((self.n_simulaciones, n_pilotos), dtype=np.float32)
        filas_idx = np.arange(self.n_simulaciones)[:, None]
        puntos_simulados[filas_idx, orden_llegada] = tabla_pts[np.arange(n_pilotos)]

        if tasas_dnf is not None and not es_sprint:
            puntos_simulados = np.where(matriz_dnf, 0.0, puntos_simulados)

        return puntos_simulados

    def _construir_estado_post_ronda(self, df_pasado: pd.DataFrame) -> pd.DataFrame:
        """
        Calcula el estado actualizado de cada piloto y constructor usando las carreras
        ya disputadas en la temporada actual (incluyendo `ronda_corte`), evitando arrastrar
        la inercia del monoplaza del año anterior.
        """
        df_pasado = df_pasado.sort_values("ronda")
        estado = df_pasado.groupby("piloto_id", as_index=False).last().copy()

        # 1. Acumulados reales de la temporada hasta ronda_corte (incluida)
        pts_tot = df_pasado.groupby("piloto_id")["puntos_totales_finde"].sum()
        wins_tot = df_pasado.groupby("piloto_id")["posicion_final"].apply(lambda s: (s == 1).sum())
        pods_tot = df_pasado.groupby("piloto_id")["posicion_final"].apply(lambda s: (s <= 3).sum())

        estado["puntos_acum_previos"] = estado["piloto_id"].map(pts_tot).fillna(0.0)
        estado["victorias_temp_previas"] = estado["piloto_id"].map(wins_tot).fillna(0)
        estado["podios_temp_previos"] = estado["piloto_id"].map(pods_tot).fillna(0)

        max_pts = estado["puntos_acum_previos"].max()
        estado["gap_puntos_lider"] = max_pts - estado["puntos_acum_previos"]
        estado["ratio_puntos_lider"] = np.where(
            max_pts > 0, estado["puntos_acum_previos"] / max_pts, 1.0
        )
        estado["pos_campeonato_previa"] = estado["puntos_acum_previos"].rank(
            ascending=False, method="min"
        )

        # 2. Forma del piloto estrictamente en el monoplaza de la temporada actual
        g_pil = df_pasado.groupby("piloto_id")
        pts_temp_10 = g_pil["puntos_carrera"].apply(lambda s: s.tail(10).mean())
        pts_temp_5 = g_pil["puntos_carrera"].apply(lambda s: s.tail(5).mean())
        pos_temp_10 = g_pil["pos_ajustada"].apply(lambda s: s.tail(10).mean())
        pos_temp_5 = g_pil["pos_ajustada"].apply(lambda s: s.tail(5).mean())
        grid_temp_5 = g_pil["parrilla"].apply(lambda s: s.tail(5).mean())
        dnf_temp_10 = g_pil["dnf"].apply(lambda s: 0.5 * s.tail(10).mean() + 0.5 * 0.12)

        ritmo_pts = 0.65 * estado["piloto_id"].map(pts_temp_10) + 0.35 * estado["piloto_id"].map(pts_temp_5)
        ritmo_pos = 0.65 * estado["piloto_id"].map(pos_temp_10) + 0.35 * estado["piloto_id"].map(pos_temp_5)
        ritmo_grid = estado["piloto_id"].map(grid_temp_5)
        tasa_dnf = estado["piloto_id"].map(dnf_temp_10)

        for w in [3, 5, 10]:
            estado[f"piloto_pts_media_{w}"] = ritmo_pts
            estado[f"piloto_pos_media_{w}"] = ritmo_pos
            estado[f"piloto_dnf_rate_{w}"] = tasa_dnf
        estado["piloto_pos_ewma_5"] = ritmo_pos
        estado["piloto_parrilla_media_3"] = ritmo_grid
        estado["piloto_parrilla_media_5"] = ritmo_grid

        # 3. Forma del constructor en el monoplaza de la temporada actual
        eq_gp = (
            df_pasado.groupby(["constructor_id", "ronda"], as_index=False)
            .agg(
                eq_pos=("pos_ajustada", "mean"),
                eq_mejor=("pos_ajustada", "min"),
                eq_pts=("puntos_totales_finde", "sum"),
                eq_grid=("parrilla", "mean"),
            )
            .sort_values("ronda")
        )
        g_eq = eq_gp.groupby("constructor_id")
        eq_pts_m = g_eq["eq_pts"].apply(lambda s: s.tail(8).mean())
        eq_pos_m = g_eq["eq_pos"].apply(lambda s: s.tail(8).mean())
        eq_mej_m = g_eq["eq_mejor"].apply(lambda s: s.tail(8).mean())
        eq_grd_m = g_eq["eq_grid"].apply(lambda s: s.tail(8).mean())
        eq_pts_tot = g_eq["eq_pts"].sum()

        for w in [3, 5]:
            estado[f"equipo_pts_media_{w}"] = estado["constructor_id"].map(eq_pts_m)
            estado[f"equipo_pos_media_{w}"] = estado["constructor_id"].map(eq_pos_m)
            estado[f"equipo_mejor_pos_{w}"] = estado["constructor_id"].map(eq_mej_m)
            estado[f"equipo_parrilla_media_{w}"] = estado["constructor_id"].map(eq_grd_m)

        estado["equipo_pts_temp_previos"] = estado["constructor_id"].map(eq_pts_tot)
        estado["piloto_vs_equipo_pos_5"] = estado["piloto_pos_media_5"] - estado["equipo_pos_media_5"]

        return estado

    def simular_resto_temporada(
        self,
        df_temporada: pd.DataFrame,
        ronda_corte: int,
        ranker_futuro,
        features_futuro: list,
    ) -> pd.DataFrame:
        df_pasado = df_temporada[df_temporada["ronda"] <= ronda_corte]
        df_futuro = df_temporada[df_temporada["ronda"] > ronda_corte]

        pilotos_info = (
            df_temporada.groupby("piloto_id", as_index=False)
            .last()[["piloto_id", "piloto_codigo", "piloto_nombre", "constructor_nombre"]]
        )

        pts_actuales = (
            df_pasado.groupby("piloto_id")["puntos_totales_finde"]
            .sum()
            .reindex(pilotos_info["piloto_id"], fill_value=0.0)
        )

        max_pts_rest = MotorDeterministaF1.calcular_puntos_maximos_restantes(df_futuro)
        df_det = MotorDeterministaF1.evaluar_supervivencia_matematica(pts_actuales, max_pts_rest)

        n_pilotos = len(pilotos_info)
        mapa_idx = {pid: i for i, pid in enumerate(pilotos_info["piloto_id"])}

        if df_futuro.empty:
            lider_id = pts_actuales.idxmax()
            res = pilotos_info.merge(df_det, on="piloto_id")
            res["pts_esperados_mc"] = res["puntos_actuales"]
            res["pts_p10_mc"] = res["puntos_actuales"]
            res["pts_p90_mc"] = res["puntos_actuales"]
            res["prob_campeon_mc"] = (res["piloto_id"] == lider_id).astype(float)
            return res.sort_values("puntos_actuales", ascending=False).reset_index(drop=True)

        estado_actual_piloto = self._construir_estado_post_ronda(df_pasado)
        acumulado_mc = np.tile(pts_actuales.to_numpy(dtype=np.float32), (self.n_simulaciones, 1))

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
                estado_actual_piloto[["piloto_id"] + cols_estaticas],
                on="piloto_id",
                how="left",
            )

            for col in features_futuro:
                if gp_sim[col].isna().any():
                    gp_sim[col] = gp_sim[col].fillna(gp_df[col])

            scores_gp = ranker_futuro.predict(gp_sim[features_futuro])
            tasas_dnf = gp_sim["piloto_dnf_rate_10"].to_numpy()
            indices_pilotos_gp = [mapa_idx[pid] for pid in gp_sim["piloto_id"]]

            tiene_sprint = gp_df["puntos_sprint"].max() > 0
            if tiene_sprint:
                pts_sp = self.simular_carrera_plackett_luce(scores_gp, tasas_dnf=None, es_sprint=True)
                acumulado_mc[:, indices_pilotos_gp] += pts_sp

            pts_dom = self.simular_carrera_plackett_luce(scores_gp, tasas_dnf=tasas_dnf, es_sprint=False)
            acumulado_mc[:, indices_pilotos_gp] += pts_dom

        desempate = pts_actuales.to_numpy(dtype=np.float32) * 1e-4
        ganadores_sim = np.argmax(acumulado_mc + desempate, axis=1)
        conteo_titulos = np.bincount(ganadores_sim, minlength=n_pilotos)
        prob_mc = conteo_titulos / self.n_simulaciones

        res = pilotos_info.merge(df_det, on="piloto_id")
        res["pts_esperados_mc"] = acumulado_mc.mean(axis=0)
        res["pts_p10_mc"] = np.percentile(acumulado_mc, 10, axis=0)
        res["pts_p90_mc"] = np.percentile(acumulado_mc, 90, axis=0)
        res["prob_campeon_mc"] = prob_mc

        res["prob_campeon_mc"] = np.where(res["matematicamente_vivo"], res["prob_campeon_mc"], 0.0)
        if res["prob_campeon_mc"].sum() > 0:
            res["prob_campeon_mc"] = res["prob_campeon_mc"] / res["prob_campeon_mc"].sum()

        return res.sort_values(["prob_campeon_mc", "puntos_actuales"], ascending=False).reset_index(drop=True)

def calibrar_y_probar_simulador():
    print("=" * 75)
    print("INICIANDO FASE 4: MOTOR PLACKETT-LUCE + SIMULADOR DE MONTE CARLO")
    print("=" * 75)

    df = pd.read_csv(DIR_DATA_PROCESSED / "f1_features_2014_2025.csv")
    with open(DIR_RESULTADOS / "modelos_entrenados.pkl", "rb") as f:
        modelos = pickle.load(f)

    # Usamos tau = 0.85 para capturar adecuadamente la incertidumbre en horizontes largos
    mejor_tau = 0.85
    print(f"[OK] Temperatura de simulación Monte Carlo configurada en: tau = {mejor_tau:.2f}")

    simulador = SimuladorPlackettLuceMC(temperatura=mejor_tau, n_simulaciones=10000)

    escenarios_demo = [
        (2021, 15, "Temporada 2021 - Tras Ronda 15 (GP de Rusia, faltan 7 carreras)"),
        (2023, 10, "Temporada 2023 - Tras Ronda 10 (GP de Gran Bretaña, faltan 12 carreras)"),
        (2025, 18, "Temporada 2025 - Tras Ronda 18 (GP de Singapur, faltan 6 carreras)"),
    ]

    for anio, ronda_corte, titulo in escenarios_demo:
        df_temp = df[df["temporada"] == anio].copy()
        rk_fut = modelos[anio]["ranker_futuro"]
        feats_fut = modelos[anio]["features_futuro"]

        tabla_mc = simulador.simular_resto_temporada(df_temp, ronda_corte, rk_fut, feats_fut)
        vivos_count = tabla_mc["matematicamente_vivo"].sum()

        print("\n" + "-" * 75)
        print(f"ESCENARIO: {titulo}")
        print(f"Pilotos matemáticamente vivos (Motor Determinista): {vivos_count} de {len(tabla_mc)}")
        print("-" * 75)
        print(
            f"{'Piloto':<20} | {'Pts Actual':>10} | {'Techo Max':>9} | "
            f"{'Pts Esp (P10-P90)':>20} | {'Base Det.':>9} | {'Prob ML+MC':>10}"
        )
        print("-" * 75)
        for _, r in tabla_mc.head(5).iterrows():
            rango_pts = f"{r['pts_esperados_mc']:5.1f} ({r['pts_p10_mc']:3.0f}-{r['pts_p90_mc']:3.0f})"
            print(
                f"{r['piloto_nombre']:<20} | {r['puntos_actuales']:>10.1f} | {r['techo_maximo']:>9.1f} | "
                f"{rango_pts:>20} | {r['prob_baseline_determinista']*100:>8.1f}% | "
                f"{r['prob_campeon_mc']*100:>9.2f}%"
            )

    print("\n" + "=" * 75)


if __name__ == "__main__":
    calibrar_y_probar_simulador()