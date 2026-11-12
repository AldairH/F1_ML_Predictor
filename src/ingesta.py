# src/ingesta.py
import time
import requests
import pandas as pd
from config import DIR_DATA_RAW, ANIO_INICIO, ANIO_FIN

BASE_URL = "https://api.jolpi.ca/ergast/f1"

def obtener_jsonPaginado(endpoint: str) -> list:
    """Descarga todas las páginas de un endpoint de Jolpica/Ergast."""
    registros = []
    limit = 100
    offset = 0
    while True:
        url = f"{BASE_URL}/{endpoint}.json?limit={limit}&offset={offset}"
        resp = requests.get(url, timeout=15)
        if resp.status_code == 429:
            print("  [!] Límite de peticiones alcanzado, esperando 3 segundos...")
            time.sleep(3)
            continue
        resp.raise_for_status()
        data = resp.json()["MRData"]
        carreras = data["RaceTable"]["Races"]
        if not carreras:
            break
        registros.extend(carreras)
        total = int(data["total"])
        offset += limit
        if offset >= total:
            break
        time.sleep(0.25)  # Respetar rate-limit de la API
    return registros

def es_dnf(status: str, position_text: str) -> int:
    """
    Determina si el piloto abandonó (1) o terminó/clasificó (0).
    En F1, 'Finished' o '+X Laps' significa que completó la carrera.
    """
    if status == "Finished" or status.startswith("+"):
        return 0
    # Si positionText no es numérico (ej. 'R' de Retired, 'D' Disqualified, 'W' Withdrawn)
    if not position_text.isdigit():
        return 1
    return 0

def descargar_temporadas(anio_inicio: int, anio_fin: int) -> pd.DataFrame:
    filas = []
    print("=" * 65)
    print(f"INICIANDO DESCARGA DE DATOS F1 ({anio_inicio} - {anio_fin})")
    print("=" * 65)

    for anio in range(anio_inicio, anio_fin + 1):
        print(f"-> Descargando temporada {anio}...", end=" ", flush=True)
        carreras_raw = obtener_jsonPaginado(f"{anio}/results")
        
        # Descargar puntos de Sprint (existen desde 2021)
        mapa_puntos_sprint = {}
        if anio >= 2021:
            sprints_raw = obtener_jsonPaginado(f"{anio}/sprint")
            for sp in sprints_raw:
                ronda = int(sp["round"])
                for res in sp.get("SprintResults", []):
                    driver_id = res["Driver"]["driverId"]
                    pts_sp = float(res["points"])
                    mapa_puntos_sprint[(ronda, driver_id)] = pts_sp

        # Fusionar resultados por ronda (por si la paginación cortó una carrera a la mitad)
        carreras_por_ronda = {}
        for c in carreras_raw:
            ronda = int(c["round"])
            if ronda not in carreras_por_ronda:
                carreras_por_ronda[ronda] = c
            else:
                carreras_por_ronda[ronda]["Results"].extend(c["Results"])

        total_rondas = len(carreras_por_ronda)
        for ronda, info in sorted(carreras_por_ronda.items()):
            circuito_id = info["Circuit"]["circuitId"]
            nombre_gp = info["raceName"]
            fecha = info["date"]

            for res in info["Results"]:
                driver = res["Driver"]
                driver_id = driver["driverId"]
                codigo = driver.get("code", driver_id[:3].upper())
                nombre_piloto = f"{driver['givenName']} {driver['familyName']}"
                
                constructor_id = res["Constructor"]["constructorId"]
                nombre_equipo = res["Constructor"]["name"]

                grid = int(res["grid"])
                # En F1, grid == 0 significa salida desde el Pit Lane (lo mapeamos a 20)
                grid_limpio = 20 if grid == 0 else grid

                pos_final = int(res["position"])
                pos_text = res["positionText"]
                status = res["status"]
                dnf = es_dnf(status, pos_text)

                pts_carrera = float(res["points"])
                pts_sprint = mapa_puntos_sprint.get((ronda, driver_id), 0.0)

                filas.append({
                    "temporada": anio,
                    "ronda": ronda,
                    "fecha": fecha,
                    "gp_nombre": nombre_gp,
                    "circuito_id": circuito_id,
                    "piloto_id": driver_id,
                    "piloto_codigo": codigo,
                    "piloto_nombre": nombre_piloto,
                    "constructor_id": constructor_id,
                    "constructor_nombre": nombre_equipo,
                    "parrilla": grid_limpio,
                    "posicion_final": pos_final,
                    "status": status,
                    "dnf": dnf,
                    "puntos_carrera": pts_carrera,
                    "puntos_sprint": pts_sprint,
                    "puntos_totales_finde": pts_carrera + pts_sprint
                })
        print(f"OK ({total_rondas} GPs procesados)")

    df = pd.DataFrame(filas)
    df = df.sort_values(["temporada", "ronda", "posicion_final"]).reset_index(drop=True)
    return df

def imprimir_reporte(df: pd.DataFrame, ruta_archivo):
    print("\n" + "=" * 65)
    print("REPORTE DE DIAGNÓSTICO - FASE 1 (INGESTA DE DATOS)")
    print("=" * 65)
    print(f"Archivo guardado en   : {ruta_archivo}")
    print(f"Total de registros    : {len(df):,} filas (piloto-carrera)")
    print(f"Temporadas cubiertas  : {df['temporada'].min()} a {df['temporada'].max()} ({df['temporada'].nunique()} temporadas)")
    print(f"Total Grandes Premios : {df.groupby(['temporada', 'ronda']).ngroups}")
    print(f"Pilotos únicos        : {df['piloto_id'].nunique()}")
    print(f"Constructores únicos  : {df['constructor_id'].nunique()}")
    print(f"Circuitos únicos      : {df['circuito_id'].nunique()}")
    print(f"Tasa global de DNF    : {df['dnf'].mean() * 100:.2f}%")
    print(f"Valores nulos totales : {df.isna().sum().sum()}")
    
    print("\n--- Verificación de Campeones por Puntos Acumulados ( Muestra ) ---")
    for anio in [2014, 2021, 2023, 2024, 2025]:
        if anio in df["temporada"].values:
            tabla = (
                df[df["temporada"] == anio]
                .groupby("piloto_nombre")["puntos_totales_finde"]
                .sum()
                .sort_values(ascending=False)
            )
            lider = tabla.index[0]
            pts = tabla.iloc[0]
            segundo = tabla.index[1]
            pts_seg = tabla.iloc[1]
            print(f"  {anio}: 1° {lider} ({pts:.1f} pts) | 2° {segundo} ({pts_seg:.1f} pts)")
    print("=" * 65)

if __name__ == "__main__":
    df_f1 = descargar_temporadas(ANIO_INICIO, ANIO_FIN)
    ruta_salida = DIR_DATA_RAW / "f1_dataset_2014_2025.csv"
    df_f1.to_csv(ruta_salida, index=False)
    imprimir_reporte(df_f1, ruta_salida)