"""Lectura de los CSV de COROS (uno por actividad, una fila por km + Summary) y agregados con pandas."""

import logging
import re
from pathlib import Path

import pandas as pd

logger = logging.getLogger("monzalbarba.datos")

CARPETA_DATOS = "data"

COLUMNAS_TIEMPO = ["Time", "Moving Time", "Avg Pace", "Avg Moving Pace", "Best Pace"]
COLUMNAS_NUMERICAS = [
    "GetDistance", "Elevation Gain", "Elev Loss", "Avg Run Cadence", "Max Run Cadence",
    "Avg Stride Length", "Avg HR", "Max HR", "Avg Temperature", "Calories",
]
# Margen (s/km) para decidir si una carrera fue de split negativo, positivo o regular.
MARGEN_RITMO_S = 3

# alias_YYYY-MM-DD.csv  (el alias puede llevar guiones bajos: se coge la última parte como fecha)
PATRON_NOMBRE = re.compile(r"^(?P<alias>.+)_(?P<fecha>\d{4}-\d{2}-\d{2})$")


# ---------------------------------------------------------------- formato

def formatear_ritmo(segundos):
    """215.4 -> '3:35' (min/km)."""
    segundos = int(round(float(segundos)))
    return f"{segundos // 60}:{segundos % 60:02d}"


def formatear_duracion(td):
    """Timedelta -> 'h:mm:ss'."""
    total = int(round(pd.Timedelta(td).total_seconds()))
    return f"{total // 3600}:{(total % 3600) // 60:02d}:{total % 60:02d}"


# ---------------------------------------------------------------- lectura

def _convertir(df):
    """Quita los espacios y pasa tiempos a Timedelta y el resto a número."""
    df = df.copy()
    for col in COLUMNAS_TIEMPO:
        df[col] = pd.to_timedelta(df[col])
    for col in COLUMNAS_NUMERICAS:
        df[col] = pd.to_numeric(df[col])
    return df


def leer_actividad(ruta):
    """CSV de COROS -> (splits: DataFrame, resumen: Series)."""
    ruta = Path(ruta)
    df = pd.read_csv(ruta, dtype=str)
    df = df.apply(lambda col: col.str.strip())  # los tiempos vienen como "00:06:03    "

    faltan = [c for c in ["Split", *COLUMNAS_TIEMPO, *COLUMNAS_NUMERICAS] if c not in df.columns]
    if faltan:
        raise ValueError(f"{ruta.name}: faltan columnas de COROS: {', '.join(faltan)}")

    es_resumen = df["Split"].str.lower() == "summary"
    if not es_resumen.any():
        raise ValueError(f"{ruta.name}: no tiene la fila Summary")
    if (~es_resumen).sum() == 0:
        raise ValueError(f"{ruta.name}: no tiene splits")

    resumen = _convertir(df[es_resumen]).iloc[0]
    splits = _convertir(df[~es_resumen])
    splits["Split"] = splits["Split"].astype(int)
    splits = splits.reset_index(drop=True)
    # El último split suele ser parcial (<1 km): se marca para no mezclarlo en las comparaciones.
    splits["parcial"] = splits["GetDistance"] < 0.99
    splits["ritmo_s"] = splits["Avg Pace"].dt.total_seconds()
    return splits, resumen


def _listar_csv(origen):
    if isinstance(origen, (str, Path)) and Path(origen).is_dir():
        return sorted(Path(origen).glob("*.csv"))
    if isinstance(origen, (str, Path)):
        return [Path(origen)]
    return [Path(p) for p in origen]


def cargar_actividades(origen=CARPETA_DATOS):
    """Todos los CSV -> DataFrame con una fila por actividad.

    `origen` es una carpeta o una lista de rutas (por ejemplo, los ficheros que sube el usuario).
    El CSV no trae ni fecha ni nombre: salen del nombre del fichero (alias_YYYY-MM-DD.csv).
    Los ficheros que no se pueden leer se saltan con un aviso en el log.
    """
    filas = []
    rutas = _listar_csv(origen)
    logger.info("Leyendo %d fichero(s) CSV", len(rutas))
    for ruta in rutas:
        m = PATRON_NOMBRE.match(ruta.stem)
        if not m:
            logger.warning("%s: el nombre no sigue el formato alias_YYYY-MM-DD.csv, se salta", ruta.name)
            continue
        try:
            _, resumen = leer_actividad(ruta)
        except Exception as e:  # CSV roto, columnas que faltan, números mal formados...
            logger.warning("%s: no se pudo leer (%s), se salta", ruta.name, e)
            continue
        filas.append({
            "vecino": m["alias"].capitalize(),
            "fecha": pd.Timestamp(m["fecha"]),
            "archivo": ruta.name,
            "km": float(resumen["GetDistance"]),
            "tiempo": resumen["Time"],
            "ritmo_s": resumen["Avg Pace"].total_seconds(),
            "fc_media": float(resumen["Avg HR"]),
            "fc_max": float(resumen["Max HR"]),
            "desnivel_pos": float(resumen["Elevation Gain"]),
            "desnivel_neg": float(resumen["Elev Loss"]),
            "calorias": float(resumen["Calories"]),
        })
    if not filas:
        raise ValueError("No se ha podido leer ningún CSV válido (formato alias_YYYY-MM-DD.csv)")
    df = pd.DataFrame(filas).sort_values(["fecha", "vecino"]).reset_index(drop=True)
    logger.info("%d actividades de %d vecinos cargadas", len(df), df["vecino"].nunique())
    return df


# ---------------------------------------------------------------- resúmenes

def resumen_reto(df):
    """km totales, ranking por vecino y demás cifras del reto -> dict."""
    por_vecino = df.groupby("vecino").agg(
        km=("km", "sum"),
        actividades=("km", "size"),
        tiempo=("tiempo", "sum"),
    )
    # ritmo medio ponderado por km (tiempo total / km total), no la media de los ritmos
    por_vecino["ritmo_s"] = por_vecino["tiempo"].dt.total_seconds() / por_vecino["km"]
    por_vecino = por_vecino.sort_values(["km", "actividades"], ascending=False)

    ranking = [
        {
            "posicion": i,
            "vecino": vecino,
            "km": round(float(fila["km"]), 1),
            "actividades": int(fila["actividades"]),
            "ritmo_medio": formatear_ritmo(fila["ritmo_s"]),
        }
        for i, (vecino, fila) in enumerate(por_vecino.iterrows(), start=1)
    ]

    larga = df.loc[df["km"].idxmax()]
    constante = por_vecino["actividades"].idxmax()
    tiempo_total = df["tiempo"].sum()
    resumen = {
        "desde": df["fecha"].min().strftime("%Y-%m-%d"),
        "hasta": df["fecha"].max().strftime("%Y-%m-%d"),
        "n_vecinos": int(df["vecino"].nunique()),
        "n_actividades": int(len(df)),
        "km_totales": round(float(df["km"].sum()), 1),
        "tiempo_total": formatear_duracion(tiempo_total),
        "ritmo_medio": formatear_ritmo(tiempo_total.total_seconds() / df["km"].sum()),
        "ranking": ranking,
        "actividad_mas_larga": {
            "vecino": larga["vecino"],
            "km": round(float(larga["km"]), 1),
            "fecha": larga["fecha"].strftime("%Y-%m-%d"),
        },
        "vecino_mas_constante": {
            "vecino": constante,
            "actividades": int(por_vecino.loc[constante, "actividades"]),
        },
    }
    logger.info(
        "Reto: %.1f km en %d actividades de %d vecinos (lidera %s)",
        resumen["km_totales"], resumen["n_actividades"], resumen["n_vecinos"], ranking[0]["vecino"],
    )
    return resumen


def resumen_actividad(splits, resumen):
    """Cifras de una carrera (ritmo por km, FC, desnivel, split negativo/positivo) -> dict."""
    completos = splits[~splits["parcial"]]
    n = len(completos)

    if n >= 2:
        primera = completos.iloc[: n // 2]
        segunda = completos.iloc[(n + 1) // 2:]  # si n es impar se deja fuera el km del medio
        dif_ritmo = float(segunda["ritmo_s"].mean() - primera["ritmo_s"].mean())
        fc_primera = float(primera["Avg HR"].mean())
        fc_segunda = float(segunda["Avg HR"].mean())
        if dif_ritmo < -MARGEN_RITMO_S:
            tipo = "split negativo (la segunda mitad fue más rápida)"
        elif dif_ritmo > MARGEN_RITMO_S:
            tipo = "split positivo (la segunda mitad fue más lenta)"
        else:
            tipo = "ritmo regular"
    else:
        dif_ritmo, fc_primera, fc_segunda = 0.0, float(splits["Avg HR"].mean()), float(splits["Avg HR"].mean())
        tipo = "carrera corta (menos de 2 km completos)"

    ref = completos if n else splits
    datos = {
        "km": round(float(resumen["GetDistance"]), 2),
        "tiempo": formatear_duracion(resumen["Time"]),
        "ritmo_medio": formatear_ritmo(resumen["Avg Pace"].total_seconds()),
        "mejor_ritmo": formatear_ritmo(resumen["Best Pace"].total_seconds()),
        "fc_media": int(resumen["Avg HR"]),
        "fc_max": int(resumen["Max HR"]),
        "desnivel_pos": int(resumen["Elevation Gain"]),
        "desnivel_neg": int(resumen["Elev Loss"]),
        "cadencia_media": int(resumen["Avg Run Cadence"]),
        "temperatura": int(resumen["Avg Temperature"]),
        "calorias": int(resumen["Calories"]),
        "tipo_ritmo": tipo,
        "diferencia_ritmo_s": round(dif_ritmo, 1),
        "fc_primera_mitad": round(fc_primera),
        "fc_segunda_mitad": round(fc_segunda),
        "km_mas_rapido": int(ref.loc[ref["ritmo_s"].idxmin(), "Split"]),
        "km_mas_lento": int(ref.loc[ref["ritmo_s"].idxmax(), "Split"]),
        "splits": [
            {
                "km": int(f["Split"]),
                "distancia": float(f["GetDistance"]),
                "ritmo": formatear_ritmo(f["ritmo_s"]),
                "fc": int(f["Avg HR"]),
                "desnivel": int(f["Elevation Gain"] - f["Elev Loss"]),
            }
            for _, f in splits.iterrows()
        ],
    }
    logger.info("Actividad: %.2f km a %s/km, FC media %d, %s", datos["km"], datos["ritmo_medio"], datos["fc_media"], tipo)
    return datos
