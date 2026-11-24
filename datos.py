"""Lectura de los CSV de COROS (uno por actividad, una fila por km + Summary) y agregados con pandas."""

CARPETA_DATOS = "data"


def leer_actividad(ruta):
    """CSV de COROS -> (splits: DataFrame, resumen: Series)."""
    # TODO: tiempos vienen como "00:06:03    " -> strip + to_timedelta
    # TODO: separar la fila "Summary" de los splits; el último split suele ser parcial (<1 km)
    raise NotImplementedError


def cargar_actividades(carpeta=CARPETA_DATOS):
    """Todos los CSV -> DataFrame con una fila por actividad.

    El CSV no trae ni fecha ni nombre: salen del nombre del fichero (alias_YYYY-MM-DD.csv).
    """
    # TODO
    raise NotImplementedError


def resumen_reto(df):
    """km totales, ranking por vecino y demás cifras del reto -> dict."""
    # TODO
    raise NotImplementedError


def resumen_actividad(splits, resumen):
    """Cifras de una carrera (ritmo por km, FC, desnivel, split negativo/positivo) -> dict."""
    # TODO
    raise NotImplementedError
