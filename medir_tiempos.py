"""Benchmark: 4 llamadas por modelo -> resultados/tiempos.csv
Columnas: input, tarea, modelo, resultado, tiempo_s
"""

# Mismas frases para opus y translategemma
ENTRADAS = {
    "generacion": [],
    "traduccion": [],
    "imagen": [],
    "sentimiento": [],
    "voz": [],
}


def medir(funcion, *args, **kwargs):
    # TODO: perf_counter; hacer una llamada de warm-up antes, la primera incluye la carga
    raise NotImplementedError


if __name__ == "__main__":
    pass
