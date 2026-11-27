"""Benchmark para la tabla del apartado 6: 4 llamadas por modelo -> resultados/tiempos.csv

Llama a las mismas funciones de modelos.py que usa la app, así que se mide lo mismo que
ve el usuario. Un modelo por ejecución (o todos seguidos con `todo`; modelos.py libera la
VRAM al cambiar de uno a otro):

    python medir_tiempos.py sentimiento
    python medir_tiempos.py traduccion_opus
    python medir_tiempos.py traduccion_hymt
    python medir_tiempos.py generacion
    python medir_tiempos.py imagen
    python medir_tiempos.py voz
    python medir_tiempos.py todo

    MODO_SIMULACION=1 python medir_tiempos.py todo    # sin modelos, para probar el script

Columnas del CSV: input, tarea, modelo, resultado, tiempo_s, bien_mal, comentario.
bien_mal y comentario quedan vacías para rellenarlas a mano. Si ya había filas de ese
modelo en el CSV, se sustituyen. En simulación se escribe en resultados/tiempos_simulacion.csv.

Antes de las 4 llamadas medidas se hace una de calentamiento que no cuenta: la primera
llamada incluye la carga del modelo y falsearía los tiempos.
"""

import csv
import logging
import os
import sys
import time
from pathlib import Path

import datos
import registro

MODO_SIMULACION = os.environ.get("MODO_SIMULACION", "0") == "1"
if MODO_SIMULACION:
    import simulacion as modelos
else:
    import modelos
import modelos as nombres  # solo para los nombres de los modelos (no carga nada)

logger = logging.getLogger("monzalbarba.medir")

RESULTADOS = Path("resultados")
CSV_TIEMPOS = RESULTADOS / ("tiempos_simulacion.csv" if MODO_SIMULACION else "tiempos.csv")
COLUMNAS = ["input", "tarea", "modelo", "resultado", "tiempo_s", "bien_mal", "comentario"]

# ---------------------------------------------------------------- entradas

# Mismas frases para opus y hymt (también sirven para el apartado 7)
FRASES_TRADUCCION = [
    "Hoy tocaba rodaje suave, pero el domingo haré la tirada larga de 14 km a ritmo de 5:30.",
    "Marta lidera el reto de Monzalbarba con 44,1 km, seguida de Lucía con 42,1 km.",
    "Tres semanas después de arrancar el reto, los vecinos de Monzalbarba ya suman más de 200 kilómetros "
    "y el ayuntamiento anima a todos a calzarse las zapatillas y salir a correr por la ribera del Ebro.",
    "Las series me han dejado reventado, pero ha merecido la pena.",
]

# Los 4 estilos de cartel de la interfaz: FLUX hace el fondo sin texto (cartel.prompt_fondo)
# y cartel.componer() pone encima título, podio y totales del reto.
ESTILOS_CARTEL = ["cartel deportivo", "ilustración plana", "fotografía", "cómic"]

NOTAS = [
    "Muy bien, cada vez me cuesta menos y he bajado de 5 minutos el kilómetro.",
    "Me ahogaba desde el principio, no sé qué me pasa, fatal.",
    "Salida normal de 5 km, sin más.",
    "Genial, otra vez me ha dolido la rodilla en el km 3.",  # ironía: debería salir negativo
]

TEXTOS_VOZ = [
    "Hola, este es tu informe de la carrera de hoy.",
    "Has corrido 5,03 kilómetros en 27 minutos y 58 segundos, a un ritmo medio de 5:33 por kilómetro.",
    "Tu carrera fue progresiva: empezaste a 6:03 el kilómetro y terminaste a 5:00. Tu frecuencia cardiaca "
    "media fue de 176 pulsaciones. Como consejo, mañana haz un rodaje suave o descansa para recuperar.",
    "Enhorabuena, Marta: lideras el reto Monzalbarba se mueve con 44,1 kilómetros.",
]

# Carreras de data/ para los informes: (fichero, nota del corredor, sentimiento de la nota).
# La recomendación debe responder a la nota (objetivo de ritmo en una, dolor y ahogo en la otra).
INFORMES = [
    ("pedro_2026-11-03.csv", "Muy bien, cada vez me cuesta menos. Quiero bajar de 6 min/km", "positivo"),
    ("nerea_2026-11-22.csv", "Me ahogaba desde el principio y me dolía la rodilla al final", "negativo"),
]


def _informe(act, nota, sentimiento):
    informe, recomendacion = modelos.generar_informe(act, sentimiento, max_tokens=150, nota=nota)
    return f"INFORME: {informe} | RECOMENDACIÓN: {recomendacion}"


def entradas_generacion():
    """-> [(descripción para la columna input, función sin argumentos)]"""
    reto = datos.resumen_reto(datos.cargar_actividades())
    casos = [
        ("Crónica del reto con todos los CSV de data/ (tono formal, 200 tokens)",
         lambda: modelos.generar_cronica(reto, max_tokens=200, tono="formal")),
        ("Crónica del reto con todos los CSV de data/ (tono redes sociales, 200 tokens)",
         lambda: modelos.generar_cronica(reto, max_tokens=200, tono="redes sociales")),
    ]
    for fichero, nota, sentimiento in INFORMES:
        act = datos.resumen_actividad(*datos.leer_actividad(Path(datos.CARPETA_DATOS) / fichero))
        casos.append((f"Informe + recomendación de {fichero}. Nota ({sentimiento}): \"{nota}\"",
                      lambda act=act, n=nota, s=sentimiento: _informe(act, n, s)))
    return casos


def _guardar_imagen(estilo, reto, n):
    ruta = RESULTADOS / f"cartel_{n}.png"
    modelos.generar_cartel(None, estilo, reto).save(ruta)
    return str(ruta)


def _guardar_voz(texto, n):
    import soundfile as sf

    sr, audio = modelos.texto_a_voz(texto)
    ruta = RESULTADOS / f"voz_{n}.wav"
    sf.write(ruta, audio, sr)
    return f"{ruta} ({len(audio) / sr:.1f} s de audio)"


def _sentimiento(nota):
    etiqueta, probs = modelos.analizar_sentimiento(nota)
    return f"{etiqueta} ({probs[etiqueta]:.2f})"


def casos(tarea):
    """-> (nombre en la tabla, modelo, [(input, función)]). Las funciones reciben el nº de llamada."""
    if tarea == "generacion":
        return "Generación de texto", nombres.MODELO_TEXTO, [
            (desc, lambda n, f=f: f()) for desc, f in entradas_generacion()]
    if tarea in ("traduccion_opus", "traduccion_hymt"):
        clave = tarea.split("_")[1]
        letra, modelo = ("A", nombres.MODELO_TRAD_OPUS) if clave == "opus" else ("B", nombres.MODELO_TRAD_HYMT)
        return f"Traducción es→en ({letra})", modelo, [
            (t, lambda n, t=t: modelos.traducir(t, clave)) for t in FRASES_TRADUCCION]
    if tarea == "imagen":
        import cartel
        reto = datos.resumen_reto(datos.cargar_actividades())
        return "Texto a imagen", nombres.MODELO_IMAGEN, [
            (cartel.prompt_fondo(None, e), lambda n, e=e: _guardar_imagen(e, reto, n)) for e in ESTILOS_CARTEL]
    if tarea == "sentimiento":
        return "Análisis de sentimiento", nombres.MODELO_SENTIMIENTO, [
            (nota, lambda n, nota=nota: _sentimiento(nota)) for nota in NOTAS]
    if tarea == "voz":
        return "Texto a voz", nombres.MODELO_VOZ, [
            (t, lambda n, t=t: _guardar_voz(t, n)) for t in TEXTOS_VOZ]
    raise ValueError(tarea)


TAREAS = ["sentimiento", "traduccion_opus", "traduccion_hymt", "generacion", "imagen", "voz"]

# ---------------------------------------------------------------- medición


def _sincronizar():
    """Espera a que la GPU termine, para medir el trabajo y no solo el lanzamiento."""
    if MODO_SIMULACION:
        return
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def medir(funcion, *args, **kwargs):
    """-> (resultado, segundos) con time.perf_counter()."""
    _sincronizar()
    t0 = time.perf_counter()
    resultado = funcion(*args, **kwargs)
    _sincronizar()
    return resultado, time.perf_counter() - t0


def ejecutar(tarea):
    nombre, modelo, lista = casos(tarea)
    logger.info("=== %s · %s", nombre, modelo)

    logger.info("Calentamiento (carga del modelo + 1 llamada, no se cuenta)")
    _, seg = medir(lista[0][1], 0)
    logger.info("Calentamiento: %.1f s", seg)

    filas = []
    for n, (entrada, funcion) in enumerate(lista, 1):
        resultado, seg = medir(funcion, n)
        logger.info("[%d/4] %.2f s · %s", n, seg, entrada[:70])
        print(f"    -> {resultado}\n")
        filas.append(dict(input=entrada, tarea=nombre, modelo=modelo, resultado=resultado,
                          tiempo_s=f"{seg:.2f}", bien_mal="", comentario=""))
    logger.info("Media %s: %.2f s", modelo, sum(float(f["tiempo_s"]) for f in filas) / len(filas))
    guardar(filas, modelo)
    modelos.descargar_todo()


def guardar(filas, modelo):
    RESULTADOS.mkdir(exist_ok=True)
    previas = []
    if CSV_TIEMPOS.exists():
        with open(CSV_TIEMPOS, encoding="utf-8-sig", newline="") as f:
            previas = [r for r in csv.DictReader(f) if r["modelo"] != modelo]
    with open(CSV_TIEMPOS, "w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig: Excel lo abre bien
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        w.writeheader()
        w.writerows(previas + filas)
    logger.info("Guardado en %s", CSV_TIEMPOS)


def _equipo():
    if MODO_SIMULACION:
        return "simulación (sin modelos)"
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        return f"cuda · {p.name} ({p.total_memory / 2**30:.0f} GB)"
    return "cpu (sin GPU: los tiempos no son representativos)"


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in [*TAREAS, "todo"]:
        sys.exit(f"Uso: python medir_tiempos.py [{' | '.join([*TAREAS, 'todo'])}]")
    registro.configurar()
    RESULTADOS.mkdir(exist_ok=True)
    logger.info("Equipo: %s", _equipo())
    for t in TAREAS if sys.argv[1] == "todo" else [sys.argv[1]]:
        try:
            ejecutar(t)
        except Exception:  # que un modelo que falla no impida medir los demás con `todo`
            logger.exception("Falló la medición de %s", t)
            modelos.descargar_todo()
