"""Modelos de mentira con la misma interfaz que modelos.py, para probar la app sin GPU ni descargas.

Se activa con MODO_SIMULACION=1 (ver app.py). Hacen una pausa corta y escriben en el log igual que
los reales, así se comprueban el flujo, los logs y la interfaz.
"""

import logging
import time

import numpy as np

from modelos import ESTILOS_CARTEL, SAMPLE_RATE_KOKORO, TONOS, VOCES_KOKORO, VOZ_POR_DEFECTO  # noqa: F401

logger = logging.getLogger("monzalbarba.modelos")

PAUSA = 0.6  # segundos por paso


def _paso(nombre):
    logger.info("[SIMULACIÓN] %s ...", nombre)
    time.sleep(PAUSA)
    logger.info("[SIMULACIÓN] %s: %.1f s", nombre, PAUSA)


def descargar_todo():
    logger.info("[SIMULACIÓN] Memoria liberada")


def generar_cronica(datos_reto, max_tokens=200, tono="cercano"):
    _paso(f"Crónica (tono={tono}, max_tokens={max_tokens})")
    r = datos_reto["ranking"]
    texto = (
        f"[{tono}] Entre el {datos_reto['desde']} y el {datos_reto['hasta']}, {datos_reto['n_vecinos']} vecinos "
        f"de Monzalbarba sumaron {datos_reto['km_totales']} km en {datos_reto['n_actividades']} salidas. "
        f"Lidera {r[0]['vecino']} con {r[0]['km']} km, seguido de {r[1]['vecino']} ({r[1]['km']} km). "
        f"La salida más larga fue de {datos_reto['actividad_mas_larga']['vecino']}: "
        f"{datos_reto['actividad_mas_larga']['km']} km. ¡A seguir moviéndose!"
    )
    return texto


# (palabras de la nota, recomendación de mentira) -> la primera que encaje. El real lo decide Qwen.
_RECOMENDACIONES = [
    (("rodilla", "dolor", "duele", "dolía", "molest", "lesi", "tobillo", "gemelo"),
     "Para unos días y no fuerces. Si el dolor sigue, consulta a un fisioterapeuta antes de volver a correr."),
    (("ahog", "pulso", "pulsaciones", "asfix", "no podía respirar"),
     "Empieza más lento: los primeros 2 km a un ritmo en el que puedas hablar, y vigila que el pulso no se dispare."),
    (("bajar", "objetivo", "más rápido", "mejorar", "marca", "ritmo de"),
     "Mete una sesión de series a la semana (por ejemplo 6 x 400 m) y deja el resto de días suaves."),
    (("cansad", "agotad", "reventad", "sin fuerzas", "fatal"),
     "Mañana descanso o rodaje muy suave. Duerme bien e hidrátate antes de la próxima salida."),
    (("bien", "genial", "contento", "fácil", "cuesta menos", "volando"),
     "Vas por buen camino: añade 1 km a tu salida larga de la semana que viene, sin subir el ritmo."),
]


def generar_informe(datos_actividad, sentimiento, max_tokens=150, nota=""):
    _paso(f"Informe y recomendación (sentimiento={sentimiento}, max_tokens={max_tokens})")
    d = datos_actividad
    informe = (
        f"Has corrido {d['km']} km en {d['tiempo']} a {d['ritmo_medio']}/km. Fue {d['tipo_ritmo']}. "
        f"Tu pulso medio fue {d['fc_media']} ppm y te has sentido {sentimiento}."
    )
    texto = (nota or "").lower()
    recomendacion = next(
        (rec for palabras, rec in _RECOMENDACIONES if any(p in texto for p in palabras)),
        "Sigue así: mantén 2 o 3 salidas suaves por semana y escucha a tu cuerpo.",
    )
    return informe, recomendacion


def traducir(texto, modelo="opus"):
    if modelo not in ("opus", "hymt"):
        raise ValueError(f"Modelo de traducción desconocido: {modelo!r}")
    _paso(f"Traducción ({modelo})")
    return f"(EN, simulated with {modelo}) " + texto


def generar_cartel(prompt_en, estilo="cartel deportivo", datos_reto=None):
    """Fondo de mentira (degradado con colinas) en lugar de FLUX; el texto se pone igual que con el real."""
    from PIL import Image, ImageDraw

    import cartel

    _paso(f"Cartel (estilo={estilo})")
    logger.info("[SIMULACIÓN] Prompt del fondo: %s", cartel.prompt_fondo(prompt_en, estilo))
    img = Image.new("RGB", (768, 768))
    dib = ImageDraw.Draw(img)
    for y in range(768):  # cielo de amanecer
        t = y / 767
        dib.line([(0, y), (768, y)], fill=(int(250 - 90 * t), int(180 + 20 * t), int(120 + 110 * t)))
    dib.ellipse([300, 200, 470, 370], fill=(255, 230, 150))
    dib.polygon([(0, 520), (250, 420), (520, 500), (768, 410), (768, 768), (0, 768)], fill=(70, 120, 80))
    dib.polygon([(0, 600), (380, 540), (768, 590), (768, 768), (0, 768)], fill=(50, 95, 65))
    return cartel.componer(img, datos_reto) if datos_reto else img


def analizar_sentimiento(nota):
    _paso("Sentimiento")
    import re

    # \b al principio: "mal" no debe encajar dentro de "normal"
    malo = re.search(r"\b(mal|dol|duele|fatal|cansad|reventad|ahog|horrible|lesi)", nota.lower())
    bueno = re.search(r"\b(bien|genial|feliz|contento|guay|increíble|volando)", nota.lower())
    etiqueta = "negativo" if malo else "positivo" if bueno else "neutro"
    probs = {"positivo": 0.1, "negativo": 0.1, "neutro": 0.1}
    probs[etiqueta] = 0.8
    return etiqueta, probs


def texto_a_voz(texto, voz=VOZ_POR_DEFECTO):
    _paso(f"Voz ({voz})")
    t = np.linspace(0, 1.5, int(SAMPLE_RATE_KOKORO * 1.5), endpoint=False)
    return SAMPLE_RATE_KOKORO, (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
