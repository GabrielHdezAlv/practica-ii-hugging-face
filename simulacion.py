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


def generar_cronica(datos_reto, max_tokens=200, tono="boletín"):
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


def generar_informe(datos_actividad, sentimiento, max_tokens=150):
    _paso(f"Informe (sentimiento={sentimiento}, max_tokens={max_tokens})")
    d = datos_actividad
    return (
        f"Has corrido {d['km']} km en {d['tiempo']} a {d['ritmo_medio']}/km. Fue {d['tipo_ritmo']}. "
        f"Tu pulso medio fue {d['fc_media']} ppm. Te has sentido {sentimiento}: "
        f"descansa bien y mañana hazlo suave."
    )


def traducir(texto, modelo="opus"):
    if modelo not in ("opus", "hymt"):
        raise ValueError(f"Modelo de traducción desconocido: {modelo!r}")
    _paso(f"Traducción ({modelo})")
    return f"(EN, simulated with {modelo}) " + texto


def generar_cartel(prompt_en, estilo="cartel deportivo"):
    from PIL import Image, ImageDraw

    _paso(f"Cartel (estilo={estilo})")
    img = Image.new("RGB", (768, 768), "white")
    dib = ImageDraw.Draw(img)
    dib.rectangle([20, 20, 748, 748], outline="black", width=6)
    dib.text((60, 60), "MONZALBARBA SE MUEVE", fill="black")
    dib.text((60, 100), f"[simulacion - {estilo}]", fill="black")
    dib.text((60, 140), prompt_en[:80], fill="black")
    return img


def analizar_sentimiento(nota):
    _paso("Sentimiento")
    malo = any(p in nota.lower() for p in ("mal", "dolor", "fatal", "cansad", "horrible", "lesi"))
    bueno = any(p in nota.lower() for p in ("bien", "genial", "feliz", "contento", "guay", "increíble"))
    etiqueta = "negativo" if malo else "positivo" if bueno else "neutro"
    probs = {"positivo": 0.1, "negativo": 0.1, "neutro": 0.1}
    probs[etiqueta] = 0.8
    return etiqueta, probs


def texto_a_voz(texto, voz=VOZ_POR_DEFECTO):
    _paso(f"Voz ({voz})")
    t = np.linspace(0, 1.5, int(SAMPLE_RATE_KOKORO * 1.5), endpoint=False)
    return SAMPLE_RATE_KOKORO, (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
