"""Wrappers de los modelos de HF. Cargar bajo demanda y reutilizar la instancia.

No caben todos a la vez en 12 GB: solo hay un modelo "pesado" en memoria cada vez.
_cargar(clave, fabrica) libera el anterior (del + gc.collect() + torch.cuda.empty_cache())
antes de cargar el nuevo, y mide cuánto tarda cada paso (se ve en los logs).

Los imports de torch/transformers/diffusers/kokoro se hacen dentro de cada función para que
`import modelos` sea rápido y no falle si falta alguna librería que no se va a usar.
"""

import gc
import logging
import re
import time

logger = logging.getLogger("monzalbarba.modelos")

MODELO_TEXTO = "Qwen/Qwen3.5-4B"  # alt: HuggingFaceTB/SmolLM3-3B
MODELO_TRAD_OPUS = "Helsinki-NLP/opus-mt-es-en"
MODELO_TRAD_HYMT = "tencent/HY-MT1.5-1.8B"
MODELO_IMAGEN = "black-forest-labs/FLUX.2-klein-4B"  # alt: stabilityai/sd-turbo
MODELO_SENTIMIENTO = "pysentimiento/robertuito-sentiment-analysis"
MODELO_VOZ = "hexgrad/Kokoro-82M"  # alt: ResembleAI/chatterbox

VOCES_KOKORO = ["ef_dora", "em_alex", "em_santa"]  # español, lang_code="e"
VOZ_POR_DEFECTO = VOCES_KOKORO[0]
SAMPLE_RATE_KOKORO = 24000

TONOS = ["formal", "cercano", "redes sociales", "motivador"]
ESTILOS_CARTEL = ["cartel deportivo", "ilustración plana", "fotografía", "cómic"]

_ETIQUETAS_SENTIMIENTO = {"POS": "positivo", "NEG": "negativo", "NEU": "neutro"}

# ---------------------------------------------------------------- gestión de memoria

_cache = {}  # {clave: objeto}; solo se guarda un modelo pesado a la vez


def _liberar():
    """Descarga todo lo que hay en memoria y vacía la VRAM."""
    if not _cache:
        return
    logger.info("Liberando %s de memoria", ", ".join(_cache))
    _cache.clear()
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _cargar(clave, fabrica):
    """Devuelve el modelo `clave`; si no es el que hay cargado, libera VRAM y lo construye."""
    if clave in _cache:
        return _cache[clave]
    _liberar()
    logger.info("Cargando %s ...", clave)
    t0 = time.perf_counter()
    _cache[clave] = fabrica()
    logger.info("%s cargado en %.1f s", clave, time.perf_counter() - t0)
    return _cache[clave]


def descargar_todo():
    """Para el botón de 'liberar memoria' y para medir tiempos desde cero."""
    _liberar()


def _dispositivo():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _tipo():
    import torch
    return torch.bfloat16 if torch.cuda.is_available() else torch.float32


class _Medida:
    """with _Medida("generar crónica"): ... -> deja en el log cuánto ha tardado."""

    def __init__(self, nombre):
        self.nombre = nombre

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        logger.info("%s: %.1f s", self.nombre, time.perf_counter() - self.t0)
        return False


# ---------------------------------------------------------------- texto (Qwen3.5-4B)

def _cargar_texto():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    def fabrica():
        # Qwen3.5 es image-text-to-text, pero aquí solo le damos texto.
        tok = AutoTokenizer.from_pretrained(MODELO_TEXTO)
        modelo = AutoModelForCausalLM.from_pretrained(MODELO_TEXTO, dtype=_tipo(), device_map="auto")
        return tok, modelo

    return _cargar("texto", fabrica)


def _generar_texto(sistema, usuario, max_tokens):
    import torch

    tok, modelo = _cargar_texto()
    mensajes = [
        {"role": "system", "content": sistema},
        {"role": "user", "content": usuario},
    ]
    try:
        prompt = tok.apply_chat_template(
            mensajes, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:  # plantilla sin soporte de enable_thinking (por ejemplo, SmolLM3)
        prompt = tok.apply_chat_template(mensajes, tokenize=False, add_generation_prompt=True)

    entrada = tok(prompt, return_tensors="pt").to(modelo.device)
    with torch.no_grad():
        salida = modelo.generate(
            **entrada, max_new_tokens=max_tokens, do_sample=True, temperature=0.7, top_p=0.8, top_k=20
        )
    nuevos = salida[0][entrada["input_ids"].shape[1]:]
    texto = tok.decode(nuevos, skip_special_tokens=True)
    texto = re.sub(r"<think>.*?</think>", "", texto, flags=re.DOTALL).strip()  # por si acaso
    logger.info("Texto generado: %d tokens nuevos", len(nuevos))
    return texto


_INSTRUCCION_TONO = {
    "formal": "Escribe como una nota de prensa oficial del ayuntamiento: tono institucional, en tercera persona, "
              "sin emojis ni exclamaciones.",
    "cercano": "Escribe como el boletín del barrio: claro, cercano y amable, como si se lo contaras a los vecinos.",
    "redes sociales": "Escribe una publicación para las redes sociales del ayuntamiento: muy breve, frases cortas, "
                      "algún emoji y termina con un hashtag como #MonzalbarbaSeMueve.",
    "motivador": "Escribe para animar a los vecinos a apuntarse y a seguir corriendo: positivo y entusiasta, "
                 "felicita a los primeros y anima también a los que van detrás.",
}


def generar_cronica(datos_reto, max_tokens=200, tono="cercano"):
    """Crónica del reto a partir del dict de datos.resumen_reto(). Las cifras las calcula pandas."""
    ranking = "\n".join(
        f"{r['posicion']}. {r['vecino']}: {r['km']} km en {r['actividades']} salidas, ritmo medio {r['ritmo_medio']}/km"
        for r in datos_reto["ranking"]
    )
    larga = datos_reto["actividad_mas_larga"]
    constante = datos_reto["vecino_mas_constante"]
    sistema = (
        "Eres el cronista del reto 'Monzalbarba se mueve', un reto de running entre vecinos. "
        "Escribes en español. Usa SOLO las cifras que te doy, no te inventes ningún número ni nombre."
    )
    usuario = (
        f"{_INSTRUCCION_TONO.get(tono, _INSTRUCCION_TONO['cercano'])}\n"
        f"Escribe una crónica de máximo {max(60, max_tokens // 2)} palabras.\n\n"
        f"Periodo: del {datos_reto['desde']} al {datos_reto['hasta']}\n"
        f"Vecinos: {datos_reto['n_vecinos']}, actividades: {datos_reto['n_actividades']}\n"
        f"Kilómetros totales: {datos_reto['km_totales']} km en {datos_reto['tiempo_total']} "
        f"(ritmo medio {datos_reto['ritmo_medio']}/km)\n"
        f"Ranking:\n{ranking}\n"
        f"Salida más larga: {larga['vecino']}, {larga['km']} km el {larga['fecha']}\n"
        f"Más constante: {constante['vecino']} con {constante['actividades']} salidas"
    )
    logger.info("Generando crónica (tono=%s, max_tokens=%d)", tono, max_tokens)
    with _Medida("Crónica"):
        return _generar_texto(sistema, usuario, max_tokens)


_TONO_SENTIMIENTO = {
    "positivo": "Está contento: felicítale y anímale a seguir progresando sin pasarse.",
    "negativo": "Lo ha pasado mal: sé comprensivo y prudente, prioriza su salud y la recuperación.",
    "neutro": "Ha sido una salida normal: tono tranquilo y práctico.",
}


def separar_informe(texto):
    """'INFORME: ... RECOMENDACIÓN: ...' -> (informe, recomendación). Tolera mayúsculas, tildes y **negritas**."""
    limpio = texto.replace("*", "").strip()
    partes = re.split(r"(?im)^\s*recomendaci[oó]n\s*:\s*", limpio, maxsplit=1)
    informe = re.sub(r"(?i)^\s*informe\s*:\s*", "", partes[0]).strip()
    recomendacion = partes[1].strip() if len(partes) > 1 else ""
    return informe, recomendacion


def generar_informe(datos_actividad, sentimiento, max_tokens=150, nota=""):
    """Informe de una carrera + recomendación que responde a lo que ha escrito el corredor.

    Usa datos.resumen_actividad() (cifras de pandas), la nota del corredor y su sentimiento.
    Una sola llamada a Qwen que devuelve las dos partes -> (informe, recomendación).
    """
    d = datos_actividad
    splits = "; ".join(f"km {s['km']}: {s['ritmo']}/km, {s['fc']} ppm" for s in d["splits"])
    sistema = (
        "Eres un entrenador de running amable. Escribes en español, en segunda persona, "
        "con frases cortas. Usa SOLO las cifras que te doy, no te inventes ninguna. "
        "No eres médico: si el corredor menciona dolor o molestias, recomienda parar y consultar a un profesional."
    )
    usuario = (
        f"El corredor ha escrito esta nota sobre la carrera: \"{(nota or '').strip()}\"\n"
        f"Sentimiento de la nota: {sentimiento}. {_TONO_SENTIMIENTO.get(sentimiento, '')}\n\n"
        f"Responde EXACTAMENTE con este formato, sin nada más:\n"
        f"INFORME: resumen de la carrera en máximo {max(40, max_tokens // 2)} palabras.\n"
        f"RECOMENDACIÓN: un consejo concreto (máximo 50 palabras) que responda a lo que dice la nota "
        f"(un dolor, el cansancio, un objetivo de ritmo o distancia...) y a los datos de la carrera.\n\n"
        f"Distancia: {d['km']} km en {d['tiempo']} (ritmo medio {d['ritmo_medio']}/km, mejor {d['mejor_ritmo']}/km)\n"
        f"Pulsaciones: media {d['fc_media']}, máxima {d['fc_max']}\n"
        f"Desnivel: +{d['desnivel_pos']} m / -{d['desnivel_neg']} m, cadencia {d['cadencia_media']}, {d['temperatura']} °C\n"
        f"Tipo de ritmo: {d['tipo_ritmo']} (diferencia entre mitades: {d['diferencia_ritmo_s']} s/km)\n"
        f"Km más rápido: {d['km_mas_rapido']}, km más lento: {d['km_mas_lento']}\n"
        f"Parciales: {splits}"
    )
    logger.info("Generando informe y recomendación (sentimiento=%s, max_tokens=%d)", sentimiento, max_tokens)
    with _Medida("Informe"):
        texto = _generar_texto(sistema, usuario, max_tokens + 100)  # +100: margen para la recomendación
    informe, recomendacion = separar_informe(texto)
    if not recomendacion:
        logger.warning("El modelo no ha separado la recomendación; se muestra todo como informe")
    return informe, recomendacion


# ---------------------------------------------------------------- traducción

def _cargar_opus():
    from transformers import MarianMTModel, MarianTokenizer

    def fabrica():
        tok = MarianTokenizer.from_pretrained(MODELO_TRAD_OPUS)
        modelo = MarianMTModel.from_pretrained(MODELO_TRAD_OPUS).to(_dispositivo())
        return tok, modelo

    return _cargar("opus", fabrica)


def _cargar_hymt():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    def fabrica():
        tok = AutoTokenizer.from_pretrained(MODELO_TRAD_HYMT)
        modelo = AutoModelForCausalLM.from_pretrained(MODELO_TRAD_HYMT, dtype=_tipo(), device_map="auto")
        return tok, modelo

    return _cargar("hymt", fabrica)


def _traducir_opus(texto):
    import torch

    tok, modelo = _cargar_opus()
    # Marian traduce mejor por frases que un texto largo de golpe.
    frases = [f.strip() for f in re.split(r"(?<=[.!?])\s+|\n+", texto) if f.strip()]
    entrada = tok(frases, return_tensors="pt", padding=True, truncation=True, max_length=256).to(modelo.device)
    with torch.no_grad():
        salida = modelo.generate(**entrada, max_new_tokens=256, num_beams=4)
    return " ".join(tok.batch_decode(salida, skip_special_tokens=True))


def _traducir_hymt(texto):
    import torch

    tok, modelo = _cargar_hymt()
    mensajes = [{
        "role": "user",
        "content": f"Translate the following segment into English, without additional explanation.\n\n{texto}",
    }]
    ids = tok.apply_chat_template(
        mensajes, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(modelo.device)
    with torch.no_grad():
        salida = modelo.generate(
            **ids, max_new_tokens=512, do_sample=True,
            top_k=20, top_p=0.6, repetition_penalty=1.05, temperature=0.7,
        )
    return tok.decode(salida[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def traducir(texto, modelo="opus"):
    """Español -> inglés. modelo: "opus" (Helsinki-NLP) | "hymt" (HY-MT1.5-1.8B)."""
    if modelo not in ("opus", "hymt"):
        raise ValueError(f"Modelo de traducción desconocido: {modelo!r}")
    logger.info("Traduciendo con %s (%d caracteres)", modelo, len(texto))
    with _Medida(f"Traducción ({modelo})"):
        return _traducir_opus(texto) if modelo == "opus" else _traducir_hymt(texto)


# ---------------------------------------------------------------- imagen (FLUX.2 klein)

def _cargar_imagen():
    def fabrica():
        import torch
        from diffusers import Flux2KleinPipeline

        pipe = Flux2KleinPipeline.from_pretrained(MODELO_IMAGEN, torch_dtype=torch.bfloat16)
        pipe.enable_model_cpu_offload()  # ~13 GB en VRAM si se deja entero: con offload cabe en 12 GB
        return pipe

    return _cargar("imagen", fabrica)


def generar_cartel(prompt_en, estilo="cartel deportivo", datos_reto=None):
    """Cartel a partir del texto en inglés -> PIL.Image.

    FLUX hace solo la ilustración, sin texto (los modelos de imagen escriben mal las palabras).
    Si se pasan los datos del reto, cartel.componer() pone encima el título, el podio y los totales.
    """
    import torch

    import cartel

    pipe = _cargar_imagen()
    prompt = cartel.prompt_fondo(prompt_en, estilo)
    logger.info("Generando cartel (estilo=%s): %s", estilo, prompt)
    generador = torch.Generator(device="cpu").manual_seed(42)
    with _Medida("Cartel"):
        # FLUX.2 klein está destilado: pocos pasos y sin guidance
        imagen = pipe(
            prompt=prompt, height=768, width=768, num_inference_steps=4, guidance_scale=1.0,
            generator=generador,
        ).images[0]
    return cartel.componer(imagen, datos_reto) if datos_reto else imagen


# ---------------------------------------------------------------- sentimiento

def _cargar_sentimiento():
    def fabrica():
        from transformers import pipeline
        return pipeline("text-classification", model=MODELO_SENTIMIENTO, top_k=None, device=_dispositivo())

    return _cargar("sentimiento", fabrica)


def analizar_sentimiento(nota):
    """Nota del corredor -> (etiqueta "positivo"|"negativo"|"neutro", dict etiqueta->probabilidad)."""
    clf = _cargar_sentimiento()
    with _Medida("Sentimiento"):
        resultado = clf(nota)
    if resultado and isinstance(resultado[0], list):  # según la versión viene anidado
        resultado = resultado[0]
    probs = {_ETIQUETAS_SENTIMIENTO.get(r["label"], r["label"]): float(r["score"]) for r in resultado}
    etiqueta = max(probs, key=probs.get)
    logger.info("Sentimiento: %s (%.0f%%)", etiqueta, probs[etiqueta] * 100)
    return etiqueta, probs


# ---------------------------------------------------------------- voz (Kokoro)

def _cargar_voz():
    def fabrica():
        from kokoro import KPipeline
        return KPipeline(lang_code="e", repo_id=MODELO_VOZ)

    return _cargar("voz", fabrica)


def texto_a_voz(texto, voz=VOZ_POR_DEFECTO):
    """-> (sampling_rate, np.ndarray), formato que espera gr.Audio."""
    import numpy as np

    pipe = _cargar_voz()
    logger.info("Sintetizando voz (%s, %d caracteres)", voz, len(texto))
    with _Medida("Voz"):
        trozos = [np.asarray(audio, dtype=np.float32) for _, _, audio in pipe(texto, voice=voz)]
    if not trozos:
        raise RuntimeError("Kokoro no ha devuelto audio")
    return SAMPLE_RATE_KOKORO, np.concatenate(trozos)
