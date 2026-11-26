"""Wrappers de los modelos de HF. Cargar bajo demanda y reutilizar la instancia."""

# No caben todos a la vez en 12 GB: carga bajo demanda y liberar VRAM antes de cambiar
# (del + gc.collect() + torch.cuda.empty_cache()).

MODELO_TEXTO = "Qwen/Qwen3.5-4B"  # alt: HuggingFaceTB/SmolLM3-3B
MODELO_TRAD_OPUS = "Helsinki-NLP/opus-mt-es-en"
MODELO_TRAD_HYMT = "tencent/HY-MT1.5-1.8B"
MODELO_IMAGEN = "black-forest-labs/FLUX.2-klein-4B"  # alt: stabilityai/sd-turbo
MODELO_SENTIMIENTO = "pysentimiento/robertuito-sentiment-analysis"
MODELO_VOZ = "hexgrad/Kokoro-82M"  # alt: ResembleAI/chatterbox

VOCES_KOKORO = ["ef_dora", "em_alex", "em_santa"]  # español, lang_code="e"
VOZ_POR_DEFECTO = VOCES_KOKORO[0]


# MODELO_TEXTO: image-text-to-text, usado solo con texto. enable_thinking=False
def generar_cronica(datos_reto, max_tokens=200, tono="boletín"):
    # TODO: las cifras van en el prompt, que no se las invente
    raise NotImplementedError


def generar_informe(datos_actividad, sentimiento, max_tokens=150):
    # TODO
    raise NotImplementedError


# modelo: "opus" | "hymt"
def traducir(texto, modelo="opus"):
    # TODO: opus -> MarianMTModel/MarianTokenizer (no hay pipeline "translation" en transformers v5)
    # TODO: hymt -> AutoModelForCausalLM + AutoTokenizer con chat template (sin system prompt), es->en:
    #   "Translate the following segment into English, without additional explanation.\n\n{texto}"
    raise NotImplementedError


# MODELO_IMAGEN: Flux2KleinPipeline. ~13 GB VRAM -> enable_model_cpu_offload() o variante FP8
def generar_cartel(prompt_en, estilo="cartel deportivo"):
    # TODO
    raise NotImplementedError


# MODELO_SENTIMIENTO -> POS | NEG | NEU
def analizar_sentimiento(nota):
    # TODO
    raise NotImplementedError


# MODELO_VOZ: paquete `kokoro` (KPipeline), salida a 24 kHz
def texto_a_voz(texto, voz=VOZ_POR_DEFECTO):
    """-> (sampling_rate, np.ndarray), formato que espera gr.Audio."""
    # TODO
    raise NotImplementedError
