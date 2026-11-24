"""Wrappers de los modelos de HF. Cargar cada modelo una única vez."""


# Qwen/Qwen3-1.7B -- enable_thinking=False
def generar_cronica(datos_reto, max_tokens=200, tono="boletín"):
    # TODO: las cifras van en el prompt, que no se las invente
    raise NotImplementedError


def generar_informe(datos_actividad, sentimiento, max_tokens=150):
    # TODO
    raise NotImplementedError


# opus-mt-es-en / nllb-200-distilled-600M
def traducir(texto, modelo="opus"):
    # TODO: nllb necesita src_lang/tgt_lang (spa_Latn -> eng_Latn)
    raise NotImplementedError


# stabilityai/sd-turbo
def generar_cartel(prompt_en, estilo="cartel deportivo"):
    # TODO
    raise NotImplementedError


# pysentimiento/robertuito-sentiment-analysis -> POS | NEG | NEU
def analizar_sentimiento(nota):
    # TODO
    raise NotImplementedError


# facebook/mms-tts-spa
def texto_a_voz(texto):
    """-> (sampling_rate, np.ndarray), formato que espera gr.Audio."""
    # TODO
    raise NotImplementedError
