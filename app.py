"""Monzalbarba se mueve.

Reto:    csvs -> resumen_reto -> generar_cronica -> traducir -> generar_cartel
Informe: csv + nota -> resumen_actividad + analizar_sentimiento -> generar_informe -> texto_a_voz
"""


def flujo_reto(archivos_csv, max_tokens, tono, modelo_traduccion, estilo):
    # TODO
    raise NotImplementedError


def flujo_informe(archivo_csv, nota, max_tokens, voz):
    # TODO
    raise NotImplementedError


# TODO: gr.Blocks con dos tabs + controles:
#   slider tokens, radio tono, estilo cartel
#   dropdown traductor: "opus" | "translategemma"
#   dropdown "Voz del audio": modelos.VOCES_KOKORO
# reto -> gr.File(file_count="multiple"), informe -> gr.File de un solo csv


if __name__ == "__main__":
    pass
