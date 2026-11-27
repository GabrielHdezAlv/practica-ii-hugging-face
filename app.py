"""Monzalbarba se mueve.

Reto:    csvs -> resumen_reto -> generar_cronica -> traducir -> generar_cartel
Informe: csv + nota -> resumen_actividad + analizar_sentimiento -> generar_informe -> texto_a_voz

Arrancar:   python app.py
Sin modelos (para probar la interfaz):   MODO_SIMULACION=1 python app.py
"""

import logging
import os
from pathlib import Path

import gradio as gr
import pandas as pd

import datos
import registro

MODO_SIMULACION = os.environ.get("MODO_SIMULACION", "0") == "1"
if MODO_SIMULACION:
    import simulacion as modelos
else:
    import modelos

registro.configurar()
logger = logging.getLogger("monzalbarba.app")

COLUMNAS_RANKING = ["Posición", "Vecino", "Km", "Actividades", "Ritmo medio (min/km)"]


def _rutas(archivos):
    """gr.File devuelve rutas (str) o objetos con .name según la versión: se normaliza."""
    if not archivos:
        return []
    if not isinstance(archivos, list):
        archivos = [archivos]
    return [getattr(a, "name", a) for a in archivos]


def _rutas_reto(archivos):
    """CSV de data/ + los que sube el usuario, para que el ranking incluya a todos los vecinos.

    Si un fichero subido se llama igual que uno de data/, cuenta el subido (no se duplica la carrera).
    """
    subidos = [Path(r) for r in _rutas(archivos)]
    nombres_subidos = {r.name for r in subidos}
    base = [r for r in sorted(Path(datos.CARPETA_DATOS).glob("*.csv")) if r.name not in nombres_subidos]
    logger.info("Ranking con %d CSV de '%s' + %d subido(s)", len(base), datos.CARPETA_DATOS, len(subidos))
    return base + subidos


def _aviso_saltados(saltados):
    """[(nombre, motivo)] -> texto para el cuadro Estado ('' si no se ha saltado nada)."""
    if not saltados:
        return ""
    lineas = "\n".join(f"  · {nombre}: {motivo}" for nombre, motivo in saltados)
    return f"\nNo se han usado {len(saltados)} fichero(s):\n{lineas}"


def _tabla_ranking(resumen):
    filas = [[r["posicion"], r["vecino"], r["km"], r["actividades"], r["ritmo_medio"]] for r in resumen["ranking"]]
    return pd.DataFrame(filas, columns=COLUMNAS_RANKING)


# ---------------------------------------------------------------- flujos
# Son generadores: cada yield actualiza la interfaz, así se ve cada paso según termina.
# Salidas del reto:   crónica, traducción, cartel, ranking, estado
# Salidas del informe: informe, recomendación, sentimiento, audio, estado
# Los logs van a la consola y a resultados/app.log (registro.py), no a la interfaz.

def flujo_reto(archivos_csv, max_tokens, tono, modelo_traduccion, estilo):
    vacia = pd.DataFrame(columns=COLUMNAS_RANKING)
    try:
        rutas = _rutas_reto(archivos_csv)
        yield "", "", None, vacia, "1/4 Leyendo datos..."

        df = datos.cargar_actividades(rutas)
        aviso = _aviso_saltados(df.attrs.get("saltados", []))  # sin el panel de logs, se avisa en Estado
        resumen = datos.resumen_reto(df)
        tabla = _tabla_ranking(resumen)
        yield "", "", None, tabla, "2/4 Escribiendo la crónica..." + aviso

        cronica = modelos.generar_cronica(resumen, int(max_tokens), tono)
        yield cronica, "", None, tabla, "3/4 Traduciendo al inglés..." + aviso

        traduccion = modelos.traducir(cronica, modelo_traduccion)
        yield cronica, traduccion, None, tabla, "4/4 Generando el cartel..." + aviso

        cartel = modelos.generar_cartel(traduccion, estilo, resumen)  # fondo IA + título, podio y totales
        logger.info("Reto terminado")
        yield cronica, traduccion, cartel, tabla, "Listo" + aviso
    except Exception as e:
        logger.exception("Error en el flujo del reto")
        yield "", "", None, vacia, f"Error: {e}"


def flujo_informe(archivo_csv, nota, max_tokens, voz):
    try:
        rutas = _rutas(archivo_csv)
        if not rutas:
            raise ValueError("Sube un CSV de COROS (alias_YYYY-MM-DD.csv)")
        if not nota or not nota.strip():
            raise ValueError("Escribe una nota sobre cómo te has sentido")
        yield "", "", "", None, "1/4 Leyendo la carrera..."

        splits, resumen_csv = datos.leer_actividad(rutas[0])
        actividad = datos.resumen_actividad(splits, resumen_csv)
        yield "", "", "", None, "2/4 Analizando tu nota..."

        etiqueta, _ = modelos.analizar_sentimiento(nota)
        yield "", "", etiqueta, None, "3/4 Escribiendo el informe y la recomendación..."

        # La nota entera va al modelo: la recomendación responde a lo que ha escrito el corredor
        informe, recomendacion = modelos.generar_informe(actividad, etiqueta, int(max_tokens), nota=nota)
        yield informe, recomendacion, etiqueta, None, "4/4 Generando el audio..."

        texto_audio = f"{informe} Mi recomendación: {recomendacion}" if recomendacion else informe
        audio = modelos.texto_a_voz(texto_audio, voz)
        logger.info("Informe terminado")
        yield informe, recomendacion, etiqueta, audio, "Listo"
    except Exception as e:
        logger.exception("Error en el flujo del informe")
        yield "", "", "", None, f"Error: {e}"


def liberar_memoria():
    modelos.descargar_todo()
    return "Memoria liberada"


# ---------------------------------------------------------------- interfaz

def crear_interfaz():
    titulo = "Monzalbarba se mueve" + (" (modo simulación)" if MODO_SIMULACION else "")
    with gr.Blocks(title="Monzalbarba se mueve") as demo:
        gr.Markdown(f"# {titulo}\nReto de running entre vecinos con modelos de Hugging Face.")

        with gr.Tab("Reto de los vecinos"):
            with gr.Row():
                with gr.Column(scale=1):
                    archivos = gr.File(
                        label="Añade tus CSV de COROS (alias_YYYY-MM-DD.csv): se suman a los de los vecinos de data/",
                        file_count="multiple", file_types=[".csv"],
                    )
                    tokens_reto = gr.Slider(50, 400, value=200, step=10, label="Longitud máxima (tokens)")
                    tono = gr.Radio(modelos.TONOS, value="cercano", label="Tono de la crónica")
                    traductor = gr.Dropdown(
                        [("Helsinki-NLP opus-mt-es-en", "opus"), ("Tencent HY-MT1.5-1.8B", "hymt")],
                        value="opus", label="Modelo de traducción",
                    )
                    estilo = gr.Dropdown(modelos.ESTILOS_CARTEL, value=modelos.ESTILOS_CARTEL[0], label="Estilo del cartel")
                    boton_reto = gr.Button("Generar crónica y cartel", variant="primary")
                with gr.Column(scale=2):
                    estado_reto = gr.Textbox(label="Estado", interactive=False, lines=1, max_lines=8)
                    ranking = gr.Dataframe(label="Ranking (calculado con pandas)", interactive=False)
                    cronica = gr.Textbox(label="Crónica (español)", lines=6, interactive=False)
                    traduccion = gr.Textbox(label="Traducción (inglés)", lines=6, interactive=False)
                    cartel = gr.Image(label="Cartel", interactive=False)
            boton_reto.click(
                flujo_reto,
                inputs=[archivos, tokens_reto, tono, traductor, estilo],
                outputs=[cronica, traduccion, cartel, ranking, estado_reto],
            )

        with gr.Tab("Informe de una carrera"):
            with gr.Row():
                with gr.Column(scale=1):
                    archivo = gr.File(label="CSV de una carrera", file_count="single", file_types=[".csv"])
                    nota = gr.Textbox(
                        label="¿Cómo te has sentido? (la recomendación se basa en lo que escribas)", lines=3,
                        placeholder="Ej.: me dolía la rodilla desde el km 3 / quiero bajar de 6 min/km / acabé reventado...",
                    )
                    tokens_inf = gr.Slider(50, 300, value=150, step=10, label="Longitud máxima (tokens)")
                    voz = gr.Dropdown(modelos.VOCES_KOKORO, value=modelos.VOZ_POR_DEFECTO, label="Voz del audio")
                    boton_inf = gr.Button("Generar informe", variant="primary")
                with gr.Column(scale=2):
                    estado_inf = gr.Textbox(label="Estado", interactive=False)
                    sentimiento = gr.Textbox(label="Sentimiento de tu nota", interactive=False)
                    informe = gr.Textbox(label="Informe", lines=5, interactive=False)
                    recomendacion = gr.Textbox(label="Recomendación para ti", lines=3, interactive=False)
                    audio = gr.Audio(label="Informe y recomendación en audio", interactive=False)
            boton_inf.click(
                flujo_informe,
                inputs=[archivo, nota, tokens_inf, voz],
                outputs=[informe, recomendacion, sentimiento, audio, estado_inf],
            )

        with gr.Row():
            boton_liberar = gr.Button("Liberar memoria de los modelos", size="sm")
            estado_mem = gr.Textbox(show_label=False, interactive=False, container=False)
            boton_liberar.click(liberar_memoria, outputs=estado_mem)

    demo.queue(default_concurrency_limit=1)  # una sola GPU: un trabajo a la vez
    return demo


if __name__ == "__main__":
    logger.info("Arrancando app (%s)", "simulación" if MODO_SIMULACION else "modelos reales")
    crear_interfaz().launch(server_name="127.0.0.1", server_port=7860)
