"""Monzalbarba se mueve.

Reto:    csvs -> resumen_reto -> generar_cronica -> traducir -> generar_cartel
Informe: csv + nota -> resumen_actividad + analizar_sentimiento -> generar_informe -> texto_a_voz

Arrancar:   python app.py
Sin modelos (para probar la interfaz):   MODO_SIMULACION=1 python app.py
"""

import logging
import os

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


def _tabla_ranking(resumen):
    filas = [[r["posicion"], r["vecino"], r["km"], r["actividades"], r["ritmo_medio"]] for r in resumen["ranking"]]
    return pd.DataFrame(filas, columns=COLUMNAS_RANKING)


# ---------------------------------------------------------------- flujos
# Son generadores: cada yield actualiza la interfaz, así se ve cada paso según termina.
# Salidas del reto:   crónica, traducción, cartel, ranking, estado, log
# Salidas del informe: informe, sentimiento, audio, estado, log

def flujo_reto(archivos_csv, max_tokens, tono, modelo_traduccion, estilo):
    vacia = pd.DataFrame(columns=COLUMNAS_RANKING)
    with registro.CapturaLog() as log:
        try:
            rutas = _rutas(archivos_csv)
            if not rutas:
                logger.info("Sin ficheros subidos: se usan los de la carpeta '%s'", datos.CARPETA_DATOS)
                rutas = datos.CARPETA_DATOS
            yield "", "", None, vacia, "1/4 Leyendo datos...", log.texto()

            df = datos.cargar_actividades(rutas)
            resumen = datos.resumen_reto(df)
            tabla = _tabla_ranking(resumen)
            yield "", "", None, tabla, "2/4 Escribiendo la crónica...", log.texto()

            cronica = modelos.generar_cronica(resumen, int(max_tokens), tono)
            yield cronica, "", None, tabla, "3/4 Traduciendo al inglés...", log.texto()

            traduccion = modelos.traducir(cronica, modelo_traduccion)
            yield cronica, traduccion, None, tabla, "4/4 Generando el cartel...", log.texto()

            cartel = modelos.generar_cartel(traduccion, estilo)
            logger.info("Reto terminado")
            yield cronica, traduccion, cartel, tabla, "Listo", log.texto()
        except Exception as e:
            logger.exception("Error en el flujo del reto")
            yield "", "", None, vacia, f"Error: {e}", log.texto()


def flujo_informe(archivo_csv, nota, max_tokens, voz):
    with registro.CapturaLog() as log:
        try:
            rutas = _rutas(archivo_csv)
            if not rutas:
                raise ValueError("Sube un CSV de COROS (alias_YYYY-MM-DD.csv)")
            if not nota or not nota.strip():
                raise ValueError("Escribe una nota sobre cómo te has sentido")
            yield "", "", None, "1/4 Leyendo la carrera...", log.texto()

            splits, resumen_csv = datos.leer_actividad(rutas[0])
            actividad = datos.resumen_actividad(splits, resumen_csv)
            yield "", "", None, "2/4 Analizando tu nota...", log.texto()

            etiqueta, _ = modelos.analizar_sentimiento(nota)
            yield "", etiqueta, None, "3/4 Escribiendo el informe...", log.texto()

            informe = modelos.generar_informe(actividad, etiqueta, int(max_tokens))
            yield informe, etiqueta, None, "4/4 Generando el audio...", log.texto()

            audio = modelos.texto_a_voz(informe, voz)
            logger.info("Informe terminado")
            yield informe, etiqueta, audio, "Listo", log.texto()
        except Exception as e:
            logger.exception("Error en el flujo del informe")
            yield "", "", None, f"Error: {e}", log.texto()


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
                        label="CSV de COROS (alias_YYYY-MM-DD.csv). Vacío = carpeta data/",
                        file_count="multiple", file_types=[".csv"],
                    )
                    tokens_reto = gr.Slider(50, 400, value=200, step=10, label="Longitud máxima (tokens)")
                    tono = gr.Radio(modelos.TONOS, value=modelos.TONOS[0], label="Tono de la crónica")
                    traductor = gr.Dropdown(
                        [("Helsinki-NLP opus-mt-es-en", "opus"), ("Tencent HY-MT1.5-1.8B", "hymt")],
                        value="opus", label="Modelo de traducción",
                    )
                    estilo = gr.Dropdown(modelos.ESTILOS_CARTEL, value=modelos.ESTILOS_CARTEL[0], label="Estilo del cartel")
                    boton_reto = gr.Button("Generar crónica y cartel", variant="primary")
                with gr.Column(scale=2):
                    estado_reto = gr.Textbox(label="Estado", interactive=False)
                    ranking = gr.Dataframe(label="Ranking (calculado con pandas)", interactive=False)
                    cronica = gr.Textbox(label="Crónica (español)", lines=6, interactive=False)
                    traduccion = gr.Textbox(label="Traducción (inglés)", lines=6, interactive=False)
                    cartel = gr.Image(label="Cartel", interactive=False)
            log_reto = gr.Textbox(label="Logs", lines=10, max_lines=10, interactive=False)
            boton_reto.click(
                flujo_reto,
                inputs=[archivos, tokens_reto, tono, traductor, estilo],
                outputs=[cronica, traduccion, cartel, ranking, estado_reto, log_reto],
            )

        with gr.Tab("Informe de una carrera"):
            with gr.Row():
                with gr.Column(scale=1):
                    archivo = gr.File(label="CSV de una carrera", file_count="single", file_types=[".csv"])
                    nota = gr.Textbox(label="¿Cómo te has sentido?", lines=3, placeholder="Hoy salí con ganas pero acabé cansado...")
                    tokens_inf = gr.Slider(50, 300, value=150, step=10, label="Longitud máxima (tokens)")
                    voz = gr.Dropdown(modelos.VOCES_KOKORO, value=modelos.VOZ_POR_DEFECTO, label="Voz del audio")
                    boton_inf = gr.Button("Generar informe", variant="primary")
                with gr.Column(scale=2):
                    estado_inf = gr.Textbox(label="Estado", interactive=False)
                    sentimiento = gr.Textbox(label="Sentimiento de tu nota", interactive=False)
                    informe = gr.Textbox(label="Informe", lines=6, interactive=False)
                    audio = gr.Audio(label="Informe en audio", interactive=False)
            log_inf = gr.Textbox(label="Logs", lines=10, max_lines=10, interactive=False)
            boton_inf.click(
                flujo_informe,
                inputs=[archivo, nota, tokens_inf, voz],
                outputs=[informe, sentimiento, audio, estado_inf, log_inf],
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
