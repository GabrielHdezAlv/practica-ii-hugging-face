# Práctica II · Hugging Face — "Monzalbarba se mueve"

Demo en **Gradio** que usa modelos de **Hugging Face** sobre datos de relojes deportivos (COROS) para el servicio de deportes del ayuntamiento de Monzalbarba.

Autores: Gabriel Hernández Álvarez y Diego De La Rosa Suárez (@diegorosasuarez)

## Pestañas de la app

| Pestaña         | Flujo de datos                                                                                                                |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| Reto del pueblo | CSVs de los vecinos → pandas (ranking y totales) → generación de texto (crónica) → traducción es→en → texto a imagen (cartel) |
| Mi informe      | CSV de una carrera + nota del vecino → análisis de sentimiento → generación de texto (informe + consejo) → texto a voz        |

## Modelos

| Tarea                   | Modelo                                        | Alternativa                                      |
| ----------------------- | --------------------------------------------- | ------------------------------------------------ |
| Generación de texto     | `Qwen/Qwen3-1.7B`                             | `HuggingFaceTB/SmolLM3-3B`                       |
| Traducción es→en        | `Helsinki-NLP/opus-mt-es-en`                  | `facebook/nllb-200-distilled-600M` (comparativa) |
| Texto a imagen          | `stabilityai/sd-turbo`                        | `stabilityai/sdxl-turbo`                         |
| Análisis de sentimiento | `pysentimiento/robertuito-sentiment-analysis` | `cardiffnlp/twitter-xlm-roberta-base-sentiment`  |
| Texto a voz             | `facebook/mms-tts-spa`                        | `suno/bark-small`                                |

## Estructura

```
app.py              # Interfaz Gradio (pestañas y eventos)
datos.py            # Carga y cálculos del CSV con pandas
modelos.py          # Carga y llamadas a cada modelo de Hugging Face
medir_tiempos.py    # 4 llamadas por modelo + tiempos para la tabla comparativa
data/               # CSVs de COROS (uno por actividad)
resultados/         # Audios, imágenes y CSV de tiempos generados
```

## Cómo ejecutar

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```
