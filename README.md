# Práctica II · Hugging Face — "Monzalbarba se mueve"

Demo en **Gradio** que usa modelos de **Hugging Face** sobre datos de relojes deportivos (COROS) para el servicio de deportes del ayuntamiento de Monzalbarba.

Autores: Gabriel Hernández Álvarez y Diego De La Rosa Suárez (@diegorosasuarez)

## Pestañas de la app

| Pestaña         | Flujo de datos                                                                                                                |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| Reto del pueblo | CSVs de los vecinos → pandas (ranking y totales) → generación de texto (crónica) → traducción es→en → texto a imagen (cartel) |
| Mi informe      | CSV de una carrera + nota del vecino → análisis de sentimiento → generación de texto (informe + consejo) → texto a voz        |

## Modelos

| Tarea                   | Modelo                                        | Alternativa                                     |
| ----------------------- | --------------------------------------------- | ----------------------------------------------- |
| Generación de texto     | `Qwen/Qwen3.5-4B` (solo texto, sin thinking)  | `HuggingFaceTB/SmolLM3-3B`                      |
| Traducción es→en        | `Helsinki-NLP/opus-mt-es-en`                  | `tencent/HY-MT1.5-1.8B` (comparativa)           |
| Texto a imagen          | `black-forest-labs/FLUX.2-klein-4B`           | `stabilityai/sd-turbo` (ligera)                 |
| Análisis de sentimiento | `pysentimiento/robertuito-sentiment-analysis` | `cardiffnlp/twitter-xlm-roberta-base-sentiment` |
| Texto a voz             | `hexgrad/Kokoro-82M` (voces en español)       | `ResembleAI/chatterbox`                         |

Pensado para una RTX 5070 (12 GB): los modelos no caben a la vez, se cargan bajo demanda. FLUX.2 klein pide ~13 GB (CPU offload o variante FP8).

## Estructura

```
app.py              # Interfaz Gradio (pestañas y eventos)
datos.py            # Carga y cálculos del CSV con pandas
modelos.py          # Carga y llamadas a cada modelo de Hugging Face
medir_tiempos.py    # 4 llamadas por modelo + tiempos para la tabla comparativa
data/               # 26 CSV sintéticos de 7 vecinos (formato COROS, uno por actividad)
resultados/         # Audios, imágenes y CSV de tiempos generados
```

## Cómo ejecutar

Requisitos: Python 3.11 o 3.12, git y driver NVIDIA actualizado.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # debe imprimir True
python app.py
```

Opcional, descargar antes todos los modelos:

```bash
hf download Qwen/Qwen3.5-4B
hf download tencent/HY-MT1.5-1.8B
hf download Helsinki-NLP/opus-mt-es-en
hf download black-forest-labs/FLUX.2-klein-4B --exclude "flux-2-klein-4b.safetensors"
hf download pysentimiento/robertuito-sentiment-analysis
hf download hexgrad/Kokoro-82M
```
