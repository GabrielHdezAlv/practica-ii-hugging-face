# Monzalbarba se mueve 🏃

**Demo de IA con Gradio y modelos abiertos de Hugging Face sobre datos de relojes deportivos (COROS).**

Un ayuntamiento pequeño quiere probar la IA sin pagar licencias de AWS o Azure. Con los CSV que exportan los relojes de los vecinos, la app monta un reto de running: calcula el ranking, escribe la crónica del boletín, la traduce al inglés y genera el cartel. Además, cada vecino recibe un informe de su carrera con una recomendación que puede escuchar.

Todo funciona en local, en un PC con una RTX 5070 de 12 GB, con cinco modelos de Hugging Face encadenados.

<p align="center">
  <img src="assets/cartel.png" alt="Cartel generado por la app" width="420">
</p>

Autores: **Gabriel Hernández Álvarez** ([@GabrielHdezAlv](https://github.com/GabrielHdezAlv)) y **Diego De La Rosa Suárez** ([@diegorosasuarez](https://github.com/diegorosasuarez))
Práctica del Curso de Especialización en IA y Big Data (CIFP César Manrique).

## Qué hace

**Pestaña "Reto de los vecinos"**: pandas calcula el ranking y los totales, Qwen escribe la crónica con el tono elegido, se traduce al inglés y se genera el cartel. FLUX.2 pinta solo la ilustración y el título, el podio y las cifras se ponen con Pillow, porque cuando FLUX escribía el texto salían letras inventadas.

![Pestaña Reto de los vecinos](assets/pestana-reto.png)

**Pestaña "Informe de una carrera"**: el vecino sube su carrera y escribe cómo se ha sentido. robertuito clasifica la nota (positiva, negativa o neutra), Qwen escribe un informe con una recomendación adaptada y Kokoro la lee en voz alta.

![Pestaña Informe de una carrera](assets/pestana-informe.png)

### Pipeline

![Diagrama del pipeline](assets/pipeline.png)

Las cifras (kilómetros, ranking, ritmo por kilómetro…) las calcula siempre pandas y se pasan ya hechas en el prompt, para que los modelos no se inventen números.

## Modelos

| Tarea | Modelo | Tamaño |
|---|---|---|
| Generación de texto | `Qwen/Qwen3.5-4B` | 9,3 GB |
| Traducción es→en | `Helsinki-NLP/opus-mt-es-en` (por defecto) y `tencent/HY-MT1.5-1.8B` | 0,3 GB / 4,1 GB |
| Texto a imagen | `black-forest-labs/FLUX.2-klein-4B` (con offload a CPU) | ~16 GB |
| Análisis de sentimiento | `pysentimiento/robertuito-sentiment-analysis` | 0,4 GB |
| Texto a voz | `hexgrad/Kokoro-82M` (voces en español) | 0,3 GB |

No caben todos a la vez en 12 GB de VRAM, así que solo hay un modelo grande cargado en cada momento: antes de cargar el siguiente se libera el anterior.

## Lo que aprendimos

- **Lo difícil no es elegir los modelos, sino encajarlos**: adaptar la salida de cada uno, gestionar la memoria de la GPU y decidir qué hace la IA y qué es mejor hacer con código normal (las cifras, el texto del cartel).
- **El modelo más pequeño fue el que más nos sorprendió**: robertuito detectó la ironía de *"Genial, otra vez me ha dolido la rodilla"* como negativa.
- **Más natural no es más fiable**: HY-MT traduce mucho más natural que opus-mt, pero en un párrafo largo cambió el significado de una cifra sin que se notara. Para un texto oficial preferimos opus-mt por defecto: es 6-7 veces más rápido y no altera los datos.
- **Cada ajuste tiene un coste**: los filtros contra repeticiones arreglaron los bucles de Qwen, pero empeoraron su precisión con las cifras.

Las mediciones de tiempo (4 llamadas por modelo, sin contar la carga) están en `medir_tiempos.py`.

## Estructura

```
app.py              # Interfaz Gradio (pestañas y eventos)
datos.py            # Lectura de los CSV de COROS y cálculos con pandas
modelos.py          # Carga y llamadas a cada modelo de Hugging Face
cartel.py           # Composición del cartel con Pillow sobre el fondo de FLUX.2
simulacion.py       # Modelos de mentira para probar la interfaz sin GPU
registro.py         # Logs
medir_tiempos.py    # Benchmark de tiempos por modelo
data/               # CSV sintéticos en formato COROS (uno por actividad)
```

Los CSV de `data/` son **sintéticos**: imitan una exportación real de COROS (una fila por km y una fila final con el total) para poder probar la app sin datos personales. Desde la app también se pueden subir CSV propios.

## Cómo ejecutar

Requisitos: Python 3.11 o 3.12, git y una GPU NVIDIA con el driver actualizado.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python app.py                    # http://127.0.0.1:7860
```

Sin GPU, para probar solo la interfaz:

```bash
MODO_SIMULACION=1 python app.py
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

## Próximos pasos

- Ajustar los parámetros de generación de Qwen para que no pierda precisión con las cifras.
- Que el vecino pueda dictar la nota por voz.
- Publicar la demo en Hugging Face Spaces.
