# Datos

Un CSV por actividad, exportado desde COROS (vista de splits). Renombrar cada fichero a `alias_YYYY-MM-DD.csv`: el CSV no incluye ni fecha ni nombre, y el nombre original es un ID numérico.

Formato: una fila por km (`Split` = 1, 2, 3…, el último suele ser parcial) y una fila final `Summary` con el total de la actividad.

| Columna | Ejemplo | Notas |
|---|---|---|
| Split | 1 / Summary | |
| Time / Moving Time | `00:06:03    ` | hh:mm:ss con espacios al final |
| GetDistance | 1 | km |
| Elevation Gain / Elev Loss | 5 | m |
| Avg Pace / Avg Moving Pace / Best Pace | `00:05:59    ` | min/km, mismo formato que Time |
| Avg Run Cadence / Max Run Cadence | 76 | |
| Avg Stride Length | 118 | cm |
| Avg HR / Max HR | 176 | ppm |
| Avg Temperature | 28 | °C |
| Calories | 423 | kcal |

## Datos de ejemplo

Los 31 CSV de `data/` (8 vecinos, del 2 al 22 de noviembre de 2026; los de `diego_` siguen el perfil de una carrera real suya) son **sintéticos**. Se generaron imitando una exportación real de COROS para poder probar la app sin datos personales. Tienen el mismo formato: cada fichero trae splits por km, un último split parcial y la fila `Summary` con los totales.
