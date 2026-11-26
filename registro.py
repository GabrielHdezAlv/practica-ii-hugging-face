"""Logs de la app: a consola, a resultados/app.log y a un panel de la interfaz.

Todos los módulos usan loggers hijos de "monzalbarba" (monzalbarba.datos, monzalbarba.modelos,
monzalbarba.app), así que con configurar() una sola vez se ve todo en el mismo formato.
"""

import logging
import sys
from pathlib import Path

NOMBRE = "monzalbarba"
FORMATO = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
FICHERO_LOG = Path("resultados") / "app.log"


def configurar(nivel=logging.INFO, fichero=FICHERO_LOG):
    """Consola + fichero. Se puede llamar varias veces: no duplica los handlers."""
    logger = logging.getLogger(NOMBRE)
    logger.setLevel(nivel)
    if getattr(logger, "_configurado", False):
        return logger

    formato = logging.Formatter(FORMATO, datefmt="%H:%M:%S")
    consola = logging.StreamHandler(sys.stdout)
    consola.setFormatter(formato)
    logger.addHandler(consola)

    if fichero:
        Path(fichero).parent.mkdir(parents=True, exist_ok=True)
        archivo = logging.FileHandler(fichero, encoding="utf-8")
        archivo.setFormatter(formato)
        logger.addHandler(archivo)

    logger.propagate = False
    logger._configurado = True
    return logger


class CapturaLog(logging.Handler):
    """Recoge los mensajes de una ejecución para enseñarlos en la interfaz.

    Uso:
        with CapturaLog() as log:
            ...                     # lo que se loguee aquí queda en log.lineas
            yield ..., log.texto()
    La app limita a 1 ejecución a la vez (la GPU es una sola), así que no se mezclan ejecuciones.
    """

    def __init__(self, nivel=logging.INFO):
        super().__init__(nivel)
        self.lineas = []
        self.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s", datefmt="%H:%M:%S"))

    def emit(self, record):
        self.lineas.append(self.format(record))

    def texto(self):
        return "\n".join(self.lineas)

    def __enter__(self):
        logging.getLogger(NOMBRE).addHandler(self)
        return self

    def __exit__(self, *exc):
        logging.getLogger(NOMBRE).removeHandler(self)
        return False
