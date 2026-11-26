"""Cartel del reto en dos partes: fondo hecho por la IA (sin texto) + texto y cifras puestos con Pillow.

Los modelos de imagen escriben mal el texto (y peor con nombres como "Monzalbarba"), así que:
  1. prompt_fondo() pide a FLUX solo la ilustración, sin letras.
  2. componer() pone encima el título, el podio y los totales con las cifras reales de pandas.
"""

from PIL import Image, ImageDraw, ImageFont

TITULO = "MONZALBARBA SE MUEVE"

# Estilo de la interfaz -> descripción en inglés para el modelo de imagen
ESTILOS_EN = {
    "cartel deportivo": "dynamic sports poster artwork, bold saturated colours, sense of motion",
    "ilustración plana": "flat vector illustration, simple shapes, soft pastel colours",
    "fotografía": "photorealistic photograph, natural light, shallow depth of field",
    "cómic": "comic book illustration, bold ink outlines, halftone shading",
}

_FUENTES = ["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf", "LiberationSans-Bold.ttf"]
_MEDALLAS = [(212, 175, 55), (192, 192, 192), (205, 127, 50)]  # oro, plata, bronce


def prompt_fondo(texto_en=None, estilo="cartel deportivo"):
    """Prompt para la imagen de fondo: solo la escena y el estilo, sin texto.

    No se le pasa la crónica: con nombres y cifras en el prompt el modelo intenta escribirlos
    en la imagen y salen letras inventadas. `texto_en` se acepta por compatibilidad y no se usa.
    """
    return ", ".join([
        ESTILOS_EN.get(estilo, ESTILOS_EN["cartel deportivo"]),
        "neighbours of all ages running together through a small Spanish village by the Ebro river",
        "empty sky at the top and plain ground at the bottom",
        "no text, no letters, no words, no numbers, no logos, no signs",
    ])


def _fuente(tam):
    for nombre in _FUENTES:
        try:
            return ImageFont.truetype(nombre, tam)
        except OSError:
            continue
    return ImageFont.load_default(size=tam)


def _ajustar(dibujo, texto, ancho_max, tam_max, tam_min=12):
    """Fuente más grande con la que `texto` cabe en `ancho_max` píxeles."""
    tam = tam_max
    while tam > tam_min:
        f = _fuente(tam)
        if dibujo.textlength(texto, font=f) <= ancho_max:
            return f
        tam -= 2
    return _fuente(tam_min)


def _km(x):
    return f"{x:.1f}".replace(".", ",")


def _fecha(iso):
    a, m, d = iso.split("-")
    return f"{int(d)}/{int(m)}/{a}"


def componer(fondo, datos_reto):
    """Fondo (PIL.Image) + título, podio y totales del reto -> PIL.Image RGB."""
    img = fondo.convert("RGBA")
    W, H = img.size
    capa = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(capa)
    margen = int(W * 0.05)

    # Franja superior: título y periodo
    alto_sup = int(H * 0.20)
    d.rectangle([0, 0, W, alto_sup], fill=(15, 35, 30, 200))
    f_tit = _ajustar(d, TITULO, W - 2 * margen, int(H * 0.09))
    d.text((W / 2, alto_sup * 0.42), TITULO, font=f_tit, fill="white", anchor="mm")
    periodo = f"Reto de running · del {_fecha(datos_reto['desde'])} al {_fecha(datos_reto['hasta'])}"
    d.text((W / 2, alto_sup * 0.80), periodo, font=_ajustar(d, periodo, W - 2 * margen, int(H * 0.035)),
           fill=(230, 230, 230), anchor="mm")

    # Franja inferior: podio (3 primeros) y totales
    podio = datos_reto["ranking"][:3]
    alto_fila = int(H * 0.075)
    alto_inf = alto_fila * len(podio) + int(H * 0.10)
    y0 = H - alto_inf
    d.rectangle([0, y0, W, H], fill=(15, 35, 30, 210))
    f_fila = _fuente(int(alto_fila * 0.55))
    radio = int(alto_fila * 0.32)
    for i, r in enumerate(podio):
        yc = y0 + int(H * 0.025) + alto_fila * i + alto_fila / 2
        cx = margen + radio
        d.ellipse([cx - radio, yc - radio, cx + radio, yc + radio], fill=_MEDALLAS[i])
        d.text((cx, yc), str(r["posicion"]), font=_fuente(int(radio * 1.3)), fill=(20, 20, 20), anchor="mm")
        d.text((cx + radio * 2, yc), r["vecino"], font=f_fila, fill="white", anchor="lm")
        d.text((W - margen, yc), f"{_km(r['km'])} km", font=f_fila, fill="white", anchor="rm")
    totales = (f"{datos_reto['n_vecinos']} vecinos · {datos_reto['n_actividades']} carreras · "
               f"{_km(datos_reto['km_totales'])} km")
    d.text((W / 2, H - int(H * 0.04)), totales, font=_ajustar(d, totales, W - 2 * margen, int(H * 0.04)),
           fill=(255, 220, 120), anchor="mm")

    return Image.alpha_composite(img, capa).convert("RGB")
