# -*- coding: utf-8 -*-
"""carga de la configuración de proyectos (carpeta ``projects/``)

cada proyecto es un JSON con, como mínimo, ``lat`` y ``lon`` del punto de
interés, y según el módulo: ``inicio``/``fin`` (análisis histórico),
``fecha`` y ``satelite`` (pases y planes), ``planes_kml``, etc
"""

from __future__ import annotations

import json
import os

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARPETA_PROYECTOS = os.path.join(RAIZ, "projects")
CARPETA_SALIDA = os.path.join(RAIZ, "output")

# números NORAD de los Sentinel-2 (para descargar TLE de CelesTrak)
NORAD = {"S2A": 40697, "S2B": 42063, "S2C": 60989}


def cargar_proyecto(nombre: str) -> dict:
    ruta = nombre if nombre.endswith(".json") else os.path.join(CARPETA_PROYECTOS, f"{nombre}.json")
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"No existe el proyecto '{nombre}' ({ruta})")
    with open(ruta, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["nombre"] = os.path.splitext(os.path.basename(ruta))[0]
    return cfg


def carpeta_salida(nombre: str) -> str:
    c = os.path.join(CARPETA_SALIDA, nombre)
    os.makedirs(c, exist_ok=True)
    return c


def ruta_relativa(ruta: str) -> str:
    """rutas de los JSON relativas a la raíz del código"""
    return ruta if os.path.isabs(ruta) else os.path.join(RAIZ, ruta)
