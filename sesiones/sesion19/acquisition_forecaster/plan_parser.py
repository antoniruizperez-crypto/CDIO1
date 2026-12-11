# -*- coding: utf-8 -*-
"""
plan_parser.py — ¿Qué adquisiciones tiene planificadas ESA en los próximos días?

lee los planes de adquisición de Sentinel-2 que publica ESA en formato KML
(https://sentinels.copernicus.eu → Sentinel-2 → Acquisition Plans; un KML
por satélite y periodo) y devuelve los segmentos de adquisición cuyo
polígono contiene el punto del proyecto en la fecha indicada:

  capture_start | capture_end | polygon | satellite | acquisition_type

nota del enunciado: el plan publicado de S2B no mostraba sus adquisiciones
futuras (fallo en la web de Copernicus); en ese caso la tabla sale vacía y
hay que recurrir a los TLE (pass_forecaster) y al histórico

Uso:
  python -m acquisition_forecaster.plan_parser --project eetac_27_11_26
  python -m acquisition_forecaster.plan_parser --project eetac_27_11_25 --kml ruta/al/plan.kml
"""

from __future__ import annotations

import argparse
import os
import re
import xml.etree.ElementTree as ET

import pandas as pd

from .config import cargar_proyecto, carpeta_salida, ruta_relativa

COLUMNAS = ["capture_start", "capture_end", "polygon", "satellite", "acquisition_type"]


def _sin_ns(tag: str) -> str:
    return tag.split("}", 1)[-1]


def _hijos(elem, nombre):
    return [e for e in elem.iter() if _sin_ns(e.tag) == nombre]


def satelite_de_nombre(ruta: str) -> str | None:
    m = re.search(r"S2([ABC])", os.path.basename(ruta).upper())
    return f"S2{m.group(1)}" if m else None


def leer_kml(ruta: str, satelite: str | None = None) -> pd.DataFrame:
    """convierte un KML de plan de adquisición en un DataFrame

    se leen todos los pares <Data name="..."><value>...</value></Data> del
    <ExtendedData> de cada <Placemark>, y el polígono (lon, lat)"""
    from shapely.geometry import Polygon

    satelite = satelite or satelite_de_nombre(ruta)
    arbol = ET.parse(ruta)
    filas = []
    for pm in _hijos(arbol.getroot(), "Placemark"):
        datos = {}
        for d in _hijos(pm, "Data"):
            valor = _hijos(d, "value")
            texto = valor[0].text if valor else d.text  # <value/> vacío -> None
            datos[d.attrib.get("name", "")] = (texto or "").strip()
        inicio = datos.get("ObservationTimeStart")
        fin = datos.get("ObservationTimeStop")
        if not inicio:  # alternativa: <TimeSpan><begin>/<end>
            b, e = _hijos(pm, "begin"), _hijos(pm, "end")
            inicio = b[0].text if b else None
            fin = e[0].text if e else None
        coords = _hijos(pm, "coordinates")
        if not inicio or not coords:
            continue
        pts = []
        for trozo in coords[0].text.split():
            partes = trozo.split(",")
            pts.append((float(partes[0]), float(partes[1])))
        if len(pts) < 3:
            continue
        tipo = " ".join(v for v in (datos.get("Mode"), datos.get("Timeliness")) if v)
        filas.append({
            "capture_start": pd.Timestamp(inicio.replace("Z", "")),
            "capture_end": pd.Timestamp(fin.replace("Z", "")) if fin else pd.NaT,
            "polygon": Polygon(pts),
            "satellite": datos.get("Satellite") or satelite,
            "acquisition_type": tipo,
        })
    return pd.DataFrame(filas, columns=COLUMNAS)


def filtrar(planes: pd.DataFrame, lat: float, lon: float, fecha: str | None) -> pd.DataFrame:
    """segmentos que contienen el punto (y, opcionalmente, en esa fecha UTC)"""
    from shapely.geometry import Point

    if planes.empty:
        return planes
    p = Point(lon, lat)
    sel = planes[planes["polygon"].apply(lambda g: g.contains(p))]
    if fecha:
        sel = sel[sel["capture_start"].dt.strftime("%Y-%m-%d") == fecha]
    return sel.sort_values("capture_start")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--kml", nargs="*", help="KML de planes (por defecto, los del proyecto)")
    ap.add_argument("--todas-las-fechas", action="store_true")
    a = ap.parse_args(argv)
    cfg = cargar_proyecto(a.project)
    rutas = a.kml or [ruta_relativa(r) for r in cfg.get("planes_kml", [])]
    tablas = []
    for r in rutas:
        if not os.path.exists(r):
            print(f"AVISO: no existe {r}; descárgalo de la web de planes de adquisición de ESA")
            continue
        tablas.append(leer_kml(r))
    planes = pd.concat(tablas, ignore_index=True) if tablas else pd.DataFrame(columns=COLUMNAS)
    sel = filtrar(planes, cfg["lat"], cfg["lon"], None if a.todas_las_fechas else cfg.get("fecha"))
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 60)
    if sel.empty:
        print("Empty GeoDataFrame")
        print(f"Columns: {COLUMNAS}")
        print("Index: []")
    else:
        print(sel.to_string())
    salida = carpeta_salida(cfg["nombre"])
    sel.assign(polygon=sel["polygon"].astype(str)).to_csv(os.path.join(salida, "plan.csv"), index=False)
    return sel


if __name__ == "__main__":
    main()
