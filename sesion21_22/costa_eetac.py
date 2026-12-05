# -*- coding: utf-8 -*-
"""
costa_eetac.py — Sesiones 21-22, parte de aplicación

estima la línea de costa de Castelldefels (misma AOI que en las sesiones
5 a 8: projects/costa_principal/input/polygon.geojson) para la fecha de la
campaña con cuatro variantes:
  a) L2A de Copernicus
  b) L2A de Copernicus corregida en dx, dy (geometria_eetac.py)
  c) L1C con la calibración radiométrica propia (radiometria_eetac.py)
  d) L1C con calibración radiométrica propia y corregida en dx, dy
y las compara cualitativamente (no hay verdad terreno para esa fecha):
  * dibuja las cuatro costas sobre la imagen de satélite (RGB) y sobre un
    mapa (lon/lat; con mapa base si está instalado ``contextily``);
  * calcula la distancia media entre cada par de variantes y la
    "distancia al consenso" (mediana de las otras tres) como ayuda para
    decidir; la decisión final se anota en el README/informe.
También valida la L2A propia frente a la de Copernicus en toda la AOI

Uso (después de geometria_eetac.py y radiometria_eetac.py):
  python costa_eetac.py --correccion resultados_geometria/correccion_geometrica.json \
      --coeficientes resultados_radiometria/coeficientes.json
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import s2_utils as su
from geometria_eetac import BANDAS, cargar_config
from radiometria_eetac import comparar

VARIANTES = {"a": "L2A Copernicus", "b": "L2A + corrección dx,dy",
             "c": "L1C + calibración radiométrica", "d": "L1C + radiometría + dx,dy"}


def leer_aoi(ruta: str):
    from shapely.geometry import shape

    with open(ruta, encoding="utf-8") as f:
        gj = json.load(f)
    geom = gj["features"][0]["geometry"] if gj.get("type") == "FeatureCollection" else gj
    return shape(geom)


def ventana_aoi(aoi, margen_m: float):
    """centro (lat, lon) y medio lado (m) de un cuadrado que cubre la AOI"""
    lon_min, lat_min, lon_max, lat_max = aoi.bounds
    lat_c, lon_c = (lat_min + lat_max) / 2, (lon_min + lon_max) / 2
    crs = su.epsg_utm(lon_c, lat_c)
    x0, y0 = su.lonlat_a_crs(lon_min, lat_min, crs)
    x1, y1 = su.lonlat_a_crs(lon_max, lat_max, crs)
    return lat_c, lon_c, max(x1 - x0, y1 - y0) / 2 + margen_m


def descargar(cfg, nivel, lat, lon, semilado, carpeta):
    it = su.obtener_item(cfg, nivel, lat, lon, semilado)
    out = {}
    for b in BANDAS:
        r = su.leer_recorte(su.href_banda(it, b), lat, lon, semilado)
        out[b] = su.Recorte(su.dn_a_reflectancia(r.datos, it), r.transform, r.crs)
        su.guardar_geotiff(os.path.join(carpeta, f"aoi_{nivel}_{b}.tif"), out[b])
    return out


def estimar_variantes(l2a: dict, l1c: dict, corr: dict, coefs: dict, umbral=None) -> dict:
    """devuelve {letra: array (N, 2) de la costa en el CRS de la imagen}"""
    dx, dy = corr.get("dx", 0.0), corr.get("dy", 0.0)
    t_l2a = l2a["green"].transform
    ndwi_l2a = su.ndwi(l2a["green"].datos, l2a["nir"].datos)
    costas = {
        "a": su.extraer_costa(ndwi_l2a, t_l2a, umbral),
        "b": su.extraer_costa(ndwi_l2a, su.corregir_transform(t_l2a, dx, dy), umbral),
    }
    if l1c is None or coefs is None:  # sin L1C o sin calibración radiométrica: solo a) y b)
        return costas, {}
    propia = {b: su.Recorte(coefs[b]["ganancia"] * l1c[b].datos + coefs[b]["offset"],
                            l1c[b].transform, l1c[b].crs) for b in ("green", "nir")}
    t_l1c = l1c["green"].transform
    ndwi_l1c = su.ndwi(propia["green"].datos, propia["nir"].datos)
    costas["c"] = su.extraer_costa(ndwi_l1c, t_l1c, umbral)
    costas["d"] = su.extraer_costa(ndwi_l1c, su.corregir_transform(t_l1c, dx, dy), umbral)
    return costas, propia


def recortar_a_aoi(costas: dict, aoi, crs, margen_m: float) -> dict:
    """se quedan los puntos dentro de la AOI ampliada con un margen"""
    from shapely.geometry import Point
    from shapely.ops import transform as stransform
    from pyproj import Transformer

    t = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    zona = stransform(t, aoi).buffer(margen_m)
    return {k: np.array([p for p in c if zona.contains(Point(p))]).reshape(-1, 2)
            for k, c in costas.items()}


def matriz_distancias(costas: dict) -> pd.DataFrame:
    """distancia media simétrica (m) entre cada par de costas"""
    letras = list(costas)
    m = pd.DataFrame(index=letras, columns=letras, dtype=float)
    for i in letras:
        for j in letras:
            if len(costas[i]) == 0 or len(costas[j]) == 0:
                continue
            d1 = su.distancias_costa(costas[i], costas[j], limitar_a_referencia=False)
            d2 = su.distancias_costa(costas[j], costas[i], limitar_a_referencia=False)
            m.loc[i, j] = (d1.mean() + d2.mean()) / 2
    return m


def graficar(costas: dict, l2a: dict, crs, carpeta: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colores = {"a": "yellow", "b": "red", "c": "cyan", "d": "magenta"}
    # 1) Sobre la imagen RGB
    rgb = np.dstack([l2a[b].datos for b in ("red", "green", "blue")])
    rgb = np.clip(rgb / np.nanpercentile(rgb, 98), 0, 1)
    h, w = rgb.shape[:2]
    x0, y0 = l2a["red"].transform * (0, 0)
    x1, y1 = l2a["red"].transform * (w, h)
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(np.nan_to_num(rgb), extent=(x0, x1, y1, y0))
    for k, c in costas.items():
        if len(c):
            ax.plot(c[:, 0], c[:, 1], ".", ms=2, color=colores[k], label=f"{k}) {VARIANTES[k]}")
    ax.legend(markerscale=6, fontsize=8)
    ax.set_title("Costa de Castelldefels el día de la campaña — sobre la imagen Sentinel-2")
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta, "costas_sobre_imagen.png"), dpi=150)
    plt.close(fig)
    # 2) Sobre el mapa (lon/lat; mapa base opcional)
    from pyproj import Transformer

    t = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    fig, ax = plt.subplots(figsize=(12, 7))
    for k, c in costas.items():
        if len(c):
            lon, lat = t.transform(c[:, 0], c[:, 1])
            ax.plot(lon, lat, ".", ms=2, color=colores[k], label=f"{k}) {VARIANTES[k]}")
    try:
        import contextily as cx
        cx.add_basemap(ax, crs="EPSG:4326", source=cx.providers.OpenStreetMap.Mapnik)
    except Exception:
        ax.grid(alpha=0.3)
    ax.set_xlabel("Longitud")
    ax.set_ylabel("Latitud")
    ax.legend(markerscale=6, fontsize=8)
    ax.set_title("Costa estimada — mapa")
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta, "costas_sobre_mapa.png"), dpi=150)
    plt.close(fig)


def guardar_costas(costas: dict, crs, carpeta: str) -> None:
    from pyproj import Transformer

    t = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    feats = []
    for k, c in costas.items():
        pd.DataFrame(c, columns=["x", "y"]).to_csv(os.path.join(carpeta, f"costa_{k}.csv"), index=False)
        if len(c):
            lon, lat = t.transform(c[:, 0], c[:, 1])
            feats.append({"type": "Feature", "properties": {"variante": k, "descripcion": VARIANTES[k]},
                          "geometry": {"type": "MultiPoint", "coordinates": list(map(list, zip(lon, lat)))}})
    with open(os.path.join(carpeta, "costas.geojson"), "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="campana.json")
    ap.add_argument("--correccion", default="resultados_geometria/correccion_geometrica.json")
    ap.add_argument("--coeficientes", default="resultados_radiometria/coeficientes.json")
    ap.add_argument("--umbral", type=float, default=None, help="umbral NDWI (Otsu si no se da)")
    ap.add_argument("--salida", default="resultados_costa")
    a = ap.parse_args(argv)
    cfg = cargar_config(a.config)
    os.makedirs(a.salida, exist_ok=True)
    with open(a.correccion, encoding="utf-8") as f:
        corr = json.load(f)
    coefs = None
    if os.path.exists(a.coeficientes):
        with open(a.coeficientes, encoding="utf-8") as f:
            coefs = json.load(f)
    else:
        print(f"Aviso: no existe {a.coeficientes} (falta la calibración radiométrica): solo variantes a) y b)")

    aoi = leer_aoi(cfg["aoi_costa_geojson"])
    margen = cfg.get("margen_aoi_m", 300)
    lat, lon, semilado = ventana_aoi(aoi, margen)
    l2a = descargar(cfg, "L2A", lat, lon, semilado, a.salida)
    l1c = None
    if coefs is not None:
        try:
            l1c = descargar(cfg, "L1C", lat, lon, semilado, a.salida)
        except (SystemExit, Exception) as e:
            print(f"Aviso: no hay L1C ({e}): solo variantes a) y b)")
    costas, propia = estimar_variantes(l2a, l1c, corr, coefs, a.umbral)
    crs = l2a["green"].crs
    costas = recortar_a_aoi(costas, aoi, crs, margen)
    guardar_costas(costas, crs, a.salida)
    graficar(costas, l2a, crs, a.salida)

    m = matriz_distancias(costas)
    m.to_csv(os.path.join(a.salida, "distancias_entre_variantes.csv"))
    consenso = {k: np.nanmedian([m.loc[k, j] for j in m.columns if j != k]) for k in m.index}
    # validación de la L2A propia frente a Copernicus en toda la AOI
    # (L1C y L2A comparten malla de 10 m, así que se comparan píxel a píxel.)
    val = {b: comparar(propia[b].datos, l2a[b].datos)
           if propia[b].datos.shape == l2a[b].datos.shape else None for b in propia}
    with open(os.path.join(a.salida, "resumen.json"), "w", encoding="utf-8") as f:
        json.dump({"distancia_al_consenso_m": consenso, "n_puntos": {k: len(c) for k, c in costas.items()},
                   "validacion_l2a_propia_aoi": val}, f, indent=2, default=float)
    print("Distancia media entre variantes (m):")
    print(m.round(2).to_string())
    print("\nDistancia al consenso (mediana de las demás), menor = más coherente:")
    for k, v in sorted(consenso.items(), key=lambda kv: kv[1]):
        print(f"  {k}) {VARIANTES[k]:35s} {v:6.2f} m  ({len(costas[k])} puntos)")
    if val:
        print("\nL2A propia vs Copernicus en la AOI:", {b: {k: round(v, 4) for k, v in d.items()}
                                                 for b, d in val.items() if d})
    print("\nRevisa costas_sobre_imagen.png y costas_sobre_mapa.png para decidir qué método es mejor.")


if __name__ == "__main__":
    main()
