# -*- coding: utf-8 -*-
"""
radiometria_eetac.py — Sesiones 21-22, parte de calibración radiométrica

  1. Descarga vía STAC la L1C (y la L2A) del día de la campaña en la EETAC.
  2. Compara los valores de los píxeles en las láminas oscuras y claras en
     L1C frente a L2A.
  3. Analiza el rango dinámico de las fotos tomadas in situ (JPEG/PNG:
     profundidad de bits, mínimo/máximo permitido y observado, saturación).
  4. Extrae de las fotos el coeficiente de reflectividad de la lámina oscura
     y de la clara (linealizando sRGB; ver supuestos).
  5. Con esos dos puntos ajusta por banda la línea empírica
        reflectancia_suelo = ganancia * TOA(L1C) + offset
     y convierte la L1C (TOA) en una L2A propia (reflectancia de superficie).
  6. Valida la L2A propia frente a la L2A de Copernicus en las láminas y en
     todo el recorte (sesgo, RMSE, correlación)

ubicación de las láminas: CSV con columnas tipo (blanco|negro), lat, lon
(p. ej. el centro de cada lámina medido con GNSS).
Regiones en las fotos: --roi-blanco y --roi-negro "x0,y0,x1,y1" en píxeles
de la foto (si no se dan, se pide un rectángulo con dos clics)

Uso:
  python radiometria_eetac.py --laminas laminas.csv \
      --foto-blanco blanco.jpg --foto-negro negro.jpg \
      --roi-blanco 800,600,1200,900 --roi-negro 700,500,1100,800
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import s2_utils as su
from geometria_eetac import BANDAS, cargar_config, descargar_l2a

# banda de la cámara (R, G, B) que se usa para cada banda de Sentinel-2
# supuesto: el móvil no capta el NIR (filtro IR), así que para 'nir' se usa
# el canal rojo, el más próximo en longitud de onda
CANAL_FOTO = {"blue": 2, "green": 1, "red": 0, "nir": 0}


# fotos in situ
def _abrir_foto(ruta: str):
    """abre JPEG/PNG y también HEIC (fotos de iPhone) si está pillow-heif"""
    from PIL import Image

    if ruta.lower().endswith((".heic", ".heif")):
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except ImportError as e:
            raise SystemExit("Para leer HEIC instala pillow-heif (pip install pillow-heif) "
                             "o exporta la foto a JPEG/PNG") from e
    return Image.open(ruta)


def exposicion_foto(img) -> dict:
    """tiempo de exposición, número f e ISO de la EXIF (si existen)"""
    try:
        sub = img.getexif().get_ifd(0x8769)
        t, n, iso = sub.get(33434), sub.get(33437), sub.get(34855)
        return {"exposicion_s": float(t) if t else None, "f": float(n) if n else None,
                "iso": int(iso) if iso else None}
    except Exception:
        return {"exposicion_s": None, "f": None, "iso": None}


def rango_dinamico(ruta: str) -> dict:
    """formato, bits por canal, valores permitidos y observados de la foto"""
    img = _abrir_foto(ruta)
    arr = np.asarray(img.convert("RGB") if img.mode not in ("RGB", "I;16") else img)
    bits = 16 if arr.dtype == np.uint16 else 8
    maximo = 2 ** bits - 1
    return {"archivo": os.path.basename(ruta), "formato": img.format, "modo": img.mode,
            "bits_por_canal": bits, "min_permitido": 0, "max_permitido": maximo,
            "min_observado": int(arr.min()), "max_observado": int(arr.max()),
            "saturados_%": float(100 * np.mean(arr >= maximo)),
            "negros_%": float(100 * np.mean(arr <= 0)),
            "compresion_con_perdidas": img.format in ("JPEG", "HEIF"),
            **exposicion_foto(img)}


def srgb_a_lineal(v: np.ndarray) -> np.ndarray:
    """deshace la curva gamma sRGB (valores normalizados 0-1)"""
    v = np.asarray(v, dtype=float)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def reflectividad_foto(ruta: str, roi, rho_referencia: float | None = None,
                       valor_referencia: np.ndarray | None = None) -> np.ndarray:
    """coeficiente de reflectividad (R, G, B) de la región ``roi`` de la foto

    supuesto: la cámara se comporta como un radiómetro tras linealizar
    sRGB, de forma que un difusor perfecto (ρ=1) daría el valor máximo. Si
    se conoce la reflectancia de una referencia (``rho_referencia``) y su
    valor lineal (``valor_referencia``), se reescala con ella
    """
    arr = np.asarray(_abrir_foto(ruta).convert("RGB")).astype(float)
    arr /= 65535.0 if arr.max() > 255 else 255.0
    x0, y0, x1, y1 = roi
    region = srgb_a_lineal(arr[y0:y1, x0:x1, :3])
    lineal = region.reshape(-1, 3).mean(axis=0)
    if rho_referencia is not None and valor_referencia is not None:
        return lineal * rho_referencia / valor_referencia
    return lineal


def pedir_roi(ruta: str, titulo: str):
    import matplotlib.pyplot as plt
    plt.imshow(_abrir_foto(ruta))
    plt.title(titulo + ": clic en dos esquinas opuestas")
    (xa, ya), (xb, yb) = plt.ginput(2, timeout=0)
    plt.close()
    return int(min(xa, xb)), int(min(ya, yb)), int(max(xa, xb)), int(max(ya, yb))


# satélite
def valor_lamina(rec: su.Recorte, lat: float, lon: float, radio_px: int = 0) -> float:
    x, y = su.lonlat_a_crs(lon, lat, rec.crs)
    f, c = rec.mapa_a_pixel(x, y)
    f, c = int(round(f)), int(round(c))
    return float(np.nanmean(rec.datos[max(f - radio_px, 0):f + radio_px + 1,
                                      max(c - radio_px, 0):c + radio_px + 1]))


def comparar(a: np.ndarray, b: np.ndarray) -> dict:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 2:
        return {"sesgo": np.nan, "rmse": np.nan, "r": np.nan}
    d = a[m] - b[m]
    return {"sesgo": float(d.mean()), "rmse": float(np.sqrt((d ** 2).mean())),
            "r": float(np.corrcoef(a[m], b[m])[0, 1])}


def calibrar(l1c: dict, l2a: dict, laminas: pd.DataFrame, rho: dict):
    """ajusta y aplica la línea empírica por banda

    rho: {'blanco': array RGB, 'negro': array RGB} de las fotos.
    Devuelve (dict banda -> Recorte L2A propia, DataFrame de resultados)"""
    filas, propias = [], {}
    for b in BANDAS:
        toa, suelo, fila = [], [], {"banda": b}
        for tipo in ("negro", "blanco"):
            s = laminas[laminas.tipo == tipo].iloc[0]
            v1 = valor_lamina(l1c[b], s.lat, s.lon)
            v2 = valor_lamina(l2a[b], s.lat, s.lon)
            r = float(rho[tipo][CANAL_FOTO[b]])
            fila.update({f"{tipo}_L1C": v1, f"{tipo}_L2A": v2, f"{tipo}_foto": r})
            toa.append(v1)
            suelo.append(r)
        g, o = su.recta_empirica(toa, suelo)
        propia = su.Recorte(g * l1c[b].datos + o, l1c[b].transform, l1c[b].crs)
        propias[b] = propia
        fila.update({"ganancia": g, "offset": o})
        fila.update({f"L1C_vs_L2A_{k}": v for k, v in comparar(l1c[b].datos, l2a[b].datos).items()})
        fila.update({f"propia_vs_L2A_{k}": v for k, v in comparar(propia.datos, l2a[b].datos).items()})
        filas.append(fila)
    return propias, pd.DataFrame(filas)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="campana.json")
    ap.add_argument("--laminas", required=True, help="CSV tipo,lat,lon")
    ap.add_argument("--foto-blanco", required=True)
    ap.add_argument("--foto-negro", required=True)
    ap.add_argument("--roi-blanco")
    ap.add_argument("--roi-negro")
    ap.add_argument("--rho-blanco", type=float,
                    help="reflectancia conocida de la lámina clara (reescala ambas)")
    ap.add_argument("--salida", default="resultados_radiometria")
    a = ap.parse_args(argv)
    cfg = cargar_config(a.config)
    os.makedirs(a.salida, exist_ok=True)

    # fotos
    dinamico = pd.DataFrame([rango_dinamico(a.foto_blanco), rango_dinamico(a.foto_negro)])
    dinamico.to_csv(os.path.join(a.salida, "rango_dinamico_fotos.csv"), index=False)
    print(dinamico.to_string(index=False))
    roi_b = tuple(map(int, a.roi_blanco.split(","))) if a.roi_blanco else pedir_roi(a.foto_blanco, "Lámina clara")
    roi_n = tuple(map(int, a.roi_negro.split(","))) if a.roi_negro else pedir_roi(a.foto_negro, "Lámina oscura")
    rho_b = reflectividad_foto(a.foto_blanco, roi_b)
    rho_n = reflectividad_foto(a.foto_negro, roi_n)
    if a.rho_blanco:  # reescalado con la reflectancia conocida de la clara
        escala = a.rho_blanco / rho_b
        rho_b, rho_n = rho_b * escala, rho_n * escala
    print(f"Reflectividad (R,G,B) clara: {np.round(rho_b, 3)}  oscura: {np.round(rho_n, 3)}")

    # satélite
    _, l2a = descargar_l2a(cfg, a.salida, "L2A")
    _, l1c = descargar_l2a(cfg, a.salida, "L1C")
    laminas = pd.read_csv(a.laminas)
    propias, tabla = calibrar(l1c, l2a, laminas, {"blanco": rho_b, "negro": rho_n})
    for b, r in propias.items():
        su.guardar_geotiff(os.path.join(a.salida, f"L2A_propia_{b}.tif"), r)
    tabla.to_csv(os.path.join(a.salida, "calibracion_radiometrica.csv"), index=False)
    with open(os.path.join(a.salida, "coeficientes.json"), "w", encoding="utf-8") as f:
        json.dump({r.banda: {"ganancia": r.ganancia, "offset": r.offset} for r in tabla.itertuples()},
                  f, indent=2)
    print(tabla.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
