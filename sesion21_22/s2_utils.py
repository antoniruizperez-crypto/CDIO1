# -*- coding: utf-8 -*-
"""
s2_utils.py — Utilidades comunes para trabajar con imágenes Sentinel-2

este módulo agrupa todo lo que se repite en las sesiones de calibración
(18, 21 y 22):

  * Búsqueda de productos Sentinel-2 L1C / L2A mediante STAC: catálogo de
    Copernicus (stac.dataspace.copernicus.eu, el mismo que usa el profesor en
    bdse-cdio1/programming_basics/stac_catalogs) o Earth Search.
  * Lectura de productos .SAFE.zip ya descargados (carpeta local), para poder
    trabajar sin conexión o con lo que baja ``descarga_copernicus.py``.
  * Lectura de un recorte (ventana) de una banda alrededor de un punto,
    sin descargar la tesela completa (los COG se leen por HTTP).
  * Conversión de números digitales (DN) a reflectancia, teniendo en cuenta
    el desplazamiento (offset) de -1000 introducido en la línea base 04.00.
  * Equivalente a ``bdse-cdio1/utils.py -> show_geotiff()``: mostrar un
    GeoTIFF/array y obtener coordenadas haciendo clic.
  * Detección automática del centro de un objetivo de calibración.
  * Re-calibración geométrica (traslación dx, dy del geo-referenciado).
  * NDWI, umbral de Otsu, extracción de la línea de costa y RMSE frente a
    una costa de referencia.

todas las coordenadas "de mapa" están en el CRS de la imagen (UTM, metros)
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

# catálogos STAC (los mismos dos que en bdse-cdio1/programming_basics/stac_catalogs)
EARTH_SEARCH = "https://earth-search.aws.element84.com/v1"
STAC_COPERNICUS = "https://stac.dataspace.copernicus.eu/v1"
# descarga del producto completo (.SAFE.zip) en CDSE (mismo método que descarga_copernicus.py)
CDSE_TOKEN = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CDSE_ODATA = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CDSE_DESCARGA = "https://download.dataspace.copernicus.eu/odata/v1/Products({id})/$value"
COLECCION_L2A = "sentinel-2-l2a"
COLECCION_L1C = "sentinel-2-l1c"

# nombres comunes de banda -> claves de asset (Earth Search v1 usa nombres
# comunes; se dejan los códigos Bxx como alternativa)
BANDAS = {
    "blue": ("blue", "B02"),
    "green": ("green", "B03"),
    "red": ("red", "B04"),
    "nir": ("nir", "B08"),
}


# recortes georreferenciados
@dataclass
class Recorte:
    """array 2D con su georreferenciación (transform afín de rasterio + CRS)"""

    datos: np.ndarray
    transform: object  # affine.Affine
    crs: object  # rasterio.crs.CRS o cadena "EPSG:xxxx"

    def pixel_a_mapa(self, fila: float, col: float) -> tuple[float, float]:
        """centro del píxel (fila, col) -> coordenadas (x, y) de mapa

        se suma 0.5 para referirse al centro del píxel y no a su esquina.
        Admite valores fraccionarios (precisión sub-píxel)"""
        x, y = self.transform * (col + 0.5, fila + 0.5)
        return float(x), float(y)

    def mapa_a_pixel(self, x: float, y: float) -> tuple[float, float]:
        """coordenadas de mapa -> (fila, col) fraccionarias"""
        col, fila = ~self.transform * (x, y)
        return float(fila - 0.5), float(col - 0.5)

    @property
    def resolucion(self) -> float:
        return float(abs(self.transform.a))


# transformaciones de coordenadas
def lonlat_a_crs(lon: float, lat: float, crs) -> tuple[float, float]:
    """convierte (lon, lat) WGS84 al CRS indicado (normalmente UTM)"""
    from pyproj import Transformer

    t = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, y = t.transform(lon, lat)
    return float(x), float(y)


def crs_a_lonlat(x: float, y: float, crs) -> tuple[float, float]:
    """convierte (x, y) del CRS indicado a (lon, lat) WGS84"""
    from pyproj import Transformer

    t = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon, lat = t.transform(x, y)
    return float(lon), float(lat)


def epsg_utm(lon: float, lat: float) -> str:
    """EPSG de la zona UTM WGS84 que contiene el punto"""
    zona = int((lon + 180) // 6) + 1
    return f"EPSG:{32600 + zona if lat >= 0 else 32700 + zona}"


# STAC
def buscar_items(lat, lon, fecha_ini, fecha_fin, coleccion=COLECCION_L2A,
                 nubes_max=20.0, limite=500, bbox=None):
    """busca productos Sentinel-2 que contengan el punto (lat, lon)

    devuelve la lista de ``pystac.Item`` ordenada por fecha.
    ``fecha_ini`` / ``fecha_fin`` en formato "AAAA-MM-DD".
    Si se pasa ``bbox`` (lon_min, lat_min, lon_max, lat_max) se usa en lugar
    del punto
    """
    from pystac_client import Client

    cliente = Client.open(EARTH_SEARCH)
    args = dict(
        collections=[coleccion],
        datetime=f"{fecha_ini}/{fecha_fin}",
        max_items=limite,
    )
    if bbox is not None:
        args["bbox"] = list(bbox)
    else:
        args["intersects"] = {"type": "Point", "coordinates": [lon, lat]}
    if nubes_max is not None:
        args["query"] = {"eo:cloud_cover": {"lt": nubes_max}}
    items = list(cliente.search(**args).items())
    items.sort(key=lambda it: it.datetime)
    return items


def satelite_de_item(item) -> str:
    """'sentinel-2a' -> 'S2A' (también vale para 2B y 2C)"""
    plataforma = str(item.properties.get("platform", "")).lower()
    if plataforma.startswith("sentinel-2") and len(plataforma) >= 11:
        return "S2" + plataforma[-1].upper()
    return plataforma.upper() or "DESCONOCIDO"


def href_banda(item, banda: str) -> str:
    """URL del COG de la banda pedida ('red', 'green', 'blue', 'nir')"""
    for clave in BANDAS.get(banda, (banda,)):
        if clave in item.assets:
            return item.assets[clave].href
    raise KeyError(f"El producto {item.id} no tiene la banda '{banda}'")


# productos locales (.SAFE.zip) y catálogo STAC de Copernicus
# códigos de banda de los ficheros JP2 dentro del .SAFE
CODIGO_BANDA = {"blue": "B02", "green": "B03", "red": "B04", "nir": "B08"}


class _Asset:
    def __init__(self, href):
        self.href = href


class ItemLocal:
    """imita lo que el código usa de un ``pystac.Item`` para un .SAFE.zip local

    ``assets[banda].href`` apunta al JP2 dentro del zip con la ruta virtual
    de GDAL (/vsizip/), así que ``leer_recorte`` funciona igual que con un COG
    """

    def __init__(self, ruta_zip: str):
        import re
        import zipfile

        self.ruta = ruta_zip
        nombre = os.path.basename(ruta_zip)
        self.id = nombre.replace(".zip", "").replace(".SAFE", "")
        with zipfile.ZipFile(ruta_zip) as z:
            nombres = z.namelist()
            mtd = [n for n in nombres if re.search(r"MTD_MSIL(1C|2A)\.xml$", n)]
            xml = z.read(mtd[0]).decode("utf-8", "replace") if mtd else ""
        m = re.search(r"<PROCESSING_BASELINE>([^<]+)<", xml)
        sat = self.id[:3]  # S2A / S2B / S2C
        self.nivel = "L1C" if "MSIL1C" in self.id else "L2A"
        self.properties = {
            "platform": "sentinel-2" + sat[-1].lower(),
            "s2:processing_baseline": m.group(1) if m else "0",
            # en el .SAFE original el offset de +1000 NO está corregido
            "earthsearch:boa_offset_applied": False,
        }
        fecha = re.search(r"_(\d{8}T\d{6})_", self.id)
        from datetime import datetime, timezone
        self.datetime = (datetime.strptime(fecha.group(1), "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
                         if fecha else None)
        self.assets = {}
        for banda, cod in CODIGO_BANDA.items():
            cand = [n for n in nombres if re.search(rf"_{cod}(_10m)?\.jp2$", n) and "QI_DATA" not in n]
            cand.sort(key=lambda n: ("R10m" not in n, len(n)))  # preferir 10 m
            if cand:
                self.assets[banda] = _Asset(f"/vsizip/{os.path.abspath(ruta_zip)}/{cand[0]}")
        scl = [n for n in nombres if n.endswith("_SCL_20m.jp2")]
        if scl:
            self.assets["scl"] = _Asset(f"/vsizip/{os.path.abspath(ruta_zip)}/{scl[0]}")


def fraccion_valida(item, lat: float, lon: float, semilado_m: float = 300) -> float:
    """fracción de píxeles con datos (DN > 0) en la banda roja alrededor del punto"""
    try:
        r = leer_recorte(href_banda(item, "red"), lat, lon, semilado_m)
    except Exception:
        return 0.0
    return float(np.mean(r.datos > 0)) if r.datos.size else 0.0


def items_locales(carpeta: str, fecha: str, nivel: str = "L2A") -> list:
    """productos .zip de la carpeta del día ``fecha`` (AAAA-MM-DD) y nivel pedido"""
    import glob

    clave = "MSIL1C" if nivel == "L1C" else "MSIL2A"
    dia = fecha.replace("-", "")[:8]
    rutas = [r for r in glob.glob(os.path.join(carpeta, "*.zip"))
             if clave in os.path.basename(r) and f"_{dia}T" in os.path.basename(r)]
    return [ItemLocal(r) for r in sorted(rutas)]


def _credenciales_cdse(ruta_script: str | None = None):
    """usuario y contraseña de CDSE: variables de entorno CDSE_USER/CDSE_PASSWORD
    o, si no existen, las que ya tiene ``descarga_copernicus.py`` (raíz del repositorio)"""
    usuario, clave = os.environ.get("CDSE_USER"), os.environ.get("CDSE_PASSWORD")
    if usuario and clave:
        return usuario, clave
    import importlib.util

    for ruta in [ruta_script, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                           "descarga_copernicus.py")]:
        if ruta and os.path.exists(ruta):
            spec = importlib.util.spec_from_file_location("descarga_copernicus", ruta)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return getattr(mod, "CDSE_USER", None), getattr(mod, "CDSE_PASSWORD", None)
    return None, None


def buscar_items_copernicus(lat, lon, fecha_ini, fecha_fin, nivel="L2A"):
    """búsqueda STAC en el catálogo de Copernicus (sin credenciales)"""
    from pystac_client import Client

    col = "sentinel-2-l1c" if nivel == "L1C" else "sentinel-2-l2a"
    cliente = Client.open(STAC_COPERNICUS)
    items = list(cliente.search(collections=[col],
                                intersects={"type": "Point", "coordinates": [lon, lat]},
                                datetime=f"{fecha_ini}/{fecha_fin}").items())
    items.sort(key=lambda it: it.datetime)
    return items


def descargar_zip_copernicus(item, carpeta: str) -> str:
    """descarga el producto completo (.zip) de un item STAC de Copernicus

    se busca el producto por nombre en el catálogo OData de CDSE y se descarga
    con el token de la cuenta (igual que ``descarga_copernicus.py``)"""
    import requests

    os.makedirs(carpeta, exist_ok=True)
    nombre = item.id if item.id.endswith(".SAFE") else item.id + ".SAFE"
    destino = os.path.join(carpeta, nombre.replace(".SAFE", "") + ".zip")
    if os.path.exists(destino):
        return destino
    r = requests.get(CDSE_ODATA, params={"$filter": f"Name eq '{nombre}'"}, timeout=60)
    r.raise_for_status()
    prods = r.json().get("value", [])
    if not prods:
        raise RuntimeError(f"No se encuentra {nombre} en el catálogo OData de CDSE")
    usuario, clave = _credenciales_cdse()
    if not (usuario and clave):
        raise RuntimeError("Faltan las credenciales de CDSE (CDSE_USER / CDSE_PASSWORD)")
    tok = requests.post(CDSE_TOKEN, data={"client_id": "cdse-public", "grant_type": "password",
                                          "username": usuario, "password": clave}, timeout=60)
    tok.raise_for_status()
    cab = {"Authorization": f"Bearer {tok.json()['access_token']}"}
    print(f"Descargando {nombre} ({prods[0].get('ContentLength', 0) / 1e6:.0f} MB)...")
    with requests.get(CDSE_DESCARGA.format(id=prods[0]["Id"]), headers=cab, stream=True, timeout=120) as d:
        d.raise_for_status()
        with open(destino + ".part", "wb") as f:
            for trozo in d.iter_content(8 * 1024 * 1024):
                f.write(trozo)
    os.replace(destino + ".part", destino)
    return destino


def obtener_item(cfg: dict, nivel: str, lat: float, lon: float, semilado_m: float = 300):
    """producto del día de la campaña que mejor cubre (lat, lon)

    orden:
      1. Zips ya descargados en ``cfg['carpetas_zips']`` (zips_entrada,
         zips_procesados y zips_L1C de la raíz del repositorio).
      2. Búsqueda STAC en el catálogo de Copernicus + descarga del zip a esa carpeta.
      3. Búsqueda STAC en Earth Search (lectura directa de los COG).
    Si hay varios productos (p. ej. S2A en el borde de su franja y S2B
    completo), se elige el que tiene más píxeles con datos alrededor del punto
    """
    # sesion5.py mueve los L2A de zips_entrada a zips_procesados y
    # descarga_copernicus.py guarda los L1C en zips_L1C: se miran las tres
    carpetas = cfg.get("carpetas_zips") or [cfg.get("carpeta_zips", "../Imagenes/zips_entrada")]
    carpeta = carpetas[-1] if nivel == "L1C" else carpetas[0]  # destino de las descargas por STAC
    fecha = cfg["fecha"]
    candidatos = [it for c in carpetas for it in items_locales(c, fecha, nivel)]
    if not candidatos and cfg.get("catalogo_stac", "copernicus") == "copernicus":
        try:
            for it in buscar_items_copernicus(lat, lon, fecha, fecha + "T23:59:59Z", nivel):
                candidatos.append(ItemLocal(descargar_zip_copernicus(it, carpeta)))
        except Exception as e:  # sin red, sin credenciales...
            print(f"Aviso: STAC de Copernicus no disponible ({e}); se prueba Earth Search")
    if not candidatos:
        col = COLECCION_L1C if nivel == "L1C" else COLECCION_L2A
        candidatos = buscar_items(lat, lon, fecha, fecha + "T23:59:59Z", coleccion=col, nubes_max=None)
    if not candidatos:
        raise SystemExit(f"No hay productos {nivel} el {fecha} (ni locales ni por STAC)")
    puntuados = sorted(candidatos, key=lambda it: -fraccion_valida(it, lat, lon, semilado_m))
    elegido = puntuados[0]
    print(f"{nivel}: se usa {elegido.id}")
    return elegido


def leer_recorte(href: str, lat: float, lon: float, semilado_m: float) -> Recorte:
    """lee una ventana cuadrada de lado 2*semilado_m centrada en (lat, lon)

    solo se descargan los bloques del COG necesarios para la ventana
    """
    import rasterio
    from rasterio.windows import from_bounds

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                      AWS_NO_SIGN_REQUEST="YES"):
        with rasterio.open(href) as src:
            x, y = lonlat_a_crs(lon, lat, src.crs)
            ventana = from_bounds(x - semilado_m, y - semilado_m,
                                  x + semilado_m, y + semilado_m,
                                  src.transform).round_offsets().round_lengths()
            datos = src.read(1, window=ventana).astype("float32")
            transform = src.window_transform(ventana)
            return Recorte(datos, transform, src.crs)


def info_asset(href: str) -> dict:
    """tamaño (bytes), tipo de dato y rango de valores de un COG remoto"""
    import rasterio
    import requests

    tam = None
    try:
        r = requests.head(href, timeout=20, allow_redirects=True)
        tam = int(r.headers.get("Content-Length", 0)) or None
    except Exception:  # sin red o sin cabecera: no es crítico
        pass
    with rasterio.open(href) as src:
        # se usa una vista reducida (overview) para no descargar todo
        fac = 8 if src.overviews(1) else 1
        datos = src.read(1, out_shape=(src.height // fac, src.width // fac))
        valid = datos[datos != (src.nodata if src.nodata is not None else -9999)]
        return {
            "bytes": tam,
            "dtype": str(src.dtypes[0]),
            "ancho": src.width,
            "alto": src.height,
            "resolucion_m": abs(src.transform.a),
            "min": float(valid.min()) if valid.size else None,
            "max": float(valid.max()) if valid.size else None,
            "nodata": src.nodata,
        }


# radiometría
def dn_a_reflectancia(dn: np.ndarray, item=None, baseline: float | None = None,
                      offset_aplicado: bool | None = None) -> np.ndarray:
    """convierte DN (uint16) a reflectancia (0-1)

    a partir de la línea base de procesado 04.00 (enero 2022) ESA añade un
    desplazamiento de +1000 a los DN (RADIO_ADD_OFFSET / BOA_ADD_OFFSET),
    de forma que reflectancia = (DN - 1000) / 10000. Earth Search indica en
    ``earthsearch:boa_offset_applied`` si ya lo ha corregido. El valor 0 es
    "sin datos"
    """
    if item is not None:
        if baseline is None:
            try:
                baseline = float(item.properties.get("s2:processing_baseline", 0))
            except (TypeError, ValueError):
                baseline = 0.0
        if offset_aplicado is None:
            offset_aplicado = bool(item.properties.get("earthsearch:boa_offset_applied", False))
    baseline = baseline or 0.0
    dn = dn.astype("float32")
    sin_datos = dn == 0
    offset = 1000.0 if (baseline >= 4.0 and not offset_aplicado) else 0.0
    refl = (dn - offset) / 10000.0
    refl[sin_datos] = np.nan
    return refl


def recta_empirica(valores_sensor, reflectancias_suelo):
    """ajusta reflectancia_suelo = ganancia * valor_sensor + offset

    método de la "línea empírica" (empirical line). Con un único objetivo se
    fuerza el paso por el origen (solo ganancia). Devuelve (ganancia, offset)
    """
    v = np.asarray(valores_sensor, dtype=float)
    r = np.asarray(reflectancias_suelo, dtype=float)
    if v.size == 0:
        raise ValueError("Se necesita al menos un objetivo")
    if v.size == 1:
        return float(r[0] / v[0]), 0.0
    ganancia, offset = np.polyfit(v, r, 1)
    return float(ganancia), float(offset)


# equivalente a show_geotiff(): visualizar y obtener coordenadas con clics
def mostrar_y_clicar(recorte: Recorte, n_puntos: int = 1, titulo: str = "",
                     estirar: bool = True) -> list[tuple[float, float]]:
    """muestra el recorte y devuelve las coordenadas de mapa de los clics

    reproduce el comportamiento de ``bdse-cdio1/utils.py -> show_geotiff()``:
    se hace clic sobre el centro del objetivo y se obtiene (x, y) en el CRS
    de la imagen. Requiere un entorno gráfico (no funciona en modo 'Agg')
    """
    import matplotlib.pyplot as plt

    img = recorte.datos
    if estirar:
        lo, hi = np.nanpercentile(img, [2, 98])
        img = np.clip((img - lo) / (hi - lo + 1e-12), 0, 1)
    h, w = img.shape[:2]
    x0, y0 = recorte.transform * (0, 0)
    x1, y1 = recorte.transform * (w, h)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(img, cmap="gray", extent=(x0, x1, y1, y0))
    ax.set_title(titulo or f"Haz {n_puntos} clic(s) y pulsa Enter")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    puntos = plt.ginput(n_puntos, timeout=0)
    plt.close(fig)
    return [(float(x), float(y)) for x, y in puntos]


# detección automática del centro de un objetivo
def centro_objetivo(recorte: Recorte, modo: str = "contraste", k: float = 4.0,
                    punto_aprox: tuple[float, float] | None = None):
    """estima el centro (x, y) del objetivo de calibración con precisión sub-píxel

    modo:
      * 'brillante': el objetivo es más claro que el entorno.
      * 'oscuro'   : el objetivo es más oscuro que el entorno.
      * 'contraste': cualquier anomalía fuerte respecto a la mediana.
    Se marcan los píxeles cuya desviación respecto a la mediana supera ``k``
    veces la desviación absoluta mediana (MAD), se agrupan en regiones
    conexas y se elige la región más intensa/cercana al punto aproximado.
    El centro es el centroide ponderado por la intensidad de la anomalía.
    Devuelve (x, y) o None si no se encuentra nada
    """
    from scipy import ndimage

    img = np.asarray(recorte.datos, dtype=float)
    med = np.nanmedian(img)
    mad = np.nanmedian(np.abs(img - med)) * 1.4826 + 1e-9
    z = (img - med) / mad
    if modo == "brillante":
        peso = np.where(z > k, z, 0.0)
    elif modo == "oscuro":
        peso = np.where(z < -k, -z, 0.0)
    else:
        peso = np.where(np.abs(z) > k, np.abs(z), 0.0)
    peso = np.nan_to_num(peso)
    etiquetas, n = ndimage.label(peso > 0)
    if n == 0:
        return None
    indices = range(1, n + 1)
    sumas = np.asarray(ndimage.sum(peso, etiquetas, indices))
    if punto_aprox is not None:
        f0, c0 = recorte.mapa_a_pixel(*punto_aprox)
        centros = ndimage.center_of_mass(peso, etiquetas, indices)
        dist = np.array([math.hypot(f - f0, c - c0) for f, c in centros])
        # se prioriza la intensidad pero se penaliza la distancia
        puntuacion = sumas / (1.0 + dist)
    else:
        puntuacion = sumas
    mejor = int(np.argmax(puntuacion)) + 1
    fila, col = ndimage.center_of_mass(peso, etiquetas, mejor)
    return recorte.pixel_a_mapa(fila, col)


# re-calibración geométrica
def corregir_transform(transform, dx: float, dy: float):
    """devuelve el transform corregido de un desplazamiento (dx, dy)

    (dx, dy) = posición medida en la imagen - posición real (verdad terreno).
    Para corregir se traslada la georreferencia en sentido contrario
    """
    from affine import Affine

    return Affine.translation(-dx, -dy) * transform


def corregir_recorte(recorte: Recorte, dx: float, dy: float) -> Recorte:
    return Recorte(recorte.datos, corregir_transform(recorte.transform, dx, dy),
                   recorte.crs)


def rmse_2d(dx, dy) -> float:
    """RMSE horizontal = sqrt(media(dx² + dy²))"""
    dx = np.asarray(dx, dtype=float)
    dy = np.asarray(dy, dtype=float)
    if dx.size == 0:
        return float("nan")
    return float(np.sqrt(np.nanmean(dx ** 2 + dy ** 2)))


# super-resolución (remuestreo bicúbico)
def superresolucion(recorte: Recorte, factor: int = 4) -> Recorte:
    """aumenta la resolución ``factor`` veces con interpolación bicúbica

    se usa como método de super-resolución por defecto (supuesto: la sesión 8
    usó remuestreo por interpolación). La georreferencia se ajusta para que
    los bordes de la imagen no se muevan
    """
    from affine import Affine
    from scipy import ndimage

    datos = np.nan_to_num(recorte.datos, nan=np.nanmedian(recorte.datos))
    hr = ndimage.zoom(datos, factor, order=3, mode="nearest", grid_mode=True)
    t = recorte.transform * Affine.scale(1.0 / factor)
    return Recorte(hr.astype("float32"), t, recorte.crs)


# línea de costa
def ndwi(verde: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """NDWI de McFeeters = (verde - NIR) / (verde + NIR)"""
    verde = verde.astype(float)
    nir = nir.astype(float)
    den = verde + nir
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den != 0, (verde - nir) / den, np.nan)


def umbral_otsu(valores: np.ndarray) -> float:
    from skimage.filters import threshold_otsu

    v = valores[np.isfinite(valores)]
    return float(threshold_otsu(v)) if v.size else 0.0


def extraer_costa(indice_agua: np.ndarray, transform, umbral: float | None = None,
                  min_puntos: int = 10) -> np.ndarray:
    """extrae la línea de costa (frontera agua/tierra) como array (N, 2) de x, y

    se binariza el índice (NDWI) con el umbral dado (Otsu si es None), se
    limpia con una apertura/cierre morfológico y se buscan los contornos de
    nivel 0.5 con precisión sub-píxel. Se devuelven todos los contornos de
    al menos ``min_puntos`` vértices concatenados
    """
    from scipy import ndimage
    from skimage import measure

    if umbral is None:
        umbral = umbral_otsu(indice_agua)
    agua = np.nan_to_num(indice_agua, nan=-1) > umbral
    # se rellena el borde replicando los píxeles exteriores para que la
    # morfología y los contornos no creen "costas" falsas en el marco
    pad = 2
    agua = np.pad(agua, pad, mode="edge")
    agua = ndimage.binary_opening(agua, iterations=1, border_value=0)
    agua = ndimage.binary_closing(agua, iterations=1, border_value=0)
    agua = np.pad(agua[pad:-pad, pad:-pad], pad, mode="edge")
    contornos = measure.find_contours(agua.astype(float), 0.5)
    alto, ancho = indice_agua.shape
    pts = []
    for c in contornos:
        c = c - pad
        dentro = ((c[:, 0] >= 0) & (c[:, 0] <= alto - 1) &
                  (c[:, 1] >= 0) & (c[:, 1] <= ancho - 1))
        c = c[dentro]
        if len(c) < min_puntos:
            continue
        filas, cols = c[:, 0], c[:, 1]
        xs, ys = transform * (cols + 0.5, filas + 0.5)
        pts.append(np.column_stack([xs, ys]))
    return np.vstack(pts) if pts else np.empty((0, 2))


def leer_costa_csv(ruta: str) -> np.ndarray:
    """lee una costa de referencia con columnas x, y (formato de ground_truth:
    separada por tabuladores y con cabecera '%x  y')"""
    import pandas as pd

    df = pd.read_csv(ruta, sep=None, engine="python")
    df.columns = [c.strip().lstrip("%").lower() for c in df.columns]
    return df[["x", "y"]].to_numpy(dtype=float)


def distancias_costa(estimada: np.ndarray, referencia: np.ndarray,
                     limitar_a_referencia: bool = True,
                     margen_m: float = 50.0) -> np.ndarray:
    """distancia de cada punto estimado al punto más cercano de la referencia

    si ``limitar_a_referencia`` es True se descartan los puntos estimados
    fuera de la caja de la referencia (+margen), para no penalizar tramos
    que la referencia no cubre
    """
    from scipy.spatial import cKDTree

    if len(estimada) == 0 or len(referencia) == 0:
        return np.array([])
    est = estimada
    if limitar_a_referencia:
        mn = referencia.min(axis=0) - margen_m
        mx = referencia.max(axis=0) + margen_m
        dentro = np.all((est >= mn) & (est <= mx), axis=1)
        est = est[dentro]
    d, _ = cKDTree(referencia).query(est)
    return d


def rmse_costa(estimada: np.ndarray, referencia: np.ndarray, **kw) -> float:
    d = distancias_costa(estimada, referencia, **kw)
    return float(np.sqrt(np.mean(d ** 2))) if d.size else float("nan")


def guardar_geotiff(ruta: str, recorte: Recorte) -> None:
    """guarda un recorte como GeoTIFF float32 de una banda"""
    import rasterio

    datos = np.asarray(recorte.datos, dtype="float32")
    with rasterio.open(ruta, "w", driver="GTiff", height=datos.shape[0],
                       width=datos.shape[1], count=1, dtype="float32",
                       crs=recorte.crs, transform=recorte.transform,
                       nodata=np.nan) as dst:
        dst.write(datos, 1)


def leer_geotiff(ruta: str) -> Recorte:
    import rasterio

    with rasterio.open(ruta) as src:
        return Recorte(src.read(1).astype("float32"), src.transform, src.crs)
