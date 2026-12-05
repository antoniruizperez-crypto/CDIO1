"""
descarga de imágenes Sentinel-2 L2A y/o L1C desde Copernicus Data Space
Ecosystem (CDSE) para el área definida en un GeoJSON

--producto L2A   (por defecto) solo L2A  -> CARPETA_ENTRADA (para sesion5.py)
--producto L1C   solo L1C                -> CARPETA_L1C (calibración radiométrica, sesiones 21-22)
--producto ambos L2A y L1C, cada uno en su carpeta

para correr el código ejecutamos en el terminal directamente: "python descarga_copernicus.py --inicio fechadesde --fin fechahasta"

los .zip se guardan en CARPETA_ENTRADA, listos para sesion5.py

requiere: requests
    pip install requests

credenciales (cuenta gratuita en https://dataspace.copernicus.eu):
    export CDSE_USER="tu_usuario"
    export CDSE_PASSWORD="tu_contraseña"

Uso:
    python descarga_copernicus.py --inicio 2026-06-01 --fin 2026-09-30
    python descarga_copernicus.py --inicio 2026-11-27 --fin 2026-11-27 --producto ambos
"""

import os
import json
import argparse
from datetime import date

import requests

# configuración

# credenciales de CDSE. Si existen las variables de entorno CDSE_USER /
# CDSE_PASSWORD, tienen prioridad sobre estos valores
CDSE_USER = ""  # no subir credenciales: usa la variable de entorno CDSE_USER
CDSE_PASSWORD = ""  # usa la variable de entorno CDSE_PASSWORD

GEOJSON_PATH = "projects/costa_principal/input/polygon.geojson"
CARPETA_ENTRADA = "Imagenes/zips_entrada"
CARPETA_PROCESADOS = "Imagenes/zips_procesados"
# los L1C van a una carpeta aparte para que sesion5.py (que trabaja con L2A)
# no los procese ni los mueva; los usa radiometria_eetac.py (sesiones 21-22)
CARPETA_L1C = "Imagenes/zips_L1C"

# tipo de producto de CDSE para cada nivel
TIPO_PRODUCTO = {"L2A": "S2MSI2A", "L1C": "S2MSI1C"}

# filtro previo por nubosidad de TODA la escena (100x100 km). Es más laxo
# que el de sesion5.py (que mide solo la SCL) para no descartar escenas
# cuya costa sí está despejada, pero evita bajar escenas totalmente nubladas
NUBOSIDAD_MAX_ESCENA = 40.0

URL_TOKEN = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
URL_CATALOGO = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
URL_DESCARGA = "https://download.dataspace.copernicus.eu/odata/v1/Products({id})/$value"


# geojson -> wkt

def geojson_a_wkt(ruta):
    """convierte el primer Polygon del GeoJSON a WKT (lon lat), que es lo que pide el catálogo"""
    with open(ruta, encoding="utf-8") as f:
        gj = json.load(f)

    geom = gj["features"][0]["geometry"] if gj["type"] == "FeatureCollection" else gj
    if geom["type"] != "Polygon":
        raise ValueError(f"Se esperaba un Polygon, no {geom['type']}")

    anillo = geom["coordinates"][0]
    puntos = ", ".join(f"{lon:.6f} {lat:.6f}" for lon, lat, *_ in anillo)
    return f"POLYGON(({puntos}))"


# búsqueda en el catálogo

def buscar_productos(wkt, fecha_inicio, fecha_fin, nubosidad_max, nivel="L2A"):
    """devuelve la lista de productos S2 (L2A o L1C) que intersectan el polígono"""
    filtro = (
        "Collection/Name eq 'SENTINEL-2' "
        f"and OData.CSC.Intersects(area=geography'SRID=4326;{wkt}') "
        f"and ContentDate/Start ge {fecha_inicio}T00:00:00.000Z "
        f"and ContentDate/Start le {fecha_fin}T23:59:59.999Z "
        "and Attributes/OData.CSC.StringAttribute/any(a:a/Name eq 'productType' "
        f"and a/OData.CSC.StringAttribute/Value eq '{TIPO_PRODUCTO[nivel]}') "
        "and Attributes/OData.CSC.DoubleAttribute/any(a:a/Name eq 'cloudCover' "
        f"and a/OData.CSC.DoubleAttribute/Value le {nubosidad_max})"
    )
    params = {"$filter": filtro, "$orderby": "ContentDate/Start asc", "$top": 100}

    productos = []
    url = URL_CATALOGO
    while url:
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        datos = r.json()
        productos.extend(datos["value"])
        url = datos.get("@odata.nextLink")  # paginación
        params = None  # nextLink ya trae los parámetros
    return productos


# autenticación y descarga

def obtener_token(usuario, password):
    """token de acceso (válido ~10 min, por eso se pide uno por descarga)"""
    r = requests.post(
        URL_TOKEN,
        data={
            "client_id": "cdse-public",
            "grant_type": "password",
            "username": usuario,
            "password": password,
        },
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["access_token"]


def descargar_producto(producto, destino_zip, usuario, password):
    """descarga un producto en streaming; escribe a .part y renombra al terminar"""
    token = obtener_token(usuario, password)
    url = URL_DESCARGA.format(id=producto["Id"])
    parcial = destino_zip + ".part"

    with requests.get(
        url, headers={"Authorization": f"Bearer {token}"}, stream=True, timeout=120
    ) as r:
        r.raise_for_status()
        with open(parcial, "wb") as f:
            for trozo in r.iter_content(chunk_size=8 * 1024 * 1024):
                f.write(trozo)

    os.rename(parcial, destino_zip)


# programa principal

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inicio", required=True, help="YYYY-MM-DD")
    ap.add_argument("--fin", default=date.today().isoformat(), help="YYYY-MM-DD")
    ap.add_argument("--nubosidad", type=float, default=NUBOSIDAD_MAX_ESCENA)
    ap.add_argument("--solo-listar", action="store_true", help="No descarga, solo muestra")
    ap.add_argument("--producto", choices=["L2A", "L1C", "ambos"], default="L2A",
                    help="Nivel a descargar: L2A (por defecto), L1C o ambos")
    args = ap.parse_args()

    usuario = os.environ.get("CDSE_USER", CDSE_USER)
    password = os.environ.get("CDSE_PASSWORD", CDSE_PASSWORD)
    if not args.solo_listar and not (usuario and password):
        raise SystemExit("Faltan las credenciales de CDSE")

    os.makedirs(CARPETA_ENTRADA, exist_ok=True)
    os.makedirs(CARPETA_PROCESADOS, exist_ok=True)

    wkt = geojson_a_wkt(GEOJSON_PATH)
    niveles = ["L2A", "L1C"] if args.producto == "ambos" else [args.producto]
    productos = []
    for nivel in niveles:
        encontrados = buscar_productos(wkt, args.inicio, args.fin, args.nubosidad, nivel)
        print(f"{len(encontrados)} productos {nivel} encontrados.")
        productos.extend((nivel, p) for p in encontrados)
    if "L1C" in niveles:
        os.makedirs(CARPETA_L1C, exist_ok=True)

    for nivel, p in productos:
        nombre_zip = p["Name"].replace(".SAFE", "") + ".zip"
        carpeta_destino = CARPETA_L1C if nivel == "L1C" else CARPETA_ENTRADA
        ruta_entrada = os.path.join(carpeta_destino, nombre_zip)
        ruta_procesado = os.path.join(CARPETA_PROCESADOS, nombre_zip)

        # evita bajar de nuevo lo que ya está pendiente o ya procesado
        if os.path.exists(ruta_entrada) or os.path.exists(ruta_procesado):
            print(f"  Ya existe, se omite: {nombre_zip}")
            continue

        if not p.get("Online", True):
            print(f"  Archivado (offline), se omite: {nombre_zip}")
            continue

        tam_mb = p.get("ContentLength", 0) / 1e6
        print(f"  [{nivel}] {nombre_zip}  ({tam_mb:.0f} MB)")
        if args.solo_listar:
            continue

        try:
            descargar_producto(p, ruta_entrada, usuario, password)
        except Exception as e:
            print(f"    ERROR descargando: {e}")

    print("Descarga terminada. Ahora puedes ejecutar sesion5.py")


if __name__ == "__main__":
    main()