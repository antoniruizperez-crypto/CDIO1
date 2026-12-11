# -*- coding: utf-8 -*-
"""
geometria_eetac.py — Sesiones 21-22, parte de calibración geométrica

  1. Descarga vía STAC la imagen Sentinel-2 L2A de la fecha y lugar de la
     campaña (EETAC, 27/11/2026 por defecto; ver campana.json).
  2. Aplica la super-resolución (por defecto bicúbica x4: 10 m -> 2,5 m;
     ver supuestos en el README) y recorta alrededor de la EETAC.
  3. Se hace clic en los 9 puntos medidos (o se detectan automáticamente
     cerca de cada coordenada GNSS) y se extraen sus coordenadas.
  4. Mide la distancia (en metros, en X y en Y) entre cada punto de la imagen
     y su coordenada GNSS de la hoja calibration_session_coordinates, y la
     anota en la columna del equipo en la hoja de distancias.
  5. Re-calibración geométrica: estima (dx, dy) (mediana de los 9 puntos),
     corrige la georreferencia y guarda imágenes corregidas y el JSON con la
     corrección (lo usan radiometria_eetac.py y costa_eetac.py)

Uso:
  python geometria_eetac.py --coordenadas calibration_session_coordinates.csv --modo clic
  python geometria_eetac.py --coordenadas ... --puntos-imagen puntos_clicados.csv
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import s2_utils as su

BANDAS = ["blue", "green", "red", "nir"]


def cargar_config(ruta="campana.json") -> dict:
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def descargar_l2a(cfg: dict, carpeta: str, nivel: str = "L2A"):
    """lee las bandas del producto del día de la campaña alrededor de la EETAC

    devuelve (item, {banda: Recorte en reflectancia})"""
    # STAC (catálogo de Copernicus) o zip ya descargado: ver s2_utils.obtener_item
    it = su.obtener_item(cfg, nivel, cfg["eetac_lat"], cfg["eetac_lon"],
                         cfg.get("semilado_eetac_m", 300))
    bandas = {}
    for b in BANDAS:
        r = su.leer_recorte(su.href_banda(it, b), cfg["eetac_lat"], cfg["eetac_lon"],
                            cfg.get("semilado_eetac_m", 300))
        r = su.Recorte(su.dn_a_reflectancia(r.datos, it), r.transform, r.crs)
        su.guardar_geotiff(os.path.join(carpeta, f"{nivel}_{b}.tif"), r)
        bandas[b] = r
    return it, bandas


def leer_coordenadas(ruta: str, crs, equipo: str | None = None) -> pd.DataFrame:
    """hoja de coordenadas GNSS -> DataFrame con punto, x_gnss, y_gnss en ``crs``

    si hay varias filas por punto (varios equipos) se promedian"""
    hoja = pd.read_csv(ruta)
    filas = []
    for punto, s in hoja.groupby("punto"):
        x, y = su.lonlat_a_crs(s.lon.mean(), s.lat.mean(), crs)
        filas.append({"punto": punto, "x_gnss": x, "y_gnss": y})
    return pd.DataFrame(filas).sort_values("punto").reset_index(drop=True)


def localizar_puntos(recorte: su.Recorte, coords: pd.DataFrame, modo: str,
                     puntos_imagen: str | None = None) -> pd.DataFrame:
    """coordenadas (x_img, y_img) de cada punto medido, en la imagen"""
    out = coords.copy()
    if puntos_imagen:  # CSV con punto, x_img, y_img (clics hechos antes)
        pi = pd.read_csv(puntos_imagen)
        return out.merge(pi[["punto", "x_img", "y_img"]], on="punto")
    xs, ys = [], []
    for fila in out.itertuples():
        if modo == "clic":
            pts = su.mostrar_y_clicar(recorte, 1, f"Clic en el punto {fila.punto}")
            x, y = pts[0] if pts else (np.nan, np.nan)
        else:
            c = su.centro_objetivo(recorte, "contraste", k=3.0, punto_aprox=(fila.x_gnss, fila.y_gnss))
            x, y = c if c else (np.nan, np.nan)
        xs.append(x)
        ys.append(y)
    out["x_img"], out["y_img"] = xs, ys
    return out


def correccion_por_plantilla(recortes: dict, coords: pd.DataFrame, plantilla: dict,
                             max_desp_m: float = 30.0, paso_fino_m: float = 0.25,
                             margen_m: float = 40.0) -> dict:
    """estimación automática de (dx, dy) ajustando un modelo del tablero

    con las coordenadas GNSS de las esquinas se dibujan los polígonos de la
    zona blanca y de la negra en una rejilla fina (0,25 m). Para cada
    desplazamiento candidato se integra el modelo en los píxeles de 10 m de la
    imagen (fracción de píxel blanca y negra) y se ajusta, por mínimos
    cuadrados, imagen = a + b*fracción_blanca + c*fracción_negra. El
    desplazamiento con mayor R² (sumado en las bandas dadas) es la corrección

    convención: dx = x_imagen - x_GNSS, dy = y_imagen - y_GNSS (metros, CRS UTM)
    """
    from matplotlib.path import Path

    pts = coords.set_index("punto")
    ref = next(iter(recortes.values()))
    t = ref.transform
    res = abs(t.a)
    f = int(round(res / paso_fino_m))
    poly = {k: np.array([[pts.loc[p, "x_gnss"], pts.loc[p, "y_gnss"]] for p in v])
            for k, v in plantilla.items()}
    todos = np.vstack(list(poly.values()))
    # ventana de píxeles alrededor del tablero
    c0 = int(np.floor((todos[:, 0].min() - margen_m - t.c) / res))
    c1 = int(np.ceil((todos[:, 0].max() + margen_m - t.c) / res))
    r0 = int(np.floor((t.f - todos[:, 1].max() - margen_m) / res))
    r1 = int(np.ceil((t.f - todos[:, 1].min() + margen_m) / res))
    c0, r0 = max(c0, 0), max(r0, 0)
    c1, r1 = min(c1, ref.datos.shape[1]), min(r1, ref.datos.shape[0])
    nr, nc = r1 - r0, c1 - c0
    M = int(np.ceil(max_desp_m / paso_fino_m))
    # rejilla fina (con margen M para los desplazamientos)
    x0 = t.c + c0 * res - M * paso_fino_m
    y0 = t.f - r0 * res + M * paso_fino_m
    nfr, nfc = nr * f + 2 * M, nc * f + 2 * M
    xs = x0 + (np.arange(nfc) + 0.5) * paso_fino_m
    ys = y0 - (np.arange(nfr) + 0.5) * paso_fino_m
    X, Y = np.meshgrid(xs, ys)
    xy = np.column_stack([X.ravel(), Y.ravel()])
    ind = {k: Path(v).contains_points(xy).reshape(nfr, nfc).astype("float32") for k, v in poly.items()}
    imgs = [r.datos[r0:r1, c0:c1].astype(float) for r in recortes.values()]
    ok = np.all([np.isfinite(i) for i in imgs], axis=0).ravel()

    def r2(dx, dy):
        # el tablero aparece en x_gnss+dx, y_gnss+dy: se lee la rejilla desplazada
        sc = M - int(round(dx / paso_fino_m))
        sr = M + int(round(dy / paso_fino_m))
        frac = [ind[k][sr:sr + nr * f, sc:sc + nc * f].reshape(nr, f, nc, f).mean(axis=(1, 3)).ravel()
                for k in plantilla]
        A = np.column_stack([np.ones(nr * nc)] + frac)[ok]
        tot = 0.0
        for im in imgs:
            v = im.ravel()[ok]
            coef, *_ = np.linalg.lstsq(A, v, rcond=None)
            resid = v - A @ coef
            tot += 1 - resid.var() / v.var()
        return tot / len(imgs)

    paso = 1.0
    cand = np.arange(-max_desp_m + 2, max_desp_m - 2 + 1e-9, paso)
    mejor = max(((r2(dx, dy), dx, dy) for dx in cand for dy in cand))
    fino = np.arange(-1.0, 1.0 + 1e-9, paso_fino_m)
    mejor = max(((r2(mejor[1] + a, mejor[2] + b), mejor[1] + a, mejor[2] + b) for a in fino for b in fino))
    return {"dx": float(mejor[1]), "dy": float(mejor[2]), "r2": float(mejor[0]),
            "r2_sin_corregir": float(r2(0.0, 0.0)), "metodo": "plantilla"}


def calcular_distancias(puntos: pd.DataFrame) -> pd.DataFrame:
    p = puntos.copy()
    p["dx"] = p.x_img - p.x_gnss
    p["dy"] = p.y_img - p.y_gnss
    p["distancia"] = np.hypot(p.dx, p.dy)
    return p


def actualizar_hoja_distancias(p: pd.DataFrame, equipo: str, ruta: str) -> pd.DataFrame:
    """hoja de distancias: una fila por punto y tres columnas por equipo"""
    nuevo = p[["punto", "dx", "dy", "distancia"]].rename(columns={
        "dx": f"{equipo}_dx_m", "dy": f"{equipo}_dy_m", "distancia": f"{equipo}_dist_m"})
    if os.path.exists(ruta):
        hoja = pd.read_csv(ruta)
        hoja = hoja.drop(columns=[c for c in nuevo.columns if c != "punto" and c in hoja.columns])
        hoja = hoja.merge(nuevo, on="punto", how="outer")
    else:
        hoja = nuevo
    hoja.to_csv(ruta, index=False)
    return hoja


def estimar_correccion(p: pd.DataFrame) -> dict:
    v = p.dropna(subset=["dx", "dy"])
    return {"dx": float(v.dx.median()), "dy": float(v.dy.median()),
            "rmse_antes_m": su.rmse_2d(v.dx, v.dy),
            "rmse_despues_m": su.rmse_2d(v.dx - v.dx.median(), v.dy - v.dy.median()),
            "n_puntos": int(len(v))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="campana.json")
    ap.add_argument("--coordenadas", default="calibration_session_coordinates.csv")
    ap.add_argument("--modo", choices=["clic", "auto", "plantilla"], default="clic",
                    help="clic (como piden las slides), auto (centro de contraste) o "
                         "plantilla (ajuste automático del tablero, comprobación)")
    ap.add_argument("--puntos-imagen", help="CSV punto,x_img,y_img ya medido")
    ap.add_argument("--banda", default="red", help="banda en la que se marcan los puntos")
    ap.add_argument("--distancias", default="distancias.csv")
    ap.add_argument("--salida", default="resultados_geometria")
    a = ap.parse_args(argv)
    cfg = cargar_config(a.config)
    os.makedirs(a.salida, exist_ok=True)

    _, bandas = descargar_l2a(cfg, a.salida)
    factor = int(cfg.get("factor_superresolucion", 4))
    sr = {b: su.superresolucion(r, factor) for b, r in bandas.items()}
    for b, r in sr.items():
        su.guardar_geotiff(os.path.join(a.salida, f"L2A_{b}_SR{factor}.tif"), r)
    rec = sr[a.banda]
    coords = leer_coordenadas(a.coordenadas, rec.crs)
    if a.modo == "plantilla":
        plantilla = cfg.get("plantilla_tablero")
        if not plantilla:
            raise SystemExit("Falta 'plantilla_tablero' en campana.json")
        cp = correccion_por_plantilla({b: bandas[b] for b in ("red", "nir")}, coords, plantilla)
        print(f"Plantilla: dx={cp['dx']:+.2f} m, dy={cp['dy']:+.2f} m "
              f"(R² {cp['r2_sin_corregir']:.3f} -> {cp['r2']:.3f})")
        coords = coords.assign(x_img=coords.x_gnss + cp["dx"], y_img=coords.y_gnss + cp["dy"])
        puntos = calcular_distancias(coords)
    else:
        puntos = calcular_distancias(localizar_puntos(rec, coords, a.modo, a.puntos_imagen))
    puntos.to_csv(os.path.join(a.salida, "puntos.csv"), index=False)
    actualizar_hoja_distancias(puntos, cfg.get("equipo", "equipo"), a.distancias)
    corr = estimar_correccion(puntos)
    if a.modo == "plantilla":
        corr.update({k: cp[k] for k in ("r2", "r2_sin_corregir", "metodo")})
    with open(os.path.join(a.salida, "correccion_geometrica.json"), "w", encoding="utf-8") as f:
        json.dump(corr, f, indent=2)
    for b, r in sr.items():
        su.guardar_geotiff(os.path.join(a.salida, f"L2A_{b}_SR{factor}_corregida.tif"),
                           su.corregir_recorte(r, corr["dx"], corr["dy"]))
    print(puntos[["punto", "dx", "dy", "distancia"]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nCorrección: dx={corr['dx']:+.2f} m, dy={corr['dy']:+.2f} m | RMSE "
          f"{corr['rmse_antes_m']:.2f} m -> {corr['rmse_despues_m']:.2f} m")


if __name__ == "__main__":
    main()
