# -*- coding: utf-8 -*-
"""
pass_forecaster.py — Pronóstico de pases (no solo adquisiciones) con TLE

propaga la órbita del Sentinel-2 indicado (SGP4, con skyfield) a partir de
su TLE y lista los sobrevuelos por encima de la elevación mínima sobre el
punto del proyecto durante el día indicado:

  overflights above 0°:
    #1: 2026-11-27 09:03:59 → 2026-11-27 09:14:59 UTC  (máx 23.1°, descendente, día)

para cada pase se indica si es descendente/ascendente, si es de día en el
punto y si podría ser una ADQUISICIÓN de imagen: Sentinel-2 adquiere de día
en órbita descendente y su franja (290 km) solo cubre el punto si el
satélite pasa casi por la vertical (elevación máxima alta).
Para estaciones terrenas (Troll, Svalbard) los pases sirven para estimar la
DESCARGA de datos (ver latency.py)

TLE: se busca en ``tles/<SAT>.tle``; si no existe se descarga de CelesTrak
(se necesita conexión) y se guarda allí. También se puede pasar --tle

Uso:
  python -m acquisition_forecaster.pass_forecaster --project eetac_27_11_26
  python -m acquisition_forecaster.pass_forecaster --project troll_27_11_26
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pandas as pd

from .config import NORAD, RAIZ, cargar_proyecto, carpeta_salida

URL_CELESTRAK = "https://celestrak.org/NORAD/elements/gp.php?CATNR={norad}&FORMAT=TLE"
ALTITUD_S2_KM = 786.0
FRANJA_S2_KM = 290.0
RADIO_TIERRA_KM = 6371.0


@dataclass
class Pase:
    inicio: datetime
    fin: datetime
    culminacion: datetime
    elev_max_deg: float
    descendente: bool
    de_dia: bool
    adquisicion_posible: bool

    @property
    def duracion_s(self) -> float:
        return (self.fin - self.inicio).total_seconds()


def elevacion_min_franja(altitud_km=ALTITUD_S2_KM, semifranja_km=FRANJA_S2_KM / 2) -> float:
    """elevación mínima (grados) a la que se ve el satélite desde un punto
    situado en el borde de su franja de observación"""
    theta = semifranja_km / RADIO_TIERRA_KM  # ángulo central
    r = RADIO_TIERRA_KM + altitud_km
    # distancia oblicua y elevación por trigonometría esférica plana
    d = math.sqrt(RADIO_TIERRA_KM ** 2 + r ** 2 - 2 * RADIO_TIERRA_KM * r * math.cos(theta))
    sin_e = (r * math.cos(theta) - RADIO_TIERRA_KM) / d
    return math.degrees(math.asin(sin_e))


def obtener_tle(satelite: str, ruta: str | None = None) -> tuple[str, str, str]:
    """devuelve (nombre, línea1, línea2) del TLE del satélite"""
    ruta = ruta or os.path.join(RAIZ, "tles", f"{satelite}.tle")
    if not os.path.exists(ruta):
        import requests

        url = URL_CELESTRAK.format(norad=NORAD[satelite])
        print(f"Descargando TLE de {url}")
        txt = requests.get(url, timeout=30).text.strip()
        os.makedirs(os.path.dirname(ruta), exist_ok=True)
        with open(ruta, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
    lineas = [l.rstrip() for l in open(ruta, encoding="utf-8") if l.strip()]
    if len(lineas) == 2:
        lineas = [satelite] + lineas
    return lineas[0], lineas[1], lineas[2]


def calcular_pases(tle, lat, lon, alt_m, inicio: datetime, fin: datetime,
                   elev_min_deg: float = 0.0) -> list[Pase]:
    from skyfield.api import EarthSatellite, load, wgs84

    ts = load.timescale()
    sat = EarthSatellite(tle[1], tle[2], tle[0], ts)
    sitio = wgs84.latlon(lat, lon, elevation_m=alt_m)
    t0, t1 = ts.from_datetime(inicio), ts.from_datetime(fin)
    tiempos, eventos = sat.find_events(sitio, t0, t1, altitude_degrees=elev_min_deg)
    umbral_adq = elevacion_min_franja()
    try:  # efemérides para saber si es de día (opcional)
        eph = load("de421.bsp")
    except Exception:
        eph = None

    pases, actual = [], {}
    for t, e in zip(tiempos, eventos):
        if e == 0:
            actual = {"inicio": t}
        elif e == 1 and "inicio" in actual:
            actual["culm"] = t
        elif e == 2 and "inicio" in actual:
            tc = actual.get("culm", t)
            alt, _, _ = (sat - sitio).at(tc).altaz()
            # descendente si la latitud subsatélite disminuye
            lat_a = wgs84.subpoint_of(sat.at(actual["inicio"])).latitude.degrees
            lat_b = wgs84.subpoint_of(sat.at(t)).latitude.degrees
            desc = lat_b < lat_a
            de_dia = _es_de_dia(eph, sitio, tc, lon, tc.utc_datetime())
            pases.append(Pase(actual["inicio"].utc_datetime(), t.utc_datetime(), tc.utc_datetime(),
                              float(alt.degrees), desc, de_dia,
                              desc and de_dia and alt.degrees >= umbral_adq))
            actual = {}
    return pases


def _es_de_dia(eph, sitio, t, lon, dt_utc) -> bool:
    """sol por encima del horizonte (efemérides si hay; si no, hora solar)"""
    if eph is not None:
        alt, _, _ = (eph["earth"] + sitio).at(t).observe(eph["sun"]).apparent().altaz()
        return alt.degrees > 0
    hora_solar = (dt_utc.hour + dt_utc.minute / 60 + lon / 15) % 24
    return 7 <= hora_solar <= 17


def tabla_pases(pases: list[Pase]) -> pd.DataFrame:
    return pd.DataFrame([{
        "inicio_utc": p.inicio, "fin_utc": p.fin, "duracion_s": round(p.duracion_s, 1),
        "elev_max_deg": round(p.elev_max_deg, 1),
        "sentido": "descendente" if p.descendente else "ascendente",
        "de_dia": p.de_dia, "adquisicion_posible": p.adquisicion_posible} for p in pases])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--satelite", help="S2A, S2B o S2C (por defecto, el del proyecto)")
    ap.add_argument("--tle", help="archivo TLE (2 o 3 líneas)")
    ap.add_argument("--dias", type=float, default=1.0)
    a = ap.parse_args(argv)
    cfg = cargar_proyecto(a.project)
    sat = a.satelite or cfg.get("satelite", "S2B")
    tle = obtener_tle(sat, a.tle)
    inicio = datetime.fromisoformat(cfg["fecha"]).replace(tzinfo=timezone.utc)
    elev = float(cfg.get("elevacion_min_deg", 0))
    pases = calcular_pases(tle, cfg["lat"], cfg["lon"], cfg.get("alt_m", 0), inicio,
                           inicio + timedelta(days=a.dias), elev)
    print(f"Overflights above {elev:g}°:")
    for i, p in enumerate(pases, 1):
        marca = "   <- adquisición de imagen posible" if p.adquisicion_posible else ""
        print(f"  #{i}: {p.inicio:%Y-%m-%d %H:%M:%S.%f} → {p.fin:%Y-%m-%d %H:%M:%S.%f} UTC "
              f"(máx {p.elev_max_deg:.1f}°, {'desc' if p.descendente else 'asc'}, "
              f"{'día' if p.de_dia else 'noche'}){marca}")
    tabla_pases(pases).to_csv(os.path.join(carpeta_salida(cfg["nombre"]), f"pases_{sat}.csv"), index=False)
    return pases


if __name__ == "__main__":
    main()
