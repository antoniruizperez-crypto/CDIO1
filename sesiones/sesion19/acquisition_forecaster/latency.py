# -*- coding: utf-8 -*-
"""
latency.py — ¿Cuándo estarán los datos en tierra y en los centros de ESA?

enunciado (sesión 19): Sentinel-2B pasa por Castelldefels a las 10:49 UTC
y sigue su órbita descendente hacia el polo sur. Descarga en la estación
de Troll (Antártida) a 560 Mbps. Los datos brutos ocupan 0,05 MB/km² y la
franja completa mide 6500 km x 300 km.
  1) ¿Cuánto se tarda en descargar la imagen en el siguiente pase por Troll?
  2) Si ese pase no basta, el resto se descarga en Svalbard. ¿A qué hora
     estarán todos los datos en tierra?
  3) Con un enlace de 10 Gbps de cualquier estación a ESA, ¿cuándo estarán
     todos los datos en los centros de datos de ESA?

supuestos (documentados también en el README):
  * 1 MB = 10^6 bytes (unidades del SI) y 1 Mbps = 10^6 bit/s.
  * Toda la franja está ya en la memoria de a bordo al empezar el pase por
    Troll y se descarga a 560 Mbps durante todo el pase (> 0° de elevación,
    sin tiempos de adquisición de enlace).
  * Pase de Troll: el primero que empieza después de la adquisición (lista
    del enunciado, #7: 11:14:31 → 11:28:23 UTC).
  * Pase de Svalbard: el primero que empieza después de terminar el de
    Troll (calculado con TLE mediante pass_forecaster o indicado con
    --svalbard).
  * Hacia ESA se consideran dos casos: reenvío en tiempo real (el enlace de
    10 Gbps es más rápido que la bajada de 560 Mbps, así que la llegada
    coincide prácticamente con el final de la descarga) y almacenamiento y
    reenvío (cada estación envía su parte al terminar su pase)

Uso:
  python -m acquisition_forecaster.latency
  python -m acquisition_forecaster.latency --svalbard "2026-11-27 12:10:00,2026-11-27 12:22:00"
  python -m acquisition_forecaster.latency --calcular-svalbard   # necesita TLE
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone

# pases sobre Troll del enunciado (troll_27_11_26), en UTC
PASES_TROLL_ENUNCIADO = [
    ("2026-11-27 01:18:13.670212", "2026-11-27 01:33:16.322911"),
    ("2026-11-27 02:57:22.487694", "2026-11-27 03:11:51.831844"),
    ("2026-11-27 04:36:02.893244", "2026-11-27 04:50:22.321083"),
    ("2026-11-27 06:14:31.263202", "2026-11-27 06:29:15.497110"),
    ("2026-11-27 07:53:22.458246", "2026-11-27 08:08:37.567196"),
    ("2026-11-27 09:33:13.345946", "2026-11-27 09:48:22.567101"),
    ("2026-11-27 11:14:31.436645", "2026-11-27 11:28:23.330466"),
    ("2026-11-27 12:57:32.659016", "2026-11-27 13:08:36.495086"),
    ("2026-11-27 14:42:09.177694", "2026-11-27 14:49:08.216486"),
    ("2026-11-27 16:26:35.517679", "2026-11-27 16:31:04.412470"),
    ("2026-11-27 18:08:05.491229", "2026-11-27 18:15:48.928041"),
    ("2026-11-27 19:48:32.519189", "2026-11-27 20:00:12.001930"),
    ("2026-11-27 21:28:43.477742", "2026-11-27 21:42:54.939373"),
    ("2026-11-27 23:08:41.890144", "2026-11-27 23:23:56.320063"),
]


def _dt(s: str) -> datetime:
    return datetime.fromisoformat(s.strip()).replace(tzinfo=timezone.utc)


def volumen_bits(densidad_mb_km2=0.05, largo_km=6500, ancho_km=300) -> float:
    """volumen de datos de la franja en bits (1 MB = 1e6 bytes)"""
    return densidad_mb_km2 * largo_km * ancho_km * 1e6 * 8


def planificar_descarga(volumen: float, tasa_bps: float, adquisicion: datetime,
                        pases_por_estacion: list[tuple[str, list[tuple[datetime, datetime]]]]):
    """reparte el volumen entre los pases de las estaciones, en orden

    pases_por_estacion: [("Troll", [(ini, fin), ...]), ("Svalbard", [...])]
    Se usa el primer pase de cada estación que empiece después del final del
    anterior uso (o de la adquisición). Devuelve una lista de tramos"""
    restante = volumen
    t_ref = adquisicion
    tramos = []
    for estacion, pases in pases_por_estacion:
        if restante <= 0:
            break
        siguientes = [p for p in sorted(pases) if p[0] >= t_ref]
        if not siguientes:
            raise ValueError(f"No hay pases de {estacion} después de {t_ref}")
        ini, fin = siguientes[0]
        capacidad = tasa_bps * (fin - ini).total_seconds()
        bajado = min(restante, capacidad)
        t_fin = ini + timedelta(seconds=bajado / tasa_bps)
        tramos.append({"estacion": estacion, "pase_inicio": ini, "pase_fin": fin,
                       "duracion_pase_s": (fin - ini).total_seconds(),
                       "capacidad_bits": capacidad, "bits": bajado,
                       "fin_descarga": t_fin})
        restante -= bajado
        t_ref = fin
    if restante > 1e-6:
        tramos.append({"estacion": "PENDIENTE", "bits": restante})
    return tramos


def llegada_esa(tramos, enlace_bps: float):
    """hora de llegada de todos los datos a ESA en los dos escenarios"""
    validos = [t for t in tramos if t["estacion"] != "PENDIENTE"]
    tiempo_real = max(t["fin_descarga"] + timedelta(seconds=0) for t in validos)
    almacenamiento = max(t["fin_descarga"] + timedelta(seconds=t["bits"] / enlace_bps) for t in validos)
    return tiempo_real, almacenamiento


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adquisicion", default="2026-11-27 10:49:00")
    ap.add_argument("--tasa-mbps", type=float, default=560.0)
    ap.add_argument("--enlace-gbps", type=float, default=10.0)
    ap.add_argument("--densidad", type=float, default=0.05, help="MB/km²")
    ap.add_argument("--largo", type=float, default=6500.0)
    ap.add_argument("--ancho", type=float, default=300.0)
    ap.add_argument("--svalbard", help='"inicio,fin" del pase por Svalbard (UTC)')
    ap.add_argument("--calcular-svalbard", action="store_true",
                    help="calcula los pases de Svalbard con el TLE de S2B")
    a = ap.parse_args(argv)

    adq = _dt(a.adquisicion)
    tasa = a.tasa_mbps * 1e6
    vol = volumen_bits(a.densidad, a.largo, a.ancho)
    print(f"Volumen: {a.densidad} MB/km² x {a.largo:.0f} km x {a.ancho:.0f} km = "
          f"{vol / 8e6:,.0f} MB = {vol / 1e9:,.1f} Gbit")
    print(f"Tiempo total de descarga a {a.tasa_mbps:g} Mbps: {vol / tasa:,.1f} s "
          f"({vol / tasa / 60:.2f} min)")

    troll = [(_dt(i), _dt(f)) for i, f in PASES_TROLL_ENUNCIADO]
    svalbard = []
    if a.svalbard:
        i, f = a.svalbard.split(",")
        svalbard = [(_dt(i), _dt(f))]
    elif a.calcular_svalbard:
        from .config import cargar_proyecto
        from .pass_forecaster import calcular_pases, obtener_tle

        cfg = cargar_proyecto("svalbard_27_11_26")
        pases = calcular_pases(obtener_tle("S2B"), cfg["lat"], cfg["lon"], cfg["alt_m"],
                               adq - timedelta(hours=1), adq + timedelta(hours=12))
        svalbard = [(p.inicio, p.fin) for p in pases]

    estaciones = [("Troll", troll)] + ([("Svalbard", svalbard)] if svalbard else [])
    tramos = planificar_descarga(vol, tasa, adq, estaciones)
    for t in tramos:
        if t["estacion"] == "PENDIENTE":
            print(f"\nQuedan {t['bits'] / 8e6:,.0f} MB sin descargar: indica el pase de Svalbard "
                  f"(--svalbard o --calcular-svalbard).")
            continue
        print(f"\n{t['estacion']}: pase {t['pase_inicio']:%H:%M:%S} → {t['pase_fin']:%H:%M:%S} UTC "
              f"({t['duracion_pase_s']:.1f} s, capacidad {t['capacidad_bits'] / 8e6:,.0f} MB)")
        print(f"  Descarga {t['bits'] / 8e6:,.0f} MB ({100 * t['bits'] / vol:.1f} %), "
              f"termina a las {t['fin_descarga']:%H:%M:%S} UTC")
    if all(t["estacion"] != "PENDIENTE" for t in tramos):
        enlace = a.enlace_gbps * 1e9
        tr, aa = llegada_esa(tramos, enlace)
        print(f"\nTodos los datos en tierra: {max(t['fin_descarga'] for t in tramos):%Y-%m-%d %H:%M:%S} UTC")
        print(f"En ESA (reenvío en tiempo real, {a.enlace_gbps:g} Gbps > {a.tasa_mbps:g} Mbps): "
              f"{tr:%H:%M:%S} UTC")
        print(f"En ESA (cada estación reenvía al terminar su pase): {aa:%H:%M:%S} UTC")
        print(f"(Transferir el volumen completo a {a.enlace_gbps:g} Gbps lleva {vol / enlace:.1f} s)")
    return tramos


if __name__ == "__main__":
    main()
