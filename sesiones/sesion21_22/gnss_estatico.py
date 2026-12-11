# -*- coding: utf-8 -*-
"""
gnss_estatico.py — Sesiones 21-22, parte GNSS

procesa los datos GNSS de cada equipo en la ventana en la que el receptor
estuvo completamente estático y promedia las coordenadas obtenidas

flujo recomendado (máxima exactitud y precisión): PPK con RTKLIB usando la
estación de referencia del ICGC en Garraf como base.
  1. Convertir el bruto u-blox a RINEX con convbin de RTKLIB (p. ej. convbin -r ubx -od -os grupo3.ubx).
  2. Descargar de la web del ICGC (CatNet) el RINEX de la estación de Garraf
     y las efemérides (navegación) del día.
  3. Ejecutar rnx2rtkp (o RTKPOST) en modo PPK estático/cinemático:
        python gnss_estatico.py ppk --rover grupo3.obs --base garraf.obs \
               --nav brdc.nav --salida grupo3.pos
  4. Promediar la solución en la ventana estática y añadirla a la hoja
     ``calibration_session_coordinates``:
        python gnss_estatico.py promediar grupo3.pos --punto P3 --equipo equipo_1 \
               --inicio "2026-11-27 10:30:00" --fin "2026-11-27 10:36:00"

las horas de --inicio/--fin están en la misma escala de tiempo que el .pos
(GPST por defecto en RTKLIB). Solo se usan soluciones con calidad Q=1 (fix);
si no hay ninguna, se usa la mejor calidad disponible y se avisa
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess

import numpy as np
import pandas as pd

import s2_utils as su

HOJA_COORDENADAS = "calibration_session_coordinates.csv"
CALIDADES = {1: "fix", 2: "float", 3: "sbas", 4: "dgps", 5: "single", 6: "ppp"}


def ejecutar_ppk(rover: str, base: str, nav: list[str], salida: str, estatico: bool = True) -> None:
    """lanza rnx2rtkp (RTKLIB) en modo PPK. -p 3: estático, -p 2: cinemático"""
    if shutil.which("rnx2rtkp") is None:
        raise SystemExit("No se encuentra 'rnx2rtkp'. Instala RTKLIB o usa RTKPOST (GUI).")
    cmd = ["rnx2rtkp", "-p", "3" if estatico else "2", "-f", "2", "-sys", "G,R,E,C",
           "-o", salida, rover, base] + nav
    print("Ejecutando:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def leer_pos(ruta: str) -> pd.DataFrame:
    """lee un .pos de RTKLIB con coordenadas lat/lon/altura en grados"""
    filas = []
    with open(ruta, encoding="utf-8", errors="replace") as f:
        for linea in f:
            if linea.startswith("%") or not linea.strip():
                continue
            p = linea.split()
            if len(p) < 7:
                continue
            filas.append({"tiempo": pd.Timestamp(p[0].replace("/", "-") + " " + p[1]),
                          "lat": float(p[2]), "lon": float(p[3]), "h": float(p[4]),
                          "Q": int(p[5]), "ns": int(p[6]),
                          "sdn": float(p[7]) if len(p) > 7 else np.nan,
                          "sde": float(p[8]) if len(p) > 8 else np.nan,
                          "sdu": float(p[9]) if len(p) > 9 else np.nan})
    return pd.DataFrame(filas)


def promediar(df: pd.DataFrame, inicio=None, fin=None, q_preferida: int = 1) -> dict:
    """media de la solución en la ventana estática, con su dispersión en metros"""
    if inicio:
        df = df[df.tiempo >= pd.Timestamp(inicio)]
    if fin:
        df = df[df.tiempo <= pd.Timestamp(fin)]
    if df.empty:
        raise ValueError("No hay épocas en la ventana indicada")
    sel = df[df.Q == q_preferida]
    if sel.empty:
        q = int(df.Q.min())
        print(f"AVISO: no hay soluciones Q={q_preferida}; se usa la mejor disponible "
              f"Q={q} ({CALIDADES.get(q, '?')})")
        sel = df[df.Q == q]
    lat, lon, h = sel.lat.mean(), sel.lon.mean(), sel.h.mean()
    crs = su.epsg_utm(lon, lat)
    e, n = zip(*[su.lonlat_a_crs(lo, la, crs) for lo, la in zip(sel.lon, sel.lat)])
    e, n = np.array(e), np.array(n)
    return {"lat": lat, "lon": lon, "h": h, "crs": crs, "E": e.mean(), "N": n.mean(),
            "std_E_m": e.std(ddof=1) if len(e) > 1 else 0.0,
            "std_N_m": n.std(ddof=1) if len(n) > 1 else 0.0,
            "std_h_m": sel.h.std(ddof=1) if len(sel) > 1 else 0.0,
            "n_epocas": len(sel), "Q": CALIDADES.get(int(sel.Q.iloc[0]), "?"),
            "inicio": sel.tiempo.min(), "fin": sel.tiempo.max()}


def guardar_en_hoja(fila: dict, ruta: str = HOJA_COORDENADAS) -> pd.DataFrame:
    """añade/actualiza la fila (equipo, punto) en la hoja de coordenadas"""
    hoja = pd.read_csv(ruta) if os.path.exists(ruta) else pd.DataFrame()
    if not hoja.empty:
        hoja = hoja[~((hoja.equipo == fila["equipo"]) & (hoja.punto == fila["punto"]))]
    hoja = pd.concat([hoja, pd.DataFrame([fila])], ignore_index=True)
    hoja.to_csv(ruta, index=False)
    return hoja


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="orden", required=True)
    p = sub.add_parser("ppk")
    p.add_argument("--rover", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--nav", nargs="+", required=True)
    p.add_argument("--salida", required=True)
    p.add_argument("--cinematico", action="store_true")
    p = sub.add_parser("promediar")
    p.add_argument("pos")
    p.add_argument("--punto", required=True)
    p.add_argument("--equipo", required=True)
    p.add_argument("--inicio")
    p.add_argument("--fin")
    p.add_argument("--hoja", default=HOJA_COORDENADAS)
    a = ap.parse_args(argv)
    if a.orden == "ppk":
        ejecutar_ppk(a.rover, a.base, a.nav, a.salida, not a.cinematico)
        return
    r = promediar(leer_pos(a.pos), a.inicio, a.fin)
    fila = {"equipo": a.equipo, "punto": a.punto, **r}
    guardar_en_hoja(fila, a.hoja)
    print(f"{a.punto}: lat={r['lat']:.8f} lon={r['lon']:.8f} h={r['h']:.3f} m | "
          f"E={r['E']:.3f} N={r['N']:.3f} ({r['crs']}) | σE={r['std_E_m']:.3f} σN={r['std_N_m']:.3f} m | "
          f"{r['n_epocas']} épocas {r['Q']}")
    print(f"Guardado en {a.hoja}")


if __name__ == "__main__":
    main()
