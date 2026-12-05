# -*- coding: utf-8 -*-
"""
next_opportunity.py — Próxima oportunidad de adquisición útil sobre la EETAC

combina las tres fuentes que pide el enunciado:
  a) Histórico de capturas (historical_analysis): cadencia de 10 días por
     satélite y hora de paso muy estable (~10:49 UTC en Castelldefels).
  b) Planes publicados por ESA (plan_parser), si se han descargado los KML.
  c) Propagación orbital con TLE (pass_forecaster): pases descendentes,
     de día y casi cenitales = adquisición posible.
Añade (opcional) la dependencia meteorológica: nubosidad prevista por
Open-Meteo (https://open-meteo.com, sin clave) a la hora del paso.
Para cada oportunidad estima también cuándo estará disponible la imagen:
hora de paso + latencia de descarga + latencia de procesado (parámetro)

Uso:
  python -m acquisition_forecaster.next_opportunity --project eetac_h2_26 --dias 20 --meteo
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timedelta, timezone

import pandas as pd

from .config import cargar_proyecto, carpeta_salida
from .historical_analysis import predecir


def nubosidad_prevista(lat: float, lon: float, instantes) -> list[float | None]:
    """nubosidad (%) prevista por Open-Meteo en cada instante (hora más cercana)"""
    import requests

    url = ("https://api.open-meteo.com/v1/forecast"
           f"?latitude={lat}&longitude={lon}&hourly=cloud_cover&forecast_days=16&timezone=UTC")
    try:
        js = requests.get(url, timeout=30).json()
        serie = pd.Series(js["hourly"]["cloud_cover"],
                          index=pd.to_datetime(js["hourly"]["time"], utc=True))
    except Exception as e:
        print(f"AVISO: no se pudo consultar Open-Meteo ({e})")
        return [None] * len(instantes)
    salida = []
    for t in instantes:
        t = pd.Timestamp(t)
        if serie.index.min() <= t <= serie.index.max():
            salida.append(float(serie.iloc[serie.index.get_indexer([t], method="nearest")[0]]))
        else:
            salida.append(None)  # fuera del horizonte de la previsión
    return salida


def combinar(pred_hist: pd.DataFrame, pases: dict | None = None, plan: pd.DataFrame | None = None,
             latencia_descarga_h: float = 1.0, latencia_procesado_h: float = 3.0) -> pd.DataFrame:
    """une las fuentes en una tabla de oportunidades"""
    df = pred_hist.rename(columns={"datetime_previsto": "paso_utc"}).copy()
    df["fuente"] = "histórico"
    if pases:
        confirmado = []
        for fila in df.itertuples():
            lista = pases.get(fila.satellite, [])
            confirmado.append(any(abs((p.culminacion - fila.paso_utc.to_pydatetime()).total_seconds()) < 3600
                                  and p.adquisicion_posible for p in lista))
        df["confirmado_tle"] = confirmado
    if plan is not None and not plan.empty:
        df["en_plan_esa"] = [
            bool(((plan["satellite"] == f.satellite) &
                  ((plan["capture_start"].dt.tz_localize("UTC") - f.paso_utc).abs() < pd.Timedelta(hours=1))).any())
            for f in df.itertuples()]
    df["disponible_aprox_utc"] = df["paso_utc"] + pd.Timedelta(hours=latencia_descarga_h + latencia_procesado_h)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, help="proyecto con el histórico ya adquirido")
    ap.add_argument("--dias", type=int, default=20)
    ap.add_argument("--desde", help="AAAA-MM-DD (por defecto, ahora)")
    ap.add_argument("--meteo", action="store_true", help="añadir nubosidad prevista")
    ap.add_argument("--tle", action="store_true", help="confirmar con propagación TLE")
    ap.add_argument("--latencia-procesado-h", type=float, default=3.0)
    a = ap.parse_args(argv)
    cfg = cargar_proyecto(a.project)
    salida = carpeta_salida(cfg["nombre"])
    csv = os.path.join(salida, "historico.csv")
    if not os.path.exists(csv):
        raise SystemExit("Ejecuta antes historical_analysis --action acquire")
    hist = pd.read_csv(csv, parse_dates=["datetime"])
    desde = datetime.fromisoformat(a.desde).replace(tzinfo=timezone.utc) if a.desde else None
    pred = predecir(hist, desde, a.dias)
    pases = None
    if a.tle:
        from .pass_forecaster import calcular_pases, obtener_tle

        t0 = desde or datetime.now(timezone.utc)
        pases = {s: calcular_pases(obtener_tle(s), cfg["lat"], cfg["lon"], cfg.get("alt_m", 0),
                                   t0, t0 + timedelta(days=a.dias)) for s in pred["satellite"].unique()}
    tabla = combinar(pred, pases, latencia_procesado_h=a.latencia_procesado_h)
    if a.meteo:
        tabla["nubosidad_prevista_%"] = nubosidad_prevista(cfg["lat"], cfg["lon"], tabla["paso_utc"])
    tabla.to_csv(os.path.join(salida, "proximas_oportunidades.csv"), index=False)
    pd.set_option("display.width", 200)
    print(tabla.to_string())


if __name__ == "__main__":
    main()
