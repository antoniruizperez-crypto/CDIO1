# -*- coding: utf-8 -*-
"""
historical_analysis.py — ¿Cuándo hubo adquisiciones Sentinel-2 en el pasado?

consulta el catálogo STAC (Earth Search, colección sentinel-2-l2a) para el
punto del proyecto y el intervalo [inicio, fin), trimestre a trimestre, y
construye la tabla del enunciado:

  satellite | datetime | day_of_week | hour | days_since_last |
  days_since_last_s2a | days_since_last_s2b | days_since_last_s2c

con ``--action plot`` dibuja la serie temporal (qué satélite pasó cada día
y a qué hora) y con ``--action predict`` extrapola las próximas
adquisiciones usando el ciclo de repetición de 10 días de cada satélite

Uso (desde la carpeta que contiene ``acquisition_forecaster``):
  python -m acquisition_forecaster.historical_analysis --project eetac_h2_26 --action acquire
  python -m acquisition_forecaster.historical_analysis --project eetac_h2_26 --action plot
  python -m acquisition_forecaster.historical_analysis --project eetac_h2_26 --action predict
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from .config import cargar_proyecto, carpeta_salida

EARTH_SEARCH = "https://earth-search.aws.element84.com/v1"
CICLO_DIAS = 10  # ciclo de repetición de cada Sentinel-2
SATELITES = ["S2A", "S2B", "S2C"]


def trimestres(inicio: str, fin: str):
    """divide [inicio, fin) en intervalos de 3 meses (como en el enunciado)"""
    a = pd.Timestamp(inicio)
    fin_ts = pd.Timestamp(fin)
    while a < fin_ts:
        b = min(a + pd.DateOffset(months=3), fin_ts)
        yield a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d")
        a = b


def consultar(cfg: dict) -> list[dict]:
    """devuelve una lista de {satellite, datetime, cloud_cover, id}"""
    from pystac_client import Client

    cliente = Client.open(EARTH_SEARCH)
    registros = []
    for a, b in trimestres(cfg["inicio"], cfg["fin"]):
        print(f"Querying: {a}/{b}")
        busqueda = cliente.search(
            collections=["sentinel-2-l2a"], datetime=f"{a}/{b}",
            intersects={"type": "Point", "coordinates": [cfg["lon"], cfg["lat"]]},
            query={"eo:cloud_cover": {"lte": cfg.get("nubes_max", 100)}}, max_items=2000)
        for it in busqueda.items():
            plat = str(it.properties.get("platform", "")).lower()
            registros.append({
                "satellite": "S2" + plat[-1].upper() if plat.startswith("sentinel-2") else plat,
                "datetime": pd.Timestamp(it.datetime).tz_convert("UTC") if pd.Timestamp(it.datetime).tzinfo
                else pd.Timestamp(it.datetime).tz_localize("UTC"),
                "cloud_cover": it.properties.get("eo:cloud_cover"),
                "id": it.id,
            })
    return registros


def construir_tabla(registros: list[dict]) -> pd.DataFrame:
    """tabla del enunciado, una fila por pasada (se agrupan las teselas
    del mismo satélite y día, que corresponden a la misma adquisición)"""
    df = pd.DataFrame(registros)
    if df.empty:
        return df
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df["dia"] = df["datetime"].dt.date
    df = (df.sort_values("datetime")
            .groupby(["satellite", "dia"], as_index=False)
            .agg(datetime=("datetime", "first"), cloud_cover=("cloud_cover", "mean")))
    df = df.sort_values("datetime").reset_index(drop=True)
    df["day_of_week"] = df["datetime"].dt.day_name()
    df["hour"] = df["datetime"].dt.hour + df["datetime"].dt.minute / 60
    df["days_since_last"] = df["datetime"].diff().dt.total_seconds() / 86400
    for sat in SATELITES:
        col = f"days_since_last_{sat.lower()}"
        df[col] = None
        mascara = df["satellite"] == sat
        df.loc[mascara, col] = (df.loc[mascara, "datetime"].diff().dt.total_seconds() / 86400).values
    return df[["satellite", "datetime", "day_of_week", "hour", "days_since_last",
               "days_since_last_s2a", "days_since_last_s2b", "days_since_last_s2c", "cloud_cover"]]


def predecir(df: pd.DataFrame, desde: datetime | None = None, dias: int = 30) -> pd.DataFrame:
    """próximas adquisiciones: última fecha de cada satélite + k * 10 días

    es la componente a) del pronóstico (histórico). Debe contrastarse con
    los planes de ESA (plan_parser) y con los pases (pass_forecaster)"""
    desde = desde or datetime.now(timezone.utc)
    desde = pd.Timestamp(desde)
    desde = desde.tz_localize("UTC") if desde.tzinfo is None else desde
    hasta = desde + timedelta(days=dias)
    filas = []
    for sat, s in df.groupby("satellite"):
        ultima = s["datetime"].max()
        # hora media del paso (muy estable, órbita heliosíncrona)
        k = int(np.ceil((desde - ultima).total_seconds() / 86400 / CICLO_DIAS))
        t = ultima + timedelta(days=CICLO_DIAS * max(k, 1))
        while t <= hasta:
            filas.append({"satellite": sat, "datetime_previsto": t,
                          "day_of_week": t.day_name(), "base": ultima})
            t += timedelta(days=CICLO_DIAS)
    return pd.DataFrame(filas).sort_values("datetime_previsto").reset_index(drop=True) if filas else pd.DataFrame()


def graficar(df: pd.DataFrame, ruta_png: str, titulo: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 1, figsize=(12, 7))
    colores = {"S2A": "tab:blue", "S2B": "tab:orange", "S2C": "tab:green"}
    for sat, s in df.groupby("satellite"):
        axs[0].scatter(s["datetime"], [sat] * len(s), color=colores.get(sat), s=30)
        axs[1].plot(s["datetime"], s["days_since_last_" + sat.lower()].astype(float),
                    "o-", color=colores.get(sat), label=sat)
    axs[1].plot(df["datetime"], df["days_since_last"], "k.--", alpha=0.5, label="cualquier satélite")
    axs[0].set_title(titulo or "Adquisiciones Sentinel-2 históricas")
    axs[1].set_ylabel("días desde la anterior")
    axs[1].legend()
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--action", choices=["acquire", "plot", "predict"], default="acquire")
    ap.add_argument("--dias", type=int, default=30, help="horizonte de la predicción")
    a = ap.parse_args(argv)
    cfg = cargar_proyecto(a.project)
    salida = carpeta_salida(cfg["nombre"])
    csv = os.path.join(salida, "historico.csv")

    if a.action == "acquire" or not os.path.exists(csv):
        df = construir_tabla(consultar(cfg))
        df.to_csv(csv, index=False)
    else:
        df = pd.read_csv(csv, parse_dates=["datetime"])
    pd.set_option("display.width", 200)
    if a.action == "acquire":
        print(df.iloc[::-1].to_string())
    elif a.action == "plot":
        png = os.path.join(salida, "historico.png")
        graficar(df, png, cfg.get("descripcion", ""))
        print(f"Gráfica guardada en {png}")
    else:
        pred = predecir(df, dias=a.dias)
        pred.to_csv(os.path.join(salida, "prediccion_historica.csv"), index=False)
        print(pred.to_string())


if __name__ == "__main__":
    main()
