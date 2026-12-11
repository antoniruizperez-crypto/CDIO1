"""
Crea un Ground Truth de reflectancia Sentinel-2 para Shadnagar usando Google Earth Engine.

Los valores se expresan en escala 0-10000, como el resto del proyecto.
No sustituyen mediciones radiométricas in situ; sirven como referencia satelital documentada.
"""

import argparse
import re
from datetime import datetime, timedelta
from pathlib import Path

import ee
import pandas as pd

LAT = 17.034261
LON = 78.183078
BANDS = {
    "red": "B4",
    "green": "B3",
    "blue": "B2",
    "nir": "B8",
}
SCALE = 10


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", help="ID del proyecto Google Cloud usado por Earth Engine")
    parser.add_argument("--authenticate", action="store_true", help="Inicia autenticacion interactiva")
    parser.add_argument("--dates", nargs="+", help="Fechas objetivo YYYY-MM-DD")
    parser.add_argument("--dates-from", help="CSV con una columna date o fecha")
    parser.add_argument("--start", help="Inicio del periodo YYYY-MM-DD")
    parser.add_argument("--end", help="Fin del periodo YYYY-MM-DD")
    parser.add_argument("--step-days", type=int, default=30)
    parser.add_argument("--search-days", type=int, default=15)
    parser.add_argument("--radius-m", type=float, default=30.0)
    parser.add_argument("--cloud-max", type=int, default=30)
    parser.add_argument("--out", default="projects/shadnagar/ground_truth/shadnagar_gt_gee.csv")
    return parser.parse_args()


def initialize_earth_engine(project, authenticate):
    if authenticate:
        ee.Authenticate()

    if project:
        ee.Initialize(project=project)
    else:
        ee.Initialize()


def target_dates(args):
    if args.dates:
        dates = args.dates
    elif args.dates_from:
        table = pd.read_csv(args.dates_from)
        table.columns = [column.strip().lower() for column in table.columns]
        date_column = next((column for column in ("date", "fecha", "target_date") if column in table.columns), None)
        if date_column is None:
            raise SystemExit("El CSV no tiene una columna date, fecha o target_date")
        dates = table[date_column].dropna().astype(str).tolist()
    elif args.start and args.end:
        current = datetime.strptime(args.start, "%Y-%m-%d")
        end = datetime.strptime(args.end, "%Y-%m-%d")
        dates = []
        while current <= end:
            dates.append(current.strftime("%Y-%m-%d"))
            current += timedelta(days=args.step_days)
    else:
        raise SystemExit("Indica --dates, --dates-from o --start y --end")

    normalized = []
    for date_text in dates:
        match = re.search(r"(20\d{2})[-_]?([0-1]\d)[-_]?([0-3]\d)", str(date_text))
        if not match:
            continue
        normalized.append("-".join(match.groups()))

    return sorted(set(normalized))


def mask_s2_clouds(image):
    qa = image.select("QA60")
    cloud = qa.bitwiseAnd(1 << 10).eq(0)
    cirrus = qa.bitwiseAnd(1 << 11).eq(0)

    scl = image.select("SCL")
    valid_scl = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
    return image.updateMask(cloud).updateMask(cirrus).updateMask(valid_scl)


def satellite_name(image):
    image_name = image.id().getInfo()
    match = re.search(r"S2([ABC])", image_name.upper())
    return f"S2{match.group(1)}" if match else ""


def sample_date(target_date, point, search_days, radius_m, cloud_max):
    date = datetime.strptime(target_date, "%Y-%m-%d")
    start = (date - timedelta(days=search_days)).strftime("%Y-%m-%d")
    end = (date + timedelta(days=search_days + 1)).strftime("%Y-%m-%d")

    def scenes_between(from_date, to_date):
        return (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterDate(from_date, to_date)
            .filterBounds(point)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_max))
            .map(mask_s2_clouds)
        )

    exact_start = (date - timedelta(days=1)).strftime("%Y-%m-%d")
    exact_end = (date + timedelta(days=2)).strftime("%Y-%m-%d")
    collection = scenes_between(exact_start, exact_end)

    if collection.size().getInfo() == 0:
        collection = scenes_between(start, end)

    image_count = collection.size().getInfo()
    if image_count == 0:
        return {"date": target_date, "satellite": "", "obs_date": "", "gap_days": "",
                "cloud_cover": "", **{f"{band}_gt": None for band in BANDS}}

    image = collection.sort("CLOUDY_PIXEL_PERCENTAGE").sort("system:time_start", opt_predecessor=True).first()
    obs_date = datetime.utcfromtimestamp(image.get("system:time_start").getInfo() / 1000).strftime("%Y-%m-%d")
    gap_days = abs((datetime.strptime(obs_date, "%Y-%m-%d") - date).days)

    scaled = image.select(list(BANDS.values())).multiply(0.0001).multiply(10000)
    statistics = scaled.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=point.buffer(radius_m),
        scale=SCALE,
        maxPixels=1_000_000,
        bestEffort=True,
    ).getInfo()

    return {
        "date": target_date,
        "obs_date": obs_date,
        "gap_days": gap_days,
        "satellite": satellite_name(image),
        "cloud_cover": image.get("CLOUDY_PIXEL_PERCENTAGE").getInfo(),
        "radius_m": radius_m,
        **{f"{band}_gt": round(float(statistics.get(sensor_band)), 3)
           if statistics.get(sensor_band) is not None else None
           for band, sensor_band in BANDS.items()},
    }


def main():
    args = parse_args()
    initialize_earth_engine(args.project, args.authenticate)

    point = ee.Geometry.Point([LON, LAT])
    dates = target_dates(args)
    rows = [sample_date(date, point, args.search_days, args.radius_m, args.cloud_max) for date in dates]

    table = pd.DataFrame(rows)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    print(f"Ground Truth guardado en {output}")
    print(f"Filas: {len(table)}; fechas validas: {table[['red_gt', 'green_gt', 'blue_gt', 'nir_gt']].notna().all(axis=1).sum()}")


if __name__ == "__main__":
    main()
