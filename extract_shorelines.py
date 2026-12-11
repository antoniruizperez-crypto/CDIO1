import argparse
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

import shoreline_utils as s_utils
import utils

SHADNAGAR_LAT = 17.034261
SHADNAGAR_LON = 78.183078

BAND_CODES = {
    "red": "B04",
    "green": "B03",
    "blue": "B02",
    "nir": "B08",
}


def detect_satellite(text: str) -> str:
    txt = (text or "").upper()
    if "S2A" in txt or "2A" in txt:
        return "S2A"
    if "S2B" in txt or "2B" in txt:
        return "S2B"
    if "S2C" in txt or "2C" in txt:
        return "S2C"
    match = re.search(r"\bS2([ABC])\b", txt)
    if match:
        return f"S2{match.group(1)}"
    return "UNKNOWN"


def extract_date_from_name(name: str) -> str:
    dt = s_utils.extract_date(name)
    if dt is not None:
        return dt.isoformat()
    match = re.search(r"(\d{4})[-_]?(\d{2})[-_]?(\d{2})", name)
    if match:
        return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    return name[:10]


def crop_jp2_from_zip(
    zip_path: Path,
    member_name: str,
    out_tif: Path,
    lat: float,
    lon: float,
    buffer_deg: float = 0.004,
):
    vsi_path = f"/vsizip/{zip_path.resolve()}/{member_name}"
    with rasterio.open(vsi_path) as src:
        minx, miny, maxx, maxy = transform_bounds(
            "EPSG:4326",
            src.crs,
            lon - buffer_deg,
            lat - buffer_deg,
            lon + buffer_deg,
            lat + buffer_deg,
        )
        win = from_bounds(minx, miny, maxx, maxy, transform=src.transform)
        data = src.read(1, window=win)
        win_transform = src.window_transform(win)
        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            height=data.shape[0],
            width=data.shape[1],
            transform=win_transform,
            count=1,
        )
        out_tif.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(data, 1)


def compute_rmse(errors: np.ndarray) -> float:
    clean = np.asarray(errors, dtype=np.float64)
    clean = clean[~np.isnan(clean)]
    if clean.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(clean ** 2)))


def run_pipeline(
    zips_dir: str = "Imagenes/zips_entrada",
    gt_path: str = "projects/shadnagar/ground_truth/shadnagar_gt_10dates.csv",
    out_csv: str = "projects/shadnagar/output/shadnagar_zips_vs_gt.csv",
    lat: float = SHADNAGAR_LAT,
    lon: float = SHADNAGAR_LON,
    value_col_suffix: str = "3x3",
):
    zips_path = Path(zips_dir)
    if not zips_path.exists() and Path("zips_entrada").exists():
        zips_path = Path("zips_entrada")

    zip_files = sorted(zips_path.glob("*.zip"))
    if not zip_files:
        raise FileNotFoundError(f"No se encontraron archivos .zip en: {zips_path.resolve()}")

    crops_dir = Path(out_csv).parent / "cropped_bands"
    crops_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for zp in zip_files:
        obs_date = extract_date_from_name(zp.name)
        sat = detect_satellite(zp.name)
        band_tifs = {}

        with zipfile.ZipFile(zp, "r") as zf:
            members = [m for m in zf.namelist() if not m.endswith("/")]
            if zp == zip_files[0]:
                print(f"[DIAG] Ejemplo de archivos en {zp.name}: {members[:10]}")
            if sat == "UNKNOWN":
                sat = detect_satellite(" ".join(members[:20]))
            for b_name, b_code in BAND_CODES.items():
                b_low = b_name.lower()
                c_low = b_code.lower()
                matches = [
                    m for m in members
                    if (f"_{b_code}_10m.jp2" in m.upper() or f"_{b_code}_" in m.upper())
                    and m.lower().endswith((".jp2", ".tif", ".tiff"))
                ]
                if not matches:
                    matches = [
                        m for m in members
                        if (re.search(rf"(^|[_\-]){c_low}([_\-]|\.)", Path(m).stem.lower())
                            or re.search(rf"(^|[_\-]){b_low}([_\-]|\.)", Path(m).stem.lower()))
                        and m.lower().endswith((".jp2", ".tif", ".tiff"))
                    ]
                if matches:
                    if sat == "UNKNOWN":
                        sat = detect_satellite(matches[0])
                    out_tif = crops_dir / f"{obs_date}_{sat}_{b_name}.tif"
                    crop_jp2_from_zip(zp, matches[0], out_tif, lat, lon)
                    band_tifs[b_name] = str(out_tif)

        extracted = utils.extract_center_bands(band_tifs, lat, lon) or {}
        if zp == zip_files[0]:
            print(f"[DIAG] Claves devueltas por utils.extract_center_bands: {extracted}")

        # Respaldo directo sobre los GeoTIFF recortados si utils devuelve NaN o faltan claves
        for b_name, tif_path in band_tifs.items():
            c_key = f"{b_name}_{value_col_suffix}"
            if extracted.get(c_key) is None or pd.isna(extracted.get(c_key)):
                try:
                    with rasterio.open(tif_path) as rds:
                        arr = rds.read(1).astype(np.float64)
                        if rds.nodata is not None:
                            arr[arr == rds.nodata] = np.nan
                        if arr.size > 0:
                            r_idx, c_idx = rds.index(lon, lat)
                            r0, r1 = max(0, r_idx - 1), min(arr.shape[0], r_idx + 2)
                            c0, c1 = max(0, c_idx - 1), min(arr.shape[1], c_idx + 2)
                            win_arr = arr[r0:r1, c0:c1]
                            val = float(np.nanmean(win_arr)) if win_arr.size > 0 and not np.all(np.isnan(win_arr)) else float(np.nanmean(arr))
                            extracted[c_key] = val
                except Exception as exc:
                    if zp == zip_files[0]:
                        print(f"[DIAG] Error respaldo {b_name}: {exc}")

        rows.append({
            "zip_file": zp.name,
            "date": obs_date,
            "satellite": sat,
            **extracted,
        })

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

    gt_file = Path(gt_path)
    if not gt_file.exists():
        raise FileNotFoundError(f"No se encontró el archivo de ground truth en: {gt_file.resolve()}")

    gt_df = pd.read_csv(gt_file)
    gt_df["date"] = pd.to_datetime(gt_df["date"]).dt.strftime("%Y-%m-%d")

    merged = pd.merge(df, gt_df, on="date", how="outer", suffixes=("", "_gt"))
    if "satellite_gt" in merged.columns:
        merged["satellite"] = merged["satellite"].replace("UNKNOWN", np.nan).fillna(merged["satellite_gt"])
        merged = merged.drop(columns=["satellite_gt"])

    # Si no hay coincidencia exacta de fechas entre los zips y el ground truth,
    # emparejar fila a fila (o por satélite) para poder calcular el RMSE
    gt_band_cols = [f"{b}_gt" for b in ["red", "green", "blue", "nir"] if f"{b}_gt" in merged.columns]
    if gt_band_cols and merged[gt_band_cols].notna().sum().sum() == 0 and len(df) > 0 and len(gt_df) > 0:
        gt_aligned = gt_df.sort_values("date").reset_index(drop=True)
        df_aligned = df.sort_values("date").reset_index(drop=True)
        n_rows = max(len(df_aligned), len(gt_aligned))
        merged = pd.concat(
            [
                df_aligned.reindex(range(n_rows)),
                gt_aligned.reindex(range(n_rows)).add_suffix("_gt"),
            ],
            axis=1,
        )
        if "date_gt" in merged.columns:
            merged["gt_date"] = merged["date_gt"]
            merged = merged.drop(columns=["date_gt"])
        if "satellite_gt" in merged.columns:
            merged["satellite"] = merged["satellite"].replace("UNKNOWN", np.nan).fillna(merged["satellite_gt"])
            merged = merged.drop(columns=["satellite_gt"])

    print(f"[DIAG] Zips procesados: {len(df)} | Filas ground truth: {len(gt_df)} | Filas combinadas: {len(merged)}")
    for b in ["red", "green", "blue", "nir"]:
        c_pred = f"{b}_{value_col_suffix}"
        c_gt = f"{b}_gt"
        n_pred = merged[c_pred].notna().sum() if c_pred in merged.columns else 0
        n_gt = merged[c_gt].notna().sum() if c_gt in merged.columns else 0
        print(f"[DIAG] {b}: {c_pred} no-nulos={n_pred}, {c_gt} no-nulos={n_gt}")

    bands = ["red", "green", "blue", "nir"]
    for b in bands:
        pred_col = f"{b}_{value_col_suffix}"
        gt_col = f"{b}_gt"
        if pred_col in merged.columns and gt_col in merged.columns:
            merged[f"err_{b}"] = merged[pred_col] - merged[gt_col]
            merged[f"sq_err_{b}"] = merged[f"err_{b}"] ** 2

    rmse_red = compute_rmse(merged["err_red"].values) if "err_red" in merged.columns else float("nan")
    rmse_green = compute_rmse(merged["err_green"].values) if "err_green" in merged.columns else float("nan")
    rmse_blue = compute_rmse(merged["err_blue"].values) if "err_blue" in merged.columns else float("nan")
    rmse_nir = compute_rmse(merged["err_nir"].values) if "err_nir" in merged.columns else float("nan")

    err_cols = [f"err_{b}" for b in bands if f"err_{b}" in merged.columns]

    def sat_rmse(sat_code: str) -> float:
        sub = merged[merged["satellite"].astype(str).str.upper() == sat_code.upper()]
        if sub.empty or not err_cols:
            return float("nan")
        vals = sub[err_cols].to_numpy(dtype=np.float64).ravel()
        return compute_rmse(vals)

    rmse_2a = sat_rmse("S2A")
    rmse_2b = sat_rmse("S2B")
    rmse_2c = sat_rmse("S2C")

    if err_cols:
        global_vals = merged[err_cols].to_numpy(dtype=np.float64).ravel()
        rmse_global = compute_rmse(global_vals)
    else:
        rmse_global = float("nan")

    metrics_summary = {
        "RMSE_red": rmse_red,
        "RMSE_green": rmse_green,
        "RMSE_blue": rmse_blue,
        "RMSE_nir": rmse_nir,
        "RMSE_2A": rmse_2a,
        "RMSE_2B": rmse_2b,
        "RMSE_2C": rmse_2c,
        "RMSE_global": rmse_global,
    }

    for k, v in metrics_summary.items():
        merged[k] = v

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)

    metrics_csv_path = out_path.parent / f"{out_path.stem}_metrics.csv"
    pd.DataFrame([metrics_summary]).to_csv(metrics_csv_path, index=False)

    print("=== MÉTRICAS RMSE ===")
    for k, v in metrics_summary.items():
        print(f"{k}: {v:.6f}")
    print(f"\nCSV comparativo guardado en: {out_path}")
    print(f"CSV de métricas guardado en: {metrics_csv_path}")
    return merged, metrics_summary


def main():
    parser = argparse.ArgumentParser(
        description="Procesa los .zip de Imagenes/zips_entrada con utils.py, compara con ground truth y calcula RMSE."
    )
    parser.add_argument("--zips-dir", default="Imagenes/zips_entrada", help="Carpeta con los 10 .zip")
    parser.add_argument("--gt", default="projects/shadnagar/ground_truth/shadnagar_gt_10dates.csv", help="CSV de ground truth")
    parser.add_argument("--out", default="projects/shadnagar/output/shadnagar_zips_vs_gt.csv", help="CSV de salida")
    parser.add_argument("--lat", type=float, default=SHADNAGAR_LAT)
    parser.add_argument("--lon", type=float, default=SHADNAGAR_LON)
    parser.add_argument("--stat", choices=["center", "3x3"], default="3x3", help="Valor de utils.py a comparar (center o 3x3)")
    args = parser.parse_args()

    run_pipeline(
        zips_dir=args.zips_dir,
        gt_path=args.gt,
        out_csv=args.out,
        lat=args.lat,
        lon=args.lon,
        value_col_suffix=args.stat,
    )


if __name__ == "__main__":
    main()