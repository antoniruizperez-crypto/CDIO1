"""
Shadnagar: lee las bandas R, G, B y NIR de cada .zip en el punto objetivo y
calcula el RMSE frente al ground truth, con recalibración geométrica básica.

    python shadnagar_bands.py --zips-dir Imagenes/zips_entrada
    python shadnagar_bands.py --zips-dir Imagenes/zips_entrada --calibrar

Valor de cada banda = media de los píxeles a <= 30 m del punto de medida.
Ground truth = media de las filas del CSV (columnas red, green, blue, nir).
Lo que no se pueda calcular sale como NaN; el resto se calcula igualmente.

Recalibración geométrica y radiométrica (--calibrar):
1. En las imágenes de calibración se busca conjuntamente, dentro de +-search_m,
   el desplazamiento (dx este, dy norte) del punto de medida cuyo valor de
   bandas minimiza el error frente al GT (con búsqueda gruesa + fina,
   interpolación bilineal y penalización suave de distancia).
2. Se ajusta una transformación lineal por banda entre observaciones y GT.
3. Se aplica esa corrección espacial y radiométrica a todas las imágenes.
4. En la validación "dejando una fuera" (LOO), cada imagen se evalúa usando
   la traslación reajustada únicamente con el resto de imágenes de calibración.
"""

import argparse
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as warp
from rasterio.windows import Window

LAT, LON = 17.034261, 78.183078
BANDS = {"red": "B04", "green": "B03", "blue": "B02", "nir": "B08"}


# ---------------------------------------------------------------------------
# Lectura
# ---------------------------------------------------------------------------

def find_member(members, code):
    """Archivo del zip que corresponde a la banda (prefiere el de 10 m)."""
    found = [
        m for m in members
        if m.lower().endswith((".tif", ".tiff", ".jp2"))
        and re.search(rf"(?<![A-Za-z0-9]){code}(?![0-9A-Za-z])", Path(m).name)
        and "true_color" not in m.lower()
    ]
    return min(found, key=lambda m: ("10m" not in m.lower(), len(m))) if found else None


def load_area(zip_path, member, margin_m):
    """Píxeles a +-margin_m del objetivo: (datos, x_centros, y_centros, x, y)."""
    with rasterio.open(f"/vsizip/{zip_path.resolve().as_posix()}/{member}") as src:
        x, y = (v[0] for v in warp("EPSG:4326", src.crs, [LON], [LAT]))
        row, col = src.index(x, y)

        if not (0 <= row < src.height and 0 <= col < src.width):
            raise ValueError("el objetivo cae fuera de la imagen")

        n = int(np.ceil(margin_m / abs(src.transform.a))) + 1
        r0, c0 = max(row - n, 0), max(col - n, 0)
        r1, c1 = min(row + n + 1, src.height), min(col + n + 1, src.width)
        data = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(float)
        rr, cc = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
        px, py = rasterio.transform.xy(src.transform, rr.ravel(), cc.ravel())

        return data, np.array(px).reshape(data.shape), np.array(py).reshape(data.shape), x, y


def mean_at(area, cx, cy, radius_m):
    """Media de los píxeles a <= radius_m del punto (cx, cy); NaN si no hay datos."""
    data, px, py = area
    dist = np.hypot(px - cx, py - cy)
    near = (dist <= radius_m) & np.isfinite(data)

    if near.any():
        return float(data[near].mean())

    # Ningún centro de píxel dentro del radio: se usa el más cercano.
    nearest = np.where(np.isfinite(data), dist, np.inf)
    return float(data.flat[nearest.argmin()]) if np.isfinite(nearest).any() else np.nan


def bilinear_at(area, cx, cy):
    """Interpolación bilineal en (cx, cy) sobre los centros de píxel (px, py)."""
    data, px, py = area
    xs = np.unique(np.round(px[0, :], 6))
    ys = np.unique(np.round(py[:, 0], 6))
    if xs.size < 2 or ys.size < 2:
        return np.nan

    if ys[0] > ys[-1]:
        ys_asc = ys[::-1]
        grid = data[::-1, :]
    else:
        ys_asc = ys
        grid = data

    if not (xs[0] <= cx <= xs[-1] and ys_asc[0] <= cy <= ys_asc[-1]):
        return np.nan

    ix = int(np.clip(np.searchsorted(xs, cx) - 1, 0, xs.size - 2))
    iy = int(np.clip(np.searchsorted(ys_asc, cy) - 1, 0, ys_asc.size - 2))

    x0, x1 = xs[ix], xs[ix + 1]
    y0, y1 = ys_asc[iy], ys_asc[iy + 1]
    tx = 0.0 if x1 == x0 else float(np.clip((cx - x0) / (x1 - x0), 0.0, 1.0))
    ty = 0.0 if y1 == y0 else float(np.clip((cy - y0) / (y1 - y0), 0.0, 1.0))

    v00, v10 = grid[iy, ix], grid[iy, ix + 1]
    v01, v11 = grid[iy + 1, ix], grid[iy + 1, ix + 1]
    vals = np.array([v00, v10, v01, v11], dtype=float)
    if not np.all(np.isfinite(vals)):
        return float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan

    top = v00 * (1.0 - tx) + v10 * tx
    bot = v01 * (1.0 - tx) + v11 * tx
    return float(top * (1.0 - ty) + bot * ty)


def detect_satellite(zip_path, members):
    """Extrae S2A/B/C del nombre del ZIP o de sus miembros."""
    text = f"{zip_path.name} {' '.join(members)}".upper()
    match = re.search(r"(?<![A-Z0-9])S2([ABC])(?![A-Z0-9])", text)
    return f"S2{match.group(1)}" if match else ""


def read_zip(zip_path, margin_m):
    """Metadatos y áreas de las 4 bandas de un zip (None si una banda falla)."""
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.namelist() if not m.endswith("/")]

    date = re.search(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})", zip_path.name)
    sat = detect_satellite(zip_path, members)
    item = {
        "zip": zip_path.name,
        "date": "-".join(date.groups()) if date else "",
        "satellite": sat,
        "areas": {},
    }

    for name, code in BANDS.items():
        member = find_member(members, code)

        if member is None:
            print(f"    {zip_path.name}: no se encuentra la banda {name} ({code})")
            continue

        try:
            data, px, py, x, y = load_area(zip_path, member, margin_m)
            item["areas"][name] = (data, px, py)
            item["x"], item["y"] = x, y
        except Exception as error:
            print(f"    {zip_path.name}: error en {name}: {error}")

    return item


def values(item, dx, dy, radius_m, scale, use_interp=False):
    """Valor de las 4 bandas en el punto de medida desplazado (dx, dy) metros."""
    out = {}
    cx, cy = item.get("x", np.nan) + dx, item.get("y", np.nan) + dy

    for name in BANDS:
        if name in item["areas"] and np.isfinite(cx) and np.isfinite(cy):
            val = bilinear_at(item["areas"][name], cx, cy) if use_interp else np.nan
            if not np.isfinite(val):
                val = mean_at(item["areas"][name], cx, cy, radius_m)
            out[name] = scale * val
        else:
            out[name] = np.nan

    return out


# ---------------------------------------------------------------------------
# Ground truth, errores y calibración
# ---------------------------------------------------------------------------

def load_gt(path):
    """Media por banda del CSV del GT (nombres de columna sin distinguir mayúsculas)."""
    gt = pd.read_csv(path, sep=None, engine="python")
    gt.columns = [c.strip().lower() for c in gt.columns]
    aliases = {"red": ["red", "rojo", "b04"], "green": ["green", "verde", "b03"],
               "blue": ["blue", "azul", "b02"], "nir": ["nir", "b08"]}
    ref = {}

    for band, names in aliases.items():
        col = next((c for c in gt.columns if c.removesuffix("_gt") in names), None)
        ref[band] = float(pd.to_numeric(gt[col], errors="coerce").mean()) if col else np.nan

    return ref


def load_gt_by_date(path):
    """Lee el GT completo y prepara sus fechas para asociarlo a cada imagen."""
    gt = pd.read_csv(path, sep=None, engine="python")
    gt.columns = [c.strip().lower() for c in gt.columns]

    date_column = next((c for c in gt.columns if c in ("date", "fecha", "target_date")), None)
    if date_column:
        gt["_date"] = pd.to_datetime(gt[date_column], errors="coerce")
    else:
        gt["_date"] = pd.NaT

    aliases = {"red": ["red_gt", "rojo_gt", "b04_gt", "red"],
               "green": ["green_gt", "verde_gt", "b03_gt", "green"],
               "blue": ["blue_gt", "azul_gt", "b02_gt", "blue"],
               "nir": ["nir_gt", "b08_gt", "nir"]}

    for band, names in aliases.items():
        column = next((c for c in gt.columns if c in names), None)
        gt[f"_{band}"] = pd.to_numeric(gt[column], errors="coerce") if column else np.nan

    return gt


def reference_for_item(item, gt, max_days):
    """Asigna a cada imagen el GT válido más cercano por fecha."""
    if gt["_date"].notna().sum() == 0:
        return {band: float(gt[f"_{band}"].mean()) for band in BANDS}

    image_date = pd.Timestamp(item["date"])
    if pd.isna(image_date):
        return {band: float(gt[f"_{band}"].mean()) for band in BANDS}

    dated = gt[gt["_date"].notna()].copy()
    nearest = dated.iloc[(dated["_date"] - image_date).abs().argsort()[0]]
    gap_days = int(abs((nearest["_date"] - image_date).days))

    if gap_days > max_days:
        return {band: np.nan for band in BANDS}

    return {band: float(nearest[f"_{band}"]) for band in BANDS}


def rmse(vals):
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.sqrt(np.mean(arr ** 2))) if arr.size else np.nan


def joint_score(subset_items, dx, dy, radius_m, scale, ref, reg_weight=0.05, use_interp=True):
    """RMSE conjunto en un subconjunto de imágenes con penalización suave de distancia."""
    sq_diffs = []
    for it in subset_items:
        vals = values(it, dx, dy, radius_m, scale, use_interp=use_interp)
        reference = it.get("gt", ref)
        for b in BANDS:
            if np.isfinite(vals[b]) and np.isfinite(reference[b]):
                sq_diffs.append((vals[b] - reference[b]) ** 2)

    if not sq_diffs:
        return np.inf

    base_rmse = float(np.sqrt(np.mean(sq_diffs)))
    penalty = reg_weight * (np.hypot(dx, dy) / 10.0)
    return base_rmse + penalty


def fit_joint_offset(subset_items, ref, radius_m, scale, search_m, coarse_step=20.0, fine_step=5.0):
    """Busca (dx, dy) óptimo conjunto en dos etapas (gruesa + fina)."""
    if not subset_items:
        return 0.0, 0.0, np.nan

    coarse_steps = np.arange(-search_m, search_m + coarse_step / 2, coarse_step)
    best_score, best_dx, best_dy = np.inf, 0.0, 0.0

    for dy in coarse_steps:
        for dx in coarse_steps:
            sc = joint_score(subset_items, dx, dy, radius_m, scale, ref, use_interp=False)
            if sc < best_score - 1e-9 or (
                abs(sc - best_score) <= 1e-9 and np.hypot(dx, dy) < np.hypot(best_dx, best_dy)
            ):
                best_score, best_dx, best_dy = sc, float(dx), float(dy)

    fine_steps = np.arange(-coarse_step, coarse_step + fine_step / 2, fine_step)
    f_best_score, f_best_dx, f_best_dy = best_score, best_dx, best_dy

    for ody in fine_steps:
        for odx in fine_steps:
            cdx = float(np.clip(best_dx + odx, -search_m, search_m))
            cdy = float(np.clip(best_dy + ody, -search_m, search_m))
            sc = joint_score(subset_items, cdx, cdy, radius_m, scale, ref, use_interp=True)
            if sc < f_best_score - 1e-9 or (
                abs(sc - f_best_score) <= 1e-9 and np.hypot(cdx, cdy) < np.hypot(f_best_dx, f_best_dy)
            ):
                f_best_score, f_best_dx, f_best_dy = sc, cdx, cdy

    raw_rmse = joint_score(subset_items, f_best_dx, f_best_dy, radius_m, scale, ref,
                           reg_weight=0.0, use_interp=True)
    return f_best_dx, f_best_dy, raw_rmse


def fit_radiometric(items, dx, dy, radius_m, scale):
    """Ajusta una transformación lineal observación -> GT para cada banda."""
    coefficients = {}

    for band in BANDS:
        observed = []
        expected = []

        for item in items:
            values_by_band = values(item, dx, dy, radius_m, scale, use_interp=True)
            observed_value = values_by_band[band]
            gt_value = item["gt"][band]

            if np.isfinite(observed_value) and np.isfinite(gt_value):
                observed.append(observed_value)
                expected.append(gt_value)

        if len(observed) >= 2:
            matrix = np.vstack([observed, np.ones(len(observed))]).T
            slope, intercept = np.linalg.lstsq(matrix, expected, rcond=None)[0]
            if np.isfinite(slope) and np.isfinite(intercept):
                coefficients[band] = (float(slope), float(intercept))

    return coefficients


def apply_radiometric(values_by_band, coefficients):
    """Aplica la calibración lineal únicamente a bandas con coeficientes válidos."""
    calibrated = {}

    for band, value in values_by_band.items():
        if band in coefficients and np.isfinite(value):
            slope, intercept = coefficients[band]
            calibrated[band] = slope * value + intercept
        else:
            calibrated[band] = value

    return calibrated


def metrics(table, suffix=""):
    """RMSE por banda, global y por satélite a partir de las columnas err_*."""
    errs = [f"err_{b}{suffix}" for b in BANDS]
    result = {f"RMSE_{b}": rmse(table[f"err_{b}{suffix}"]) for b in BANDS}
    result["RMSE_global"] = rmse(table[errs].to_numpy())

    for sat in ("S2A", "S2B", "S2C"):
        sub = table[table["satellite"] == sat]
        result[f"RMSE_{sat}"] = rmse(sub[errs].to_numpy())
        result[f"n_{sat}"] = len(sub)

    return result


def show(title, result):
    print(f"\n=== {title} ===")

    for key, value in result.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")


# ---------------------------------------------------------------------------
# Preparación de datos
# ---------------------------------------------------------------------------

def build_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zips-dir", default="Imagenes/zips_entrada")
    parser.add_argument("--gt", default="projects/shadnagar/ground_truth/shadnagar_gt_10dates.csv")
    parser.add_argument(
        "--gt-max-days",
        type=int,
        default=365,
        help="Máximo de días entre una imagen y su GT temporal más cercano.",
    )
    parser.add_argument("--out", default="projects/shadnagar/output/shadnagar_zips_vs_gt.csv")
    parser.add_argument(
        "--escala",
        type=float,
        default=10000.0,
        help="Factor para pasar la imagen a las unidades del GT "
             "(10000 si la imagen es reflectancia 0-1 y el GT está x10000).",
    )
    parser.add_argument("--radio-m", type=float, default=30.0)
    parser.add_argument("--sat-map", help="CSV opcional date,satellite.")
    parser.add_argument(
        "--calibrar",
        action="store_true",
        help="Aplica una recalibración geométrica (traslación).",
    )
    parser.add_argument(
        "--buscar-m",
        type=float,
        default=150.0,
        help="Radio de búsqueda del desplazamiento (m).",
    )
    parser.add_argument(
        "--calib-fechas",
        nargs="+",
        metavar="AAAA-MM-DD",
        help="Fechas que se usan para calibrar (por defecto, todas).",
    )
    return parser.parse_args()


def load_inputs(args):
    zips = sorted(Path(args.zips_dir).glob("*.zip"))
    if not zips:
        raise SystemExit(f"No hay .zip en {Path(args.zips_dir).resolve()}")

    margin = args.radio_m + (args.buscar_m if args.calibrar else 0.0) + 20
    items = [read_zip(zip_path, margin) for zip_path in zips]

    manifest_path = Path("Imagenes/registro_descargas.csv")

    if args.sat_map and Path(args.sat_map).is_file():
        mapping_table = pd.read_csv(args.sat_map, dtype=str).fillna("")
        satellite_mapping = dict(zip(
            mapping_table["date"],
            mapping_table["satellite"].str.upper().str.strip(),
        ))
        for item in items:
            item["satellite"] = item["satellite"] or satellite_mapping.get(item["date"], "")

    if manifest_path.is_file():
        manifest = pd.read_csv(manifest_path, dtype=str).fillna("")
        zip_mapping = dict(zip(manifest["zip"], manifest["satellite"].str.upper()))
        date_mapping = dict(zip(manifest["date"], manifest["satellite"].str.upper()))

        for item in items:
            item["satellite"] = (
                item["satellite"]
                or zip_mapping.get(item["zip"], "")
                or date_mapping.get(item["date"], "")
            )

    gt_path = Path(args.gt)
    has_gt = gt_path.is_file()

    if has_gt:
        ref = load_gt(gt_path)
        gt_by_date = load_gt_by_date(gt_path)
        for item in items:
            item["gt"] = reference_for_item(item, gt_by_date, args.gt_max_days)
    else:
        ref = {band: np.nan for band in BANDS}
        gt_by_date = None
        for item in items:
            item["gt"] = ref.copy()
        print(f"AVISO: no existe el GT ({args.gt}); RMSE = NaN.")

    return items, ref, has_gt


def build_initial_table(items, ref, scale, radius_m):
    rows = []

    for item in items:
        row = {
            "zip": item["zip"],
            "date": item["date"],
            "satellite": item["satellite"],
        }
        row.update(values(item, 0.0, 0.0, radius_m, scale, use_interp=False))
        rows.append(row)

    table = pd.DataFrame(rows)

    for position, item in enumerate(items):
        for band in BANDS:
            table.loc[position, f"gt_{band}"] = item["gt"][band]
            table.loc[position, f"err_{band}"] = table.loc[position, band] - item["gt"][band]

    table["usada_calibracion"] = False
    return table


# ---------------------------------------------------------------------------
# Calibración y evaluación
# ---------------------------------------------------------------------------

def apply_joint_calibration(table, items, ref, args):
    dates = sorted(table["date"])
    calibration_dates = set(args.calib_fechas) if args.calib_fechas else set(dates)
    unknown_dates = calibration_dates - set(dates)

    if unknown_dates:
        print(f"AVISO: fechas de calibración sin imagen: {sorted(unknown_dates)}")

    calibration_positions = [
        position
        for position, item in enumerate(items)
        if item["date"] in calibration_dates
    ]
    calibration_items = [items[position] for position in calibration_positions]

    print(
        f"\nCalibración conjunta con {len(calibration_items)} imágenes "
        f"(búsqueda ±{args.buscar_m:g} m):"
    )

    if not calibration_items:
        print("AVISO: no hay imágenes de calibración; no se aplica corrección.")
        return False

    dx, dy, fitted_rmse = fit_joint_offset(
        calibration_items,
        ref,
        args.radio_m,
        args.escala,
        args.buscar_m,
    )
    print(
        f"Corrección conjunta elegida: dx={dx:+.1f} m (este), "
        f"dy={dy:+.1f} m (norte) (RMSE conjunto {fitted_rmse:.1f})"
    )

    coefficients = fit_radiometric(
        calibration_items,
        dx,
        dy,
        args.radio_m,
        args.escala,
    )
    for band, (slope, intercept) in coefficients.items():
        table[f"cal_{band}_slope"] = slope
        table[f"cal_{band}_intercept"] = intercept
        print(f"Corrección radiométrica {band}: valor_calibrado = "
              f"{slope:.6f} * valor + {intercept:.1f}")

    for item, row_position in zip(items, table.index):
        calibrated_values = apply_radiometric(
            values(
                item,
                dx,
                dy,
                args.radio_m,
                args.escala,
                use_interp=True,
            ),
            coefficients,
        )

        for band in BANDS:
            table.loc[row_position, f"{band}_sin_cal"] = table.loc[row_position, band]
            table.loc[row_position, band] = calibrated_values[band]
            table.loc[row_position, f"err_{band}_sin_cal"] = table.loc[row_position, f"err_{band}"]
            table.loc[row_position, f"err_{band}"] = calibrated_values[band] - item["gt"][band]

    apply_leave_one_out_validation(
        table,
        items,
        calibration_positions,
        ref,
        args,
    )

    table["usada_calibracion"] = [
        position in calibration_positions
        for position in range(len(items))
    ]
    table["corr_dx_m"] = dx
    table["corr_dy_m"] = dy
    return True


def apply_leave_one_out_validation(table, items, calibration_positions, ref, args):
    if len(calibration_positions) < 3:
        return

    calibration_items = [items[position] for position in calibration_positions]

    for left_out_position, item_position in enumerate(calibration_positions):
        training_items = [
            item
            for position, item in enumerate(calibration_items)
            if position != left_out_position
        ]
        dx, dy, _ = fit_joint_offset(
            training_items,
            ref,
            args.radio_m,
            args.escala,
            args.buscar_m,
        )
        loo_coefficients = fit_radiometric(
            training_items,
            dx,
            dy,
            args.radio_m,
            args.escala,
        )
        loo_values = apply_radiometric(
            values(
                items[item_position],
                dx,
                dy,
                args.radio_m,
                args.escala,
                use_interp=True,
            ),
            loo_coefficients,
        )

        for band in BANDS:
            table.loc[item_position, f"err_{band}_loo"] = (
                loo_values[band] - items[item_position]["gt"][band]
            )


# ---------------------------------------------------------------------------
# Presentación y guardado
# ---------------------------------------------------------------------------

def show_results(table, result_before, calibration_applied):
    shown_columns = ["zip", "satellite", *BANDS]
    print()
    print(table[shown_columns].round(1).to_string(index=False))

    if calibration_applied:
        show("RMSE SIN calibración (todas)", result_before)
        show("RMSE CON calibración (todas)", metrics(table))

        not_calibration_images = table[~table["usada_calibracion"]]
        if len(not_calibration_images):
            show(
                f"RMSE SIN calibración (solo {len(not_calibration_images)} no usadas para calibrar)",
                metrics(not_calibration_images, "_sin_cal"),
            )
            show(
                f"RMSE CON calibración (solo {len(not_calibration_images)} no usadas para calibrar)",
                metrics(not_calibration_images),
            )

        loo_columns = [f"err_{band}_loo" for band in BANDS]
        if all(column in table for column in loo_columns):
            loo_table = table[table[loo_columns[0]].notna()]
            show(
                "RMSE CON calibración, dejando una imagen fuera cada vez "
                "(la cifra más honesta)",
                metrics(loo_table, "_loo"),
            )

        return metrics(table)

    show("RMSE", result_before)
    return result_before


def save_results(table, result, output_path):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    metrics_path = output.with_name(output.stem + "_metrics.csv")
    pd.DataFrame([result]).to_csv(metrics_path, index=False)
    print(f"\nGuardado en {output}")


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------

def main():
    args = build_arguments()
    items, ref, has_gt = load_inputs(args)

    table = build_initial_table(items, ref, args.escala, args.radio_m)
    result_before = metrics(table)

    calibration_applied = False
    if args.calibrar and has_gt and np.isfinite(list(ref.values())).any():
        calibration_applied = apply_joint_calibration(table, items, ref, args)

    print("\nGT (media):", {band: round(value, 1) for band, value in ref.items()})
    result = show_results(table, result_before, calibration_applied)
    save_results(table, result, args.out)


if __name__ == "__main__":
    main()