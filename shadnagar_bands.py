"""
Shadnagar: lee las bandas R, G, B y NIR de cada .zip en el punto objetivo y
calcula el RMSE frente al ground truth, con recalibración geométrica básica.

    python shadnagar_bands.py --zips-dir Imagenes/zips_entrada
    python shadnagar_bands.py --zips-dir Imagenes/zips_entrada --calibrar

Valor de cada banda = media de los píxeles a <= 30 m del punto de medida.
Ground truth = media de las filas del CSV (columnas red, green, blue, nir).
Lo que no se pueda calcular sale como NaN; el resto se calcula igualmente.

Recalibración geométrica (--calibrar):
1. En las imágenes de calibración se busca conjuntamente, dentro de +-search_m,
   el desplazamiento (dx este, dy norte) del punto de medida cuyo valor de
   bandas minimiza el error frente al GT (con búsqueda gruesa + fina,
   interpolación bilineal y penalización suave de distancia).
2. Se aplica esa traslación a todas las imágenes y se comparan los RMSE
   antes y después.
3. En la validación "dejando una fuera" (LOO), cada imagen se evalúa usando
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


def read_zip(zip_path, margin_m):
    """Metadatos y áreas de las 4 bandas de un zip (None si una banda falla)."""
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.namelist() if not m.endswith("/")]

    date = re.search(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})", zip_path.name)
    sat = re.search(r"(?<![A-Z0-9])S2([ABC])(?![A-Z0-9])",
                    (zip_path.name + " " + " ".join(members)).upper())
    item = {
        "zip": zip_path.name,
        "date": "-".join(date.groups()) if date else "",
        "satellite": f"S2{sat.group(1)}" if sat else "",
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


def rmse(vals):
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.sqrt(np.mean(arr ** 2))) if arr.size else np.nan


def joint_score(subset_items, dx, dy, radius_m, scale, ref, reg_weight=0.05, use_interp=True):
    """RMSE conjunto en un subconjunto de imágenes con penalización suave de distancia."""
    sq_diffs = []
    for it in subset_items:
        vals = values(it, dx, dy, radius_m, scale, use_interp=use_interp)
        for b in BANDS:
            if np.isfinite(vals[b]) and np.isfinite(ref[b]):
                sq_diffs.append((vals[b] - ref[b]) ** 2)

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
# Programa principal
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips-dir", default="Imagenes/zips_entrada")
    ap.add_argument("--gt", default="projects/shadnagar/ground_truth/shadnagar_gt_10dates.csv")
    ap.add_argument("--out", default="projects/shadnagar/output/shadnagar_zips_vs_gt.csv")
    ap.add_argument("--escala", type=float, default=10000.0,
                    help="Factor para pasar la imagen a las unidades del GT "
                         "(10000 si la imagen es reflectancia 0-1 y el GT está x10000).")
    ap.add_argument("--radio-m", type=float, default=30.0)
    ap.add_argument("--sat-map", help="CSV opcional date,satellite.")
    ap.add_argument("--calibrar", action="store_true",
                    help="Aplica una recalibración geométrica (traslación).")
    ap.add_argument("--buscar-m", type=float, default=150.0,
                    help="Radio de búsqueda del desplazamiento (m).")
    ap.add_argument("--calib-fechas", nargs="+", metavar="AAAA-MM-DD",
                    help="Fechas que se usan para calibrar (por defecto, todas).")
    args = ap.parse_args()

    zips = sorted(Path(args.zips_dir).glob("*.zip"))

    if not zips:
        raise SystemExit(f"No hay .zip en {Path(args.zips_dir).resolve()}")

    margin = args.radio_m + (args.buscar_m if args.calibrar else 0.0) + 20
    items = [read_zip(z, margin) for z in zips]

    if args.sat_map and Path(args.sat_map).is_file():
        mp = pd.read_csv(args.sat_map, dtype=str).fillna("")
        sat = dict(zip(mp["date"], mp["satellite"].str.upper().str.strip()))

        for it in items:
            it["satellite"] = it["satellite"] or sat.get(it["date"], "")

    has_gt = Path(args.gt).is_file()
    ref = load_gt(args.gt) if has_gt else {b: np.nan for b in BANDS}

    if not has_gt:
        print(f"AVISO: no existe el GT ({args.gt}); RMSE = NaN.")

    # Tabla sin calibrar.
    rows = []

    for it in items:
        row = {"zip": it["zip"], "date": it["date"], "satellite": it["satellite"]}
        row.update(values(it, 0.0, 0.0, args.radio_m, args.escala, use_interp=False))
        rows.append(row)

    df = pd.DataFrame(rows)

    for band in BANDS:
        df[f"gt_{band}"] = ref[band]
        df[f"err_{band}"] = df[band] - ref[band]

    df["usada_calibracion"] = False
    shown = ["zip", "satellite", *BANDS]
    result_before = metrics(df)

    if args.calibrar and has_gt and np.isfinite(list(ref.values())).any():
        dates = sorted(df["date"])
        calib_dates = set(args.calib_fechas) if args.calib_fechas else set(dates)
        unknown = calib_dates - set(dates)

        if unknown:
            print(f"AVISO: fechas de calibración sin imagen: {sorted(unknown)}")

        calib = [i for i, it in enumerate(items) if it["date"] in calib_dates]
        calib_items = [items[i] for i in calib]

        print(f"\nCalibración conjunta con {len(calib)} imágenes (búsqueda ±{args.buscar_m:g} m):")

        if calib_items:
            dx, dy, fit_rmse = fit_joint_offset(
                calib_items, ref, args.radio_m, args.escala, args.buscar_m
            )
            print(f"Corrección conjunta elegida: dx={dx:+.1f} m (este), "
                  f"dy={dy:+.1f} m (norte) (RMSE conjunto {fit_rmse:.1f})")

            for it, row in zip(items, df.index):
                vals = values(it, dx, dy, args.radio_m, args.escala, use_interp=True)

                for band in BANDS:
                    df.loc[row, f"{band}_sin_cal"] = df.loc[row, band]
                    df.loc[row, band] = vals[band]
                    df.loc[row, f"err_{band}_sin_cal"] = df.loc[row, f"err_{band}"]
                    df.loc[row, f"err_{band}"] = vals[band] - ref[band]

            # Validación dejando una fuera: reajusta usando el resto de imágenes.
            if len(calib) >= 3:
                for pos, idx in enumerate(calib):
                    train_items = [calib_items[j] for j in range(len(calib_items)) if j != pos]
                    odx, ody, _ = fit_joint_offset(
                        train_items, ref, args.radio_m, args.escala, args.buscar_m
                    )
                    vals = values(items[idx], odx, ody, args.radio_m, args.escala, use_interp=True)

                    for band in BANDS:
                        df.loc[idx, f"err_{band}_loo"] = vals[band] - ref[band]

            df["usada_calibracion"] = [i in calib for i in range(len(items))]
            df["corr_dx_m"], df["corr_dy_m"] = dx, dy
        else:
            print("AVISO: no hay imágenes de calibración; no se aplica corrección.")

    print()
    print(df[shown].round(1).to_string(index=False))
    print("\nGT (media):", {b: round(v, 1) for b, v in ref.items()})

    if "corr_dx_m" in df:
        show("RMSE SIN calibración (todas)", result_before)
        show("RMSE CON calibración (todas)", metrics(df))
        test = df[~df["usada_calibracion"]]

        if len(test):
            show(f"RMSE SIN calibración (solo {len(test)} no usadas para calibrar)",
                 metrics(test, "_sin_cal"))
            show(f"RMSE CON calibración (solo {len(test)} no usadas para calibrar)",
                 metrics(test))

        if "err_red_loo" in df:
            show("RMSE CON calibración, dejando una imagen fuera cada vez "
                 "(la cifra más honesta)", metrics(df.loc[df["err_red_loo"].notna()], "_loo"))

        result = metrics(df)
    else:
        result = result_before
        show("RMSE", result)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    pd.DataFrame([result]).to_csv(out.with_name(out.stem + "_metrics.csv"), index=False)
    print(f"\nGuardado en {out}")


if __name__ == "__main__":
    main()
