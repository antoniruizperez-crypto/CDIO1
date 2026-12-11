import os
import rasterio
import matplotlib.pyplot as plt
import sys
import numpy as np
from pyproj import Transformer


def infer_utm_epsg(lon, lat):
    """Infiere EPSG UTM WGS84 a partir de longitud y latitud."""
    zone = int((lon + 180) // 6) + 1
    return 32600 + zone if lat >= 0 else 32700 + zone


def utm_from_pixel(transform, row, col, src_crs, utm_epsg=None):
    """Convierte una fila/columna de un raster a coordenadas UTM (este, norte)."""
    x, y = rasterio.transform.xy(transform, row, col)

    if src_crs is None:
        raise ValueError("El GeoTIFF no contiene CRS; no pueden calcularse coordenadas UTM.")

    to_wgs84 = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
    lon, lat = to_wgs84.transform(x, y)

    target_epsg = utm_epsg or infer_utm_epsg(lon, lat)
    to_utm = Transformer.from_crs(src_crs, f"EPSG:{target_epsg}", always_xy=True)
    east, north = to_utm.transform(x, y)
    return east, north, lon, lat, target_epsg

def show_geotiff(tif_path, downsample_normalize=True, title="", utm_epsg=None):
    with rasterio.open(tif_path) as src:
        img = src.read(1)
        transform = src.transform
        src_crs = src.crs

        fig, ax = plt.subplots()
        im = ax.imshow(img, cmap='gray')
        plt.colorbar(im)
        plt.title(title)

        clicked_coords = []

        def onclick(event):
            if event.inaxes != ax:
                return
            x_pix, y_pix = int(event.xdata), int(event.ydata)
            val = img[y_pix, x_pix]

            # Average value in the 8 pixels around it
            avg_val = np.mean(img[max(0, y_pix-1):y_pix+2, max(0, x_pix-1):x_pix+2])

            east, north, lon, lat, epsg = utm_from_pixel(
                transform, y_pix, x_pix, src_crs, utm_epsg
            )
            print(f"Clicked pixel: ({x_pix}, {y_pix})")
            print(f"UTM: E={east:.3f} m, N={north:.3f} m (EPSG:{epsg})")
            print(f"WGS84: lon={lon:.8f}, lat={lat:.8f}")
            print(f"Pixel Value: {val}")
            print(f"Average Value (3x3 window): {avg_val:.2f}")
            clicked_coords.append((east, north, val))
            plt.close(fig)  # close after one click

        cid = fig.canvas.mpl_connect('button_press_event', onclick)
        plt.show()  # waits for the user to click

        if clicked_coords:
            return clicked_coords[0]
        else:
            return None


def extract_center_bands(tif_paths_by_band, lat, lon):
    """
    Usa los GeoTIFFs de bandas (ej. {'red': ..., 'green': ..., 'blue': ..., 'nir': ...})
    para extraer el valor central y el promedio de la ventana 3x3 en (lat, lon).
    """
    from rasterio.transform import rowcol
    from rasterio.warp import transform as warp_transform

    results = {}
    for band_name, tif_path in tif_paths_by_band.items():
        if not tif_path or not os.path.exists(tif_path):
            results[f"{band_name}_center"] = np.nan
            results[f"{band_name}_3x3"] = np.nan
            continue
        with rasterio.open(tif_path) as src:
            img = src.read(1).astype(np.float64)
            if src.crs and str(src.crs) != "EPSG:4326":
                xs, ys = warp_transform("EPSG:4326", src.crs, [lon], [lat])
                x_c, y_c = xs[0], ys[0]
            else:
                x_c, y_c = lon, lat

            row, col = rowcol(src.transform, x_c, y_c)
            if not (0 <= row < img.shape[0] and 0 <= col < img.shape[1]):
                results[f"{band_name}_center"] = np.nan
                results[f"{band_name}_3x3"] = np.nan
                continue

            center_val = float(img[row, col])
            r0, r1 = max(0, row - 1), min(img.shape[0], row + 2)
            c0, c1 = max(0, col - 1), min(img.shape[1], col + 2)
            win = img[r0:r1, c0:c1]
            nodata = src.nodata
            valid = win[win != nodata] if nodata is not None else win
            mean_3x3 = float(np.mean(valid)) if valid.size > 0 else np.nan

            results[f"{band_name}_center"] = center_val
            results[f"{band_name}_3x3"] = mean_3x3
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Muestra un GeoTIFF y devuelve coordenadas UTM")
    parser.add_argument("geotiff")
    parser.add_argument("--utm-epsg", type=int, help="EPSG UTM a forzar, por ejemplo 32631")
    parser.add_argument("--title", default="")
    args = parser.parse_args()
    show_geotiff(args.geotiff, title=args.title, utm_epsg=args.utm_epsg)