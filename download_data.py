import os

import numpy as np
import planetary_computer
import rasterio
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

BBOX = [74.33, 34.00, 74.45, 34.10]
DATES = """2025-11-30 2025-12-02 2025-12-05 2025-12-10 2025-12-12 2025-12-19
2025-12-25 2025-12-27 2026-01-08 2026-01-09 2026-01-11 2026-01-14 2026-01-21
2026-01-24 2026-01-29 2026-01-31 2026-02-05 2026-02-13 2026-02-15 2026-02-18
2026-02-20 2026-02-23 2026-02-25 2026-02-28 2026-03-02 2026-03-05 2026-03-09
2026-03-22 2026-03-25 2026-03-27 2026-04-06 2026-04-14 2026-04-16 2026-04-21
2026-04-24 2026-04-26""".split()
BANDS = ["B02", "B03", "B04", "B08", "B11", "SCL"]

catalog = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                      modifier=planetary_computer.sign_inplace)


def read(item, band, shape):
    with rasterio.open(item.assets[band].href) as src:
        bounds = transform_bounds("EPSG:4326", src.crs, *BBOX)
        window = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
        method = Resampling.nearest if band == "SCL" else Resampling.bilinear
        return src.read(1, window=window, out_shape=shape, boundless=True,
                        fill_value=0, resampling=method)


os.makedirs("data", exist_ok=True)
for date in DATES:
    path = f"data/{date}.npz"
    if os.path.exists(path):
        continue
    items = catalog.search(collections=["sentinel-2-l2a"], bbox=BBOX, datetime=date).items()
    for item in items:
        green = read(item, "B03", None)
        if np.mean(green > 0) > 0.99:  # image covers the whole area
            data = {b: green if b == "B03" else read(item, b, green.shape) for b in BANDS}
            offset = 1000 if float(item.properties["s2:processing_baseline"]) >= 4 else 0
            np.savez_compressed(path, offset=offset, **data)
            print("saved", date)
            break
    else:
        print("skipped", date)
