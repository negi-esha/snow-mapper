"""Step 1: NDSI snow map near Gulmarg from one clear winter Sentinel-2 image.

Install:  pip install pystac-client planetary-computer rasterio numpy matplotlib
"""
import matplotlib.pyplot as plt
import numpy as np
import planetary_computer
import rasterio
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

BBOX = [74.33, 34.00, 74.45, 34.10]  # lon/lat box around Gulmarg
DATES = "2025-12-01/2026-03-31"

catalog = Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=planetary_computer.sign_inplace,
)
items = list(catalog.search(
    collections=["sentinel-2-l2a"],
    bbox=BBOX,
    datetime=DATES,
    query={"eo:cloud_cover": {"lt": 10}},
).items())


def read_band(item, band, shape=None):
    with rasterio.open(item.assets[band].href) as src:
        bounds = transform_bounds("EPSG:4326", src.crs, *BBOX)
        window = from_bounds(*bounds, transform=src.transform)
        window = window.round_offsets().round_lengths()
        return src.read(1, window=window, out_shape=shape, boundless=True,
                        fill_value=0, resampling=Resampling.bilinear).astype("float32")


# Try the clearest images first and skip any that only partly cover the box
for item in sorted(items, key=lambda i: i.properties["eo:cloud_cover"]):
    green = read_band(item, "B03")
    if np.mean(green > 0) > 0.99:
        break
else:
    raise SystemExit("No suitable image found. Widen DATES or raise the cloud limit.")

red = read_band(item, "B04", green.shape)
blue = read_band(item, "B02", green.shape)
swir = read_band(item, "B11", green.shape)  # 20 m band, resampled to 10 m
valid = (green > 0) & (swir > 0)

# Newer processing versions add 1000 to the stored values, so remove it
offset = 1000 if float(item.properties["s2:processing_baseline"]) >= 4 else 0


def reflectance(dn):
    return np.clip((dn - offset) / 10000, 0, None)


red, green, blue, swir = map(reflectance, (red, green, blue, swir))
ndsi = (green - swir) / (green + swir + 1e-6)
snow = (ndsi > 0.5) & valid

print(f"Date: {item.datetime.date()}")
print(f"Snow cover: {100 * snow.sum() / valid.sum():.1f}% of the area")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(np.clip(np.dstack([red, green, blue]) * 1.3, 0, 1))
axes[0].set_title("True colour")
axes[1].imshow(ndsi, cmap="RdBu", vmin=-1, vmax=1)
axes[1].set_title("NDSI")
axes[2].imshow(snow, cmap="gray", vmin=0, vmax=1)
axes[2].set_title("Snow mask (white)")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig("snow_map.png", dpi=150)
plt.show()
