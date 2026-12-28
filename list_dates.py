from pystac_client import Client

items = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1").search(
    collections=["sentinel-2-l2a"],
    bbox=[74.33, 34.00, 74.45, 34.10],
    datetime="2025-11-30/2026-04-30",
).items()

for i in items:
    print(i.datetime.date(), round(i.properties["eo:cloud_cover"]), "% cloud")