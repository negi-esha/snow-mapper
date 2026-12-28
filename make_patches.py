import glob
import os

import numpy as np

SIZE = 256
BANDS = ["B03", "B04", "B08", "B11"]
sets = {"train": ([], []), "val": ([], []), "test": ([], [])}

for path in sorted(glob.glob("data/20*.npz")):
    date = os.path.basename(path)[:10]
    split = "test" if date >= "2026-04" else "val" if date >= "2026-03" else "train"

    f = np.load(path)
    x = np.stack([f[b] for b in BANDS]).astype("float32")
    x = np.clip((x - float(f["offset"])) / 10000, 0, 1)

    # 0 = ground, 1 = snow, 2 = cloud, 255 = ignore
    scl = f["SCL"]
    y = np.zeros(scl.shape, dtype="uint8")
    y[scl == 11] = 1
    y[np.isin(scl, [8, 9, 10])] = 2
    y[np.isin(scl, [0, 1, 2, 3, 7])] = 255

    for r in range(0, y.shape[0] - SIZE + 1, SIZE):
        for c in range(0, y.shape[1] - SIZE + 1, SIZE):
            sets[split][0].append(x[:, r:r + SIZE, c:c + SIZE])
            sets[split][1].append(y[r:r + SIZE, c:c + SIZE])

for name, (x, y) in sets.items():
    y = np.stack(y)
    np.savez_compressed(f"data/{name}.npz", x=np.stack(x), y=y)
    counts = [int((y == k).sum()) for k in (0, 1, 2)]
    print(name, len(y), "patches | ground, snow, cloud:", counts)
