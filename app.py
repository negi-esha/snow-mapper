import glob
import os

import numpy as np
import streamlit as st
import torch
from torch import nn


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
        nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.d1, self.d2, self.d3 = block(4, 32), block(32, 64), block(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.u2 = block(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.u1 = block(64, 32)
        self.out = nn.Conv2d(32, 3, 1)

    def forward(self, x):
        a = self.d1(x)
        b = self.d2(self.pool(a))
        c = self.d3(self.pool(b))
        b = self.u2(torch.cat([self.up2(c), b], 1))
        a = self.u1(torch.cat([self.up1(b), a], 1))
        return self.out(a)


@st.cache_resource
def load_model():
    model = UNet()
    model.load_state_dict(torch.load("unet.pt", map_location="cpu"))
    return model.eval()


@st.cache_data
def predict(date):
    f = np.load(f"data/{date}.npz")
    offset = float(f["offset"])

    def band(name):
        return np.clip((f[name].astype("float32") - offset) / 10000, 0, 1)

    x = np.stack([band(b) for b in ["B03", "B04", "B08", "B11"]])
    h, w = x.shape[1] // 4 * 4, x.shape[2] // 4 * 4  # U-Net needs multiples of 4
    with torch.no_grad():
        pred = load_model()(torch.from_numpy(x[None, :, :h, :w])).argmax(1)[0].numpy()
    rgb = np.dstack([band(b) for b in ["B04", "B03", "B02"]])[:h, :w]
    return np.clip(rgb * 1.3, 0, 1), pred


st.title("Himalayan Snow Mapper")
dates = sorted(os.path.basename(p)[:10] for p in glob.glob("data/20*.npz"))
date = st.selectbox("Date", dates)

rgb, pred = predict(date)
colours = np.array([[90, 60, 30], [0, 200, 255], [255, 255, 255]], dtype="uint8")
left, right = st.columns(2)
left.image(rgb, caption="Satellite image")
right.image(colours[pred], caption="Brown: ground, blue: snow, white: cloud")

clear = (pred != 2).sum()
st.metric("Cloud cover", f"{100 * (pred == 2).mean():.1f}%")
st.metric("Snow in cloud-free area", f"{100 * (pred == 1).sum() / max(clear, 1):.1f}%")
import matplotlib.pyplot as plt
import pandas as pd

st.subheader("Snow cover over the winter")
rows = []
for d in dates:
    p = predict(d)[1]
    cloud = (p == 2).mean()
    if cloud < 0.5:  # very cloudy days hide too much ground
        rows.append((pd.to_datetime(d), 100 * (p == 1).sum() / (p != 2).sum(), 100 * cloud))

df = pd.DataFrame(rows, columns=["date", "snow", "cloud"])
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(df["date"], df["snow"], "o-", label="Snow (% of cloud-free area)")
ax.bar(df["date"], df["cloud"], alpha=0.3, color="gray", label="Cloud (%)")
ax.set_ylabel("%")
ax.legend()
fig.autofmt_xdate()
fig.savefig("trend.png", dpi=150)
st.pyplot(fig)


