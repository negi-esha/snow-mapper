import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using", device)


def load(name, shuffle=False):
    f = np.load(f"{name}.npz")
    data = TensorDataset(torch.from_numpy(f["x"]), torch.from_numpy(f["y"]))
    return DataLoader(data, batch_size=8, shuffle=shuffle)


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


train, val = load("train", True), load("val")
model = UNet().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss(ignore_index=255)
best = 0

for epoch in range(20):
    model.train()
    for x, y in train:
        loss = loss_fn(model(x.to(device)), y.long().to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    inter, union = np.zeros(3), np.zeros(3)
    with torch.no_grad():
        for x, y in val:
            pred = model(x.to(device)).argmax(1).cpu()
            for k in range(3):
                p, t = (pred == k) & (y != 255), y == k
                inter[k] += (p & t).sum().item()
                union[k] += (p | t).sum().item()
    iou = inter / np.maximum(union, 1)
    print(f"epoch {epoch + 1}: IoU ground {iou[0]:.3f}, snow {iou[1]:.3f}, cloud {iou[2]:.3f}")
    if iou.mean() > best:
        best = iou.mean()
        torch.save(model.state_dict(), "unet.pt")
