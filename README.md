# snow-mapper
Snow cover in the Himalayas affects water supply and flood risk, so it needs to be monitored accurately. Satellites help, but snow and cloud often look similar in their images, and the standard snow index (NDSI) can also miss snow in shadows or forests. This leads to unreliable snow maps.
 
## Problem
Snow and cloud look similar in satellite images, making it difficult to accurately monitor snow cover in the Himalayas.

## Current progress
- [x] NDSI baseline near Gulmarg
- [ ] Training dataset
- [ ] U-Net model
- [ ] Demo app
## Results (April 2026 test set, against SCL labels)
| Method | Snow IoU |
|---|---|
| NDSI > 0.4 | 0.70 |
| U-Net | 0.84 |

## Limitations
- Labels are automatic (SCL), not hand-verified.
- Thick, smooth cloud can be mistaken for snow.
- Covers one area and one winter.
![Demo](demo.png)
![Snow trend](trend.png)

