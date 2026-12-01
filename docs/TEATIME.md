# Teatime

Download [LERF-OVS](https://drive.google.com/file/d/1QF1Po5p5DwTjFHu6tnTeYs_G0egMVmHt/view)
from LangSplat. Copy the Teatime images, COLMAP files, and labels into `data/`:

```text
data/
├── teatime/
│   ├── images/
│   └── sparse/0/
└── lerf_ovs/label/teatime/
```

Place the paired checkpoints at `checkpoints/teatime/chkpnt30000.pth` and
`artifacts/teatime/cosag.pt`. Run [Quick Start](../README.md#quick-start) for a
text query or [Evaluation](../README.md#lerf-ovs) for the benchmark.
