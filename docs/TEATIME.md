# Teatime Setup

Download the expanded [LERF-OVS dataset](https://github.com/minghanqin/LangSplat#datasets)
from LangSplat. Use its Teatime images and COLMAP reconstruction with the
corresponding LERF-OVS annotations.

## Directory Layout

| Input | Path | Contents |
|---|---|---|
| Scene | `data/teatime/images/`, `data/teatime/sparse/0/` | RGB views, COLMAP cameras and points |
| Annotations | `data/lerf_ovs/label/teatime/` | Official LERF-OVS queries and masks |
| RGB checkpoint | `checkpoints/teatime/chkpnt30000.pth` | Exact geometry used for encoding |
| Semantic checkpoint | `artifacts/teatime/cosag.pt` | Packed three-level semantic field |

The label-free demo in the README only requires the scene and its paired
checkpoints. Annotations are needed for benchmark metrics, not for a preview.
Neither path needs SAM/CLIP preprocessing caches. Rebuilding the field
requires preprocessing and separately obtained SAM/OpenCLIP weights.

## Checkpoint Pairing

An RGB checkpoint and semantic artifact form a pair. CoSAG reconstructs Morton
order from Gaussian positions, so replacing geometry can invalidate bindings
even when the Gaussian count is unchanged. If the checkpoint archive includes
a checksum manifest, verify the extracted files from the repository root:

```bash
sha256sum -c SHA256SUMS
```

Only load trusted PyTorch files. Hashes check integrity, not publisher trust.
The evaluation scripts use pickle-based deserialization.

See [Quick Start](../README.md#quick-start) for a text query and
[Evaluation](../README.md#evaluation) for the LERF-OVS benchmark command.
