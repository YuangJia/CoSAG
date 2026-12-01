# Teatime data and checkpoint release

Status: **preparation in progress; no verified download is currently available**.

| Asset | Planned contents | Purpose |
|---|---|---|
| Scene | `data/teatime/images/`, `data/teatime/sparse/0/` | RGB views, COLMAP cameras and points |
| Annotations | `data/lerf_ovs/label/teatime/` | Official LERF-OVS queries and masks |
| RGB checkpoint | `checkpoints/teatime/chkpnt30000.pth` | Exact geometry used for encoding |
| Semantic checkpoint | `artifacts/teatime/cosag.pt` | Packed three-level semantic field |
| Provenance | `SHA256SUMS`, release manifest | Match versions and verify downloads |

The label-free demo in the README only requires the scene and its paired
checkpoints. Annotations are needed for benchmark metrics, not for a preview.
Neither path needs SAM/CLIP preprocessing caches. Rebuilding the field
requires preprocessing and separately obtained SAM/OpenCLIP weights.

The original scene is available from [LERF](https://www.lerf.io/).
Use [LangSplat's expanded LERF-OVS distribution](https://github.com/minghanqin/LangSplat#datasets)
for the COLMAP scene and benchmark annotations in this workflow. The camera
registration and frame naming must match the provided checkpoint.

## Pairing and security

An RGB checkpoint and semantic artifact form a pair. CoSAG reconstructs Morton
order from Gaussian positions, so replacing geometry can invalidate bindings
even when the Gaussian count is unchanged. Record the SHA-256 hashes of both
files and the code commit. Verify downloads with:

```bash
sha256sum -c SHA256SUMS
```

Only load trusted PyTorch files. Hashes check integrity, not publisher trust.
The evaluation scripts use pickle-based deserialization.

## Distribution

Publish large assets separately from Git history, using GitHub Release assets
or an authorized dataset host. Add actual URLs, byte sizes, and hashes only
after uploads and clean-download tests succeed.

Verify the original Teatime image and annotation redistribution terms. Preserve
attribution. If redistribution is not permitted, direct users to the original
source and distribute only permitted derived artifacts.

## Verification before release

1. Check image names, camera files, and annotation indices agree.
2. Confirm checkpoint compatibility with this repository's Gaussian model.
3. Decode the semantic artifact against its paired RGB checkpoint.
4. Run the README evaluation command in a clean environment.
5. Record settings, hardware, and distinct fixed/oracle IoU and localization metrics.
6. Download the published assets into a fresh directory and repeat checks.
