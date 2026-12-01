# CoSAG

## Compact Semantic Anchor Gaussians

CoSAG builds compact, open-vocabulary semantic fields on frozen 3D Gaussian
geometry. Spatially grounded anchors share semantic features across Gaussians,
while predictive binding coding reduces the storage of their assignments.

[Paper](https://arxiv.org/abs/2607.10237) · [Project page source](docs/index.html) · [中文使用说明](docs/USAGE.zh-CN.md) ·
[Teatime release guide](docs/TEATIME.md)

### Release status

This repository contains the SAM/CLIP construction and compression pipeline,
LERF-OVS evaluation, and rendered 3D-OVS evaluation. The static project page is
in `docs/`. A paired Teatime data/checkpoint release is being prepared.
**No verified Teatime download is published yet.**

### Installation

Use Linux, an NVIDIA GPU, a CUDA 11.8 toolkit, and a compatible C++ compiler.
Run from the repository root:

```bash
conda env create -f environment.yml
conda activate cosag
```

Build the extensions against the PyTorch already installed in this environment.
Set `CUDA_HOME` to your CUDA 11.8 toolkit, for example:

```bash
export CUDA_HOME=/usr/local/cuda-11.8
python -m pip install --no-build-isolation \
  ./submodules/segment-anything-langsplat \
  ./submodules/simple-knn \
  ./submodules/diff-gaussian-rasterization \
  ./submodules/diff-gaussian-rasterization-feature \
  ./submodules/efficient-langsplat-rasterization
```

Use the feature rasterizer from this checkout, not one installed by another
3DGS project. OpenCLIP downloads its pretrained weights on first use.
SAM weights are needed only to regenerate the SAM/CLIP features.

### Teatime: run a text query

This is the planned release layout, not an existing download:

```text
data/teatime/images/
data/teatime/sparse/0/
data/lerf_ovs/label/teatime/
checkpoints/teatime/chkpnt30000.pth
artifacts/teatime/cosag.pt
```

Once you have the scene and the checkpoint pair, no annotations or SAM caches
are needed for a query preview:

```bash
python demo.py \
  -s data/teatime --frame frame_00001 --query 'teapot' \
  --start_checkpoint checkpoints/teatime/chkpnt30000.pth \
  --artifact artifacts/teatime/cosag.pt \
  --output outputs/teatime/teapot.png
```

The demo writes a PNG with the selected pixels overlaid on the source view.

### Teatime: evaluate on LERF-OVS

For quantitative evaluation, obtain the LERF-OVS annotations as well:

```bash
python evaluate.py \
  -s data/teatime --feature_level 3 \
  --start_checkpoint checkpoints/teatime/chkpnt30000.pth \
  --artifact artifacts/teatime/cosag.pt \
  --json_folder data/lerf_ovs/label \
  --dataset_name teatime --output_path outputs/teatime
```

The semantic artifact must be paired with the **exact RGB checkpoint** used at
encoding. Morton order is reconstructed from its Gaussian coordinates. Another
checkpoint with the same scene name is not interchangeable.
Only load trusted `.pt`/`.pth` files: the entry points use PyTorch pickle loading.

### Construct a semantic field

Prepare a COLMAP scene and a compatible pretrained RGB checkpoint:

```bash
python preprocess.py --dataset_path data/teatime \
  --sam_ckpt_path checkpoints/sam_vit_h_4b8939.pth

mkdir -p artifacts/teatime
for level in 1 2 3; do
  python encode.py -s data/teatime --feature_level "$level" \
    --start_checkpoint checkpoints/teatime/chkpnt30000.pth \
    --out "artifacts/teatime/l${level}.pt"
done

python pack.py \
  --levels artifacts/teatime/l1.pt artifacts/teatime/l2.pt artifacts/teatime/l3.pt \
  --checkpoint checkpoints/teatime/chkpnt30000.pth \
  --ranks 16,32,128 --out artifacts/teatime/cosag.pt
```

Level order is fine-to-coarse (`1,2,3`), with PCA ranks `16,32,128`.
Parent reconstruction is lossy in assignment space. Morton ordering and LZMA
are lossless.

### Evaluation scope

`evaluate.py` separately reports fixed-threshold IoU, per-object best-threshold
IoU, and localization accuracy. Per-object best thresholds use ground truth:
they are an oracle diagnostic, not a deployable selection rule.
`evaluate_3dovs.py` evaluates rendered segmentation on 3D-OVS, not the direct
3D object-selection protocol.

The default renderer reconstructs 512-D anchor features. Its timing is not
interchangeable with a separately compiled low-dimensional deployment renderer.
The SAM/CLIP semantic construction path does not train a neural field.
RGB geometry pretraining is a separate step.

### Project structure

| Entry | Purpose |
|---|---|
| `preprocess.py` | SAM/CLIP feature extraction |
| `encode.py` | Single-level lifting and anchor construction |
| `pack.py`, `cosag/codec.py` | Three-level compression and serialization |
| `demo.py`, `evaluate.py` | Label-free text query demo and LERF-OVS metrics |
| `evaluate_3dovs.py` | 3D-OVS rendered queries |
| `docs/` | Project website and release guides |

### Attribution and licensing

This implementation includes components derived from 3D Gaussian Splatting,
LangSplat-family implementations, SAM, and other dependencies. Preserve existing
copyright headers and licenses. Some bundled components have non-commercial
research restrictions; this repository does **not** grant a blanket MIT or
commercial-use license. See [third-party notes](THIRD_PARTY_NOTICES.md).
Dataset and pretrained-model terms are separate from code licensing.

See the [publication checklist](docs/RELEASE_CHECKLIST.md) for the Teatime release.

### Citation

```bibtex
@article{jia2026cosag,
  title={CoSAG: Compact Semantic Anchor Gaussians via Training-Free Rate-Distortion Coding},
  author={Jia, Yuang and Wang, Jinlong and Lin, Junhong and Dai, Ruiting and Gao, Wei},
  journal={arXiv preprint arXiv:2607.10237},
  year={2026}
}
```
