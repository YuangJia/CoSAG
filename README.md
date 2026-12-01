# CoSAG: Compact Semantic Anchor Gaussians via Training-Free Rate-Distortion Coding

Yuang Jia, Jinlong Wang, Junhong Lin, Ruiting Dai, and Wei Gao

[Paper](https://arxiv.org/abs/2607.10237) · [Project Page Source](docs/index.html) ·
[Teatime Setup](docs/TEATIME.md) · [中文使用说明](docs/USAGE.zh-CN.md)

This repository contains the official implementation of CoSAG. CoSAG constructs
open-vocabulary semantic fields on frozen 3D Gaussian geometry without
scene-specific semantic training. It shares features through spatial anchors
and compresses the Gaussian-to-anchor bindings using spatial and cross-level
prediction.

## Installation

Use Linux, an NVIDIA GPU, a CUDA 11.8 toolkit, and a compatible C++ compiler.
Clone the repository and create the Conda environment:

```bash
git clone https://github.com/YuangJia/CoSAG.git
cd CoSAG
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

Use the feature rasterizer from this checkout. OpenCLIP loads pretrained
weights on first use. A SAM checkpoint is required only for feature extraction.

## Prepare Datasets

Obtain the Teatime scene and annotations from
[LangSplat's LERF-OVS dataset](https://github.com/minghanqin/LangSplat#datasets).
Use the COLMAP reconstruction and image filenames from the same scene
distribution. Organize the files as follows:

```text
data/
├── teatime/
│   ├── images/
│   └── sparse/0/
└── lerf_ovs/label/teatime/
```

For other scenes, use a COLMAP reconstruction and a pretrained RGB checkpoint
in the [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
format. See [Teatime Setup](docs/TEATIME.md) for file details.

## Quick Start

Place the RGB checkpoint at `checkpoints/teatime/chkpnt30000.pth` and its paired
CoSAG field at `artifacts/teatime/cosag.pt`. Use the exact RGB checkpoint used
to encode the field, since decoding reconstructs the binding order from its
Gaussian coordinates. Only load PyTorch files from sources you trust.

Render a text query without annotations or per-view SAM/CLIP features:

```bash
python demo.py \
  -s data/teatime --frame frame_00001 --query 'teapot' \
  --start_checkpoint checkpoints/teatime/chkpnt30000.pth \
  --artifact artifacts/teatime/cosag.pt \
  --output outputs/teatime/teapot.png
```

The output is a PNG showing the selected pixels on the source view.

## Construct a Semantic Field

**1. Extract SAM/CLIP features.** Place the SAM ViT-H checkpoint in
`checkpoints/` and run:

```bash
python preprocess.py --dataset_path data/teatime \
  --sam_ckpt_path checkpoints/sam_vit_h_4b8939.pth
```

**2. Construct the semantic anchors.** Encode all three levels using the same
RGB checkpoint:

```bash
mkdir -p artifacts/teatime
for level in 1 2 3; do
  python encode.py -s data/teatime --feature_level "$level" \
    --start_checkpoint checkpoints/teatime/chkpnt30000.pth \
    --out "artifacts/teatime/l${level}.pt"
done
```

**3. Pack the field.** The levels and PCA ranks are ordered from fine to coarse:

```bash
python pack.py \
  --levels artifacts/teatime/l1.pt artifacts/teatime/l2.pt artifacts/teatime/l3.pt \
  --checkpoint checkpoints/teatime/chkpnt30000.pth \
  --ranks 16,32,128 --out artifacts/teatime/cosag.pt
```

## Evaluation

### LERF-OVS

Run rendered segmentation and localization on Teatime:

```bash
python evaluate.py \
  -s data/teatime --feature_level 3 \
  --start_checkpoint checkpoints/teatime/chkpnt30000.pth \
  --artifact artifacts/teatime/cosag.pt \
  --json_folder data/lerf_ovs/label \
  --dataset_name teatime --output_path outputs/teatime
```

The evaluator reports localization accuracy, fixed-threshold mIoU, and
per-object best-threshold mIoU separately.

### 3D-OVS

Use `evaluate_3dovs.py` for rendered segmentation. It evaluates the coarse level
of the packed field. See the [evaluation commands](docs/USAGE.zh-CN.md#3d-ovs-评测).

## Acknowledgments

We build on 3D Gaussian Splatting, LangSplat, SAM, and OpenCLIP. See
[Third-Party Notices](THIRD_PARTY_NOTICES.md) for attribution and licensing.

## Citation

If you use CoSAG in your research, please cite:

```bibtex
@article{jia2026cosag,
  title={CoSAG: Compact Semantic Anchor Gaussians via Training-Free Rate-Distortion Coding},
  author={Jia, Yuang and Wang, Jinlong and Lin, Junhong and Dai, Ruiting and Gao, Wei},
  journal={arXiv preprint arXiv:2607.10237},
  year={2026}
}
```
