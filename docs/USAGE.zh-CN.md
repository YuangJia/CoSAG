# CoSAG：中文使用说明

CoSAG 为冻结的 3D Gaussian Splatting 场景构建无需逐场景训练的、紧凑的三层开放词汇语言场。该目录是从 `Spatial4LangV4` 实验代码整理出的最终实现，只保留论文最终主链路：

- SAM/CLIP 三粒度特征；
- training-free 多视图 lifting；
- 空间候选 + 语义门控的 anchor binding；
- consistency-hybrid anchor 去噪；
- `[16, 32, 128]` 确定性 PCA、int8 系数及其 LZMA 熵编码；
- Morton 排序、LZMA 编码和跨层共享父绑定；
- query-time contrast 选层。

旧版导出脚本、参数 sweep、消融、论文编译产物和实验输出均未放入本目录。

## 目录

```text
CoSAG/
├── preprocess.py          # 图像 -> 三层 SAM/CLIP language_features
├── encode.py              # 编码一个语义层级
├── pack.py                # 三层 artifact -> 最终紧凑 artifact
├── evaluate.py            # LERF-OVS 三层评测
├── evaluate_3dovs.py      # 3D-OVS coarse-level 评测
├── cosag/
│   ├── codec.py           # PCA、量化、共享绑定与序列化
│   └── rendering.py       # 512-D feature rasterization
├── arguments, scene, ...  # 3DGS/Spatial4Lang 运行时
└── submodules/            # CUDA rasterizer 与 SAM 源码
```

## 环境

建议在仓库根目录执行：

```bash
conda env create -f environment.yml
conda activate cosag
```

CUDA 扩展需要 CUDA 11.8 toolkit 和兼容的 C++ 编译器。激活环境后，使用仓库内的扩展源码编译：

```bash
export CUDA_HOME=/usr/local/cuda-11.8
python -m pip install --no-build-isolation \
  ./submodules/segment-anything-langsplat \
  ./submodules/simple-knn \
  ./submodules/diff-gaussian-rasterization \
  ./submodules/diff-gaussian-rasterization-feature \
  ./submodules/efficient-langsplat-rasterization
```

## 输入数据

每个场景需要：

1. COLMAP/3DGS 格式的数据目录，至少包含 `images/`、相机参数和点云；
2. 冻结 RGB 3DGS checkpoint（代码读取 `chkpnt*.pth`）；
3. LERF-OVS 评测时需要官方 label JSON 目录；
4. 3D-OVS 评测时需要官方 GT mask 目录。

生成 SAM/CLIP 特征：

```bash
python preprocess.py \
  --dataset_path /path/to/scene \
  --sam_ckpt_path /path/to/sam_vit_h_4b8939.pth
```

`--clip_ckpt_path` 可指定本地 OpenCLIP 权重；不指定时由 `open_clip` 使用
`laion2b_s34b_b88k` 权重。

## 编码与打包

对同一场景分别运行三个粒度。默认已经是最终的
`anchor_feat=hybrid, hybrid_gamma=2.0`：

```bash
mkdir -p artifacts/scene

for level in 1 2 3; do
  python encode.py \
    -s /path/to/scene \
    --feature_level "$level" \
    --start_checkpoint /path/to/chkpnt30000.pth \
    --out "artifacts/scene/l${level}.pt"
done
```

打包为最终 deploy artifact：

```bash
python pack.py \
  --levels artifacts/scene/l1.pt artifacts/scene/l2.pt artifacts/scene/l3.pt \
  --checkpoint /path/to/chkpnt30000.pth \
  --ranks 16,32,128 \
  --out artifacts/scene/cosag.pt
```

`pack.py` 会报告三层 anchor 数、共享绑定匹配率、int8 系数压缩前后字节数和真实序列化大小。最终 artifact
不保存 Morton permutation；解码时从冻结 checkpoint 的 Gaussian 坐标确定性重建，因此
artifact 必须和编码时的 checkpoint 配对使用。

## LERF-OVS 评测

```bash
python evaluate.py \
  -s /path/to/scene \
  --feature_level 3 \
  --artifact artifacts/scene/cosag.pt \
  --start_checkpoint /path/to/chkpnt30000.pth \
  --json_folder /path/to/lerf_ovs/label \
  --dataset_name teatime \
  --output_path outputs/teatime
```

输出包括固定阈值 mIoU（默认 `0.45`）、per-object-best-threshold mIoU 和
localization accuracy。可通过 `--mask_thresh` 和 `--threshold_grid` 明确改变协议。

## 3D-OVS 评测

```bash
python evaluate_3dovs.py \
  -s /path/to/scene \
  --feature_level 3 \
  --artifact artifacts/scene/cosag.pt \
  --start_checkpoint /path/to/chkpnt30000.pth \
  --gt_mask_dir /path/to/3dovs/gt \
  --dataset_name bench \
  --output_path outputs/bench
```

3D-OVS 使用最终三层 artifact 的 coarse 层，并同时报告 scene-best 与
per-object-best threshold mIoU。

## 实现说明

- 区域级主链路没有梯度更新或逐场景语言场训练；主要代价是每个视角一次
  512-D lifting rasterization。
- `pack.py` 是实际可逆 codec，而非仅估算存储量的脚本。
- 当前研究评测路径重建 512-D anchor feature 后渲染；论文所述固定低维 CUDA
  deployment rasterizer 的通道数依赖编译期配置，不作为默认入口。
- RGB 3DGS 的训练不属于 CoSAG；请使用与输入数据匹配的已有 checkpoint。
