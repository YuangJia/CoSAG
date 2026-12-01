"""CoSAG training-free encoder for one semantic granularity.

Goal of this de-risk experiment:
  Replace the original 20k-iteration rendering-based distillation
  (train.py lines 299-404) with a *closed-form* feature-space encoding.

  Pipeline (all torch.no_grad, no rasterization-based backprop):
    1. Load the pretrained RGB Gaussians (chkpnt30000).
    2. Training-free multi-view aggregation -> per-Gaussian 512-D CLIP feature
       + SAM-region anchors  (verbatim from train.py's no_grad block).
    3. Bind Gaussians -> anchors (KD-tree + cosine), prune unused anchors.
    4. Denoise each anchor with the consistency-hybrid rule.
    5. Save a level artifact consumed by ``pack.py``.

  No part of this trains via the CUDA language rasterizer, so peak memory and
  wall-clock collapse vs the original 20k loop.
"""
import os
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from gaussian_renderer.feature_extraction import render_collect_features
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from utils.anchor_backprojection import extract_anchors_dense
from utils.bind_anchor import bind_gaussians_to_anchors_via_sampling
from arguments import ModelParams, PipelineParams, OptimizationParams


# ----------------------------------------------------------------------------
# training-free anchor construction  (mirrors train.py no_grad block)
# ----------------------------------------------------------------------------
@torch.no_grad()
def build_anchors(dataset, opt, pipe, gaussians, scene, background):
    pre_viewpoint_stack = scene.getTrainCameras().copy()
    N = gaussians.get_num_gaussians
    accum_features = torch.zeros((N, 1, 512), dtype=torch.float, device="cuda")
    accum_features_squared = torch.zeros((N, 1, 512), dtype=torch.float, device="cuda")
    accum_contribution = torch.zeros((N,), dtype=torch.float, device="cuda")

    total_anchors_xyz, total_anchors_features = [], []
    total_sampling_points_xyz, total_sampling_to_anchor = [], []

    for view in tqdm(pre_viewpoint_stack, desc="[CoSAG] aggregate features + extract anchors"):
        gfp = getattr(view, "gt_feature_path", None)
        if gfp is not None and os.path.exists(gfp):
            gt_feature_map = torch.load(gfp, weights_only=True).cuda().float()
        else:
            # no pre-baked dense map (e.g. ramen): build it from region feats (_f) + seg (_s)
            gt_feature_map, lf_mask = view.get_language_feature(dataset.lf_path, dataset.feature_level)
            gt_feature_map = gt_feature_map.float() * lf_mask.float()
        gt_feature_map = F.normalize(gt_feature_map, dim=0)
        gt_feature_map = F.interpolate(gt_feature_map.unsqueeze(0),
                                       size=(view.image_height, view.image_width),
                                       mode='bilinear', align_corners=False).squeeze(0)
        render_pkg = render_collect_features(view, gaussians, pipe, background, gt_feature_map)
        if (
            render_pkg["accum_features"].device != accum_features.device
            or render_pkg["accum_features"].shape != accum_features.shape
        ):
            raise RuntimeError(
                "The feature rasterizer did not return an (N, 1, 512) CUDA tensor. "
                "Rebuild diff-gaussian-rasterization-feature from this checkout."
            )
        accum_features += render_pkg["accum_features"]
        accum_features_squared += render_pkg["accum_features_square"]
        accum_contribution += render_pkg["importance_score"]

        invdepth = render_pkg["depth"][0]
        a_xyz, a_feat, s_xyz, s2a = extract_anchors_dense(
            invdepth, view, dataset, feature_level=dataset.feature_level, sampling_stride=8)
        if len(a_xyz) > 0:
            n_before = sum(len(a) for a in total_anchors_xyz)
            total_anchors_xyz.append(a_xyz)
            total_anchors_features.append(a_feat)
            total_sampling_points_xyz.append(s_xyz)
            total_sampling_to_anchor.append(s2a + n_before)

    # memory-frugal, numerically-identical variance/mean (in-place + chunked wavg^2 so huge
    # scenes e.g. lawn 3.09M Gaussians don't hold 5x (N,1,512) tensors at once -> ~12GB not ~31GB)
    contrib = accum_contribution[:, None, None] + 1e-9
    accum_features /= contrib                                              # -> wavg, in place
    accum_features_squared /= contrib                                      # -> E[x^2], in place
    for _s in range(0, N, 500000):                                         # subtract wavg^2 in chunks
        _e = min(_s + 500000, N)
        accum_features_squared[_s:_e] -= accum_features[_s:_e] ** 2        # -> wvar slice
    gauss_var = torch.norm(accum_features_squared, dim=2).squeeze()        # (N,) = ||wvar||
    del accum_features_squared
    gauss_feat = F.normalize(accum_features, dim=2)                        # (N,1,512) = normalize(wavg)
    del accum_features, accum_contribution, contrib
    torch.cuda.empty_cache()

    # top-0.01% variance Gaussians get their own anchor
    n_high = max(1, int(N * 0.0001))
    _, high_idx = torch.topk(gauss_var, n_high)
    high_mask = torch.zeros(N, dtype=torch.bool, device="cuda")
    high_mask[high_idx] = True
    high_idx_np = high_idx.cpu().numpy()
    normal_idx_np = torch.where(~high_mask)[0].cpu().numpy()

    xyz_np = gaussians.get_xyz.detach().cpu().numpy()
    feat_np = gauss_feat.squeeze(1).detach().cpu().numpy()

    if not total_anchors_xyz:
        raise RuntimeError(
            "No SAM anchors were extracted. Check language_features and --feature_level."
        )
    total_anchors_xyz = np.concatenate(total_anchors_xyz, axis=0)
    total_anchors_features = np.concatenate(total_anchors_features, axis=0)
    total_sampling_points_xyz = np.concatenate(total_sampling_points_xyz, axis=0)
    total_sampling_to_anchor = np.concatenate(total_sampling_to_anchor, axis=0)
    print(f"[CoSAG] SAM anchors: {len(total_anchors_xyz)} | sampling pts: {len(total_sampling_points_xyz)}")

    bind_idx_partial, _ = bind_gaussians_to_anchors_via_sampling(
        xyz_np[normal_idx_np], feat_np[normal_idx_np],
        total_anchors_xyz, total_anchors_features,
        total_sampling_points_xyz, total_sampling_to_anchor,
        k_nearest=2000, similarity_threshold=0.7, batch_size=500)

    n_sam = len(total_anchors_xyz)
    total_anchors_xyz = np.concatenate([total_anchors_xyz, xyz_np[high_idx_np]], axis=0)
    total_anchors_features = np.concatenate([total_anchors_features, feat_np[high_idx_np]], axis=0)

    full_bind = np.zeros(N, dtype=np.int32)
    full_bind[normal_idx_np] = bind_idx_partial
    for i, g in enumerate(high_idx_np):
        full_bind[g] = n_sam + i

    used = np.unique(full_bind)
    old2new = np.full(len(total_anchors_xyz), -1, dtype=np.int32)
    old2new[used] = np.arange(len(used))
    anchor_xyz = total_anchors_xyz[used]
    anchor_feat = total_anchors_features[used]
    g2a = old2new[full_bind]
    assert (g2a >= 0).all()
    print(f"[CoSAG] used anchors: {len(used)} | compression (G/A): {N/len(used):.1f}x")

    anchor_feat = F.normalize(torch.from_numpy(anchor_feat).float().cuda(), dim=1)
    return anchor_xyz, anchor_feat, torch.from_numpy(g2a).long(), gauss_feat.squeeze(1)


def main():
    parser = argparse.ArgumentParser("CoSAG training-free level encoder")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--start_checkpoint", type=str, required=True)
    parser.add_argument("--anchor_feat", choices=["region", "clean", "hybrid"], default="hybrid",
                        help="region=single-view CLIP; clean=multi-view denoised; hybrid=clean(large)+region(small)")
    parser.add_argument("--hybrid_gamma", type=float, default=2.0, help="consistency gate sharpness")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--save_perg", action="store_true",
                        help="also save per-Gaussian aggregated feature (no-binding ceiling diag)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(sys.argv[1:])
    safe_state(args.quiet)

    dataset, opt, pipe = lp.extract(args), op.extract(args), pp.extract(args)
    if dataset.feature_level not in (1, 2, 3):
        parser.error("--feature_level must be one of 1 (fine), 2 (middle), or 3 (coarse)")
    if not dataset.model_path:
        dataset.model_path = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(dataset.model_path, exist_ok=True)
    opt.include_feature = True

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    (model_params, _) = torch.load(
        args.start_checkpoint, map_location="cuda", weights_only=False
    )
    gaussians.restore(model_params, opt)
    bg = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")

    anchor_xyz, anchor_feat, g2a, gauss_feat = build_anchors(dataset, opt, pipe, gaussians, scene, bg)
    t_anchor = time.time() - t0
    if args.anchor_feat in ("clean", "hybrid"):
        # multi-view-clean anchor feature = mean of per-Gaussian (multi-view aggregated) feats
        # over the Gaussians bound to each anchor. Denoises single-view region features.
        Na = anchor_feat.shape[0]; gg = g2a.cuda()
        acc = torch.zeros(Na, 512, device="cuda"); cnt = torch.zeros(Na, device="cuda")
        acc.index_add_(0, gg, gauss_feat.cuda()); cnt.index_add_(0, gg, torch.ones(gg.shape[0], device="cuda"))
        clean = F.normalize(acc / (cnt[:, None] + 1e-9), dim=1)
        empty = cnt < 0.5; clean[empty] = anchor_feat[empty]
        if args.anchor_feat == "clean":
            anchor_feat = clean
            print(f"[CoSAG] multi-view-clean anchor features, empty={int(empty.sum())}")
        else:  # hybrid: consistency-weighted blend. ||scatter-mean of unit per-Gaussian feats|| measures
               # multi-view agreement: ~1 => denoise (clean), ~0 => views disagree (small obj blur) => region.
            consist = (acc / (cnt[:, None] + 1e-9)).norm(dim=1, keepdim=True).clamp(0, 1)  # (Na,1)
            consist[empty] = 0.0
            w = consist ** args.hybrid_gamma                      # sharpen the gate
            anchor_feat = F.normalize(w * clean + (1 - w) * anchor_feat, dim=1)
            print(f"[CoSAG] consistency-hybrid anchor: mean-consist={consist.mean():.3f} "
                  f"(>0.7: {int((consist>0.7).sum())}/{Na}, <0.4: {int((consist<0.4).sum())}/{Na})")
    if args.save_perg:
        torch.save({"per_gauss": gauss_feat.half().cpu()}, args.out.replace(".pt", "_perg.pt"))
        print(f"[CoSAG] saved per-Gaussian features -> {args.out.replace('.pt','_perg.pt')}")

    anchor_recon = anchor_feat
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
    Na = anchor_recon.shape[0]
    Ng = g2a.shape[0]
    # storage estimate (MB): binding idx int16/gauss + codes + codebook
    bind_mb = Ng * 2 / 1024**2
    store_mb = bind_mb + Na * 512 * 2 / 1024**2

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({
        "gaussian_to_anchor_index": g2a,
        "anchor_recon": anchor_recon.half().cpu(),
        "anchor_xyz": torch.from_numpy(anchor_xyz).float(),
        "meta": dict(method="CoSAG", feature_level=dataset.feature_level,
                     anchor_feat=args.anchor_feat, hybrid_gamma=args.hybrid_gamma,
                     Na=Na, Ng=Ng,
                     t_anchor_s=t_anchor, peak_gb=peak_gb, store_mb=store_mb),
    }, args.out)

    print(f"\n{'='*64}\n[CoSAG ENCODE DONE] level={dataset.feature_level}")
    print(f"  anchors={Na}  gaussians={Ng}")
    print(f"  wall-clock (no 20k loop): {t_anchor:.1f}s")
    print(f"  peak GPU mem: {peak_gb:.2f} GB")
    print(f"  est. storage: {store_mb:.2f} MB  (binding {bind_mb:.2f} MB)")
    print(f"  saved -> {args.out}\n{'='*64}")


if __name__ == "__main__":
    main()
