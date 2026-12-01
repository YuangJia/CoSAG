"""Evaluate the coarse level of a packed CoSAG artifact on 3D-OVS."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import eval_3d_ovs
from arguments import ModelParams, PipelineParams
from cosag.codec import unpack_artifact
from cosag.rendering import render_features
from eval.openclip_encoder import OpenCLIPNetwork
from eval_3d_ovs import (
    eval_gt_ovsdata,
    get_logger,
    segmentation_process_cuda,
    segmentation_process_cuda_room,
)
from scene import GaussianModel, Scene
from utils.general_utils import safe_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_params = ModelParams(parser)
    pipeline_params = PipelineParams(parser)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--start_checkpoint", required=True)
    parser.add_argument("--gt_mask_dir", required=True)
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument(
        "--mask_threshs",
        default="0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    safe_state(args.quiet)
    args.include_feature = True
    args.num_components_main = 32
    args.num_components_residual = 16

    dataset = model_params.extract(args)
    dataset.model_path = args.output_path
    pipeline = pipeline_params.extract(args)
    os.makedirs(args.output_path, exist_ok=True)
    eval_3d_ovs.logger = get_logger(
        args.dataset_name, log_file=os.path.join(args.output_path, "cosag_3dovs.log")
    )
    annotations, _ = eval_gt_ovsdata(args.gt_mask_dir, Path(args.output_path))
    indices = [int(index) for index in annotations]

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, shuffle=False)
    views = scene.getTrainCameras()
    checkpoint, _ = torch.load(
        args.start_checkpoint, map_location="cuda", weights_only=False
    )
    xyz = checkpoint[1].detach().cpu().numpy()
    gaussians.restore(checkpoint, args, mode="test")
    packed = torch.load(args.artifact, map_location="cpu", weights_only=False)
    coarse_features, coarse_binding = unpack_artifact(
        packed, xyz, device="cuda"
    )[-1]
    per_gaussian = coarse_features[coarse_binding].contiguous()
    background = torch.zeros(3, dtype=torch.float32, device="cuda")

    rendered = {}
    for index in tqdm(indices, desc=f"[CoSAG 3D-OVS] {args.dataset_name}"):
        feature_map = render_features(
            views[index], gaussians, per_gaussian, pipeline, background
        )
        feature_map = feature_map / (feature_map.norm(dim=0, keepdim=True) + 1e-10)
        rendered[index] = feature_map.permute(1, 2, 0)

    clip_model = OpenCLIPNetwork("cuda")
    thresholds = [float(value) for value in args.mask_threshs.split(",")]
    scores = {}
    for threshold in thresholds:
        for index in indices:
            annotation = annotations[f"{index:0>2}"]
            prompts = list(annotation)
            clip_model.set_positives(
                prompts + ["wood table"]
                if args.dataset_name == "room"
                else prompts
            )
            evaluator = (
                segmentation_process_cuda_room
                if args.dataset_name == "room"
                else segmentation_process_cuda
            )
            ious, _ = evaluator(
                rendered[index][None],
                clip_model,
                threshold,
                annotation,
                prompts,
                Path(args.output_path),
            )
            for prompt, iou in zip(prompts, ious):
                scores.setdefault((index, prompt), {})[threshold] = iou

    keys = list(scores)
    scene_results = {
        threshold: float(np.mean([scores[key][threshold] for key in keys]))
        for threshold in thresholds
    }
    best_threshold = max(scene_results, key=scene_results.get)
    per_object = float(np.mean([max(scores[key].values()) for key in keys]))
    message = (
        f"[CoSAG 3D-OVS] dataset={args.dataset_name} "
        f"scene-best mIoU={scene_results[best_threshold]:.4f}@{best_threshold:.2f} "
        f"per-object-t mIoU={per_object:.4f} n={len(keys)}"
    )
    print(message)
    eval_3d_ovs.logger.info(message)


if __name__ == "__main__":
    main()
