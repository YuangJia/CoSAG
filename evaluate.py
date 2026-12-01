"""Evaluate a packed CoSAG artifact on LERF-OVS."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import eval_lerf
from arguments import ModelParams, PipelineParams
from cosag.codec import unpack_artifact
from cosag.query import normalized_relevancy, select_relevancy
from cosag.rendering import render_features
from eval.openclip_encoder import OpenCLIPNetwork
from eval_lerf import eval_gt_lerfdata, get_logger, smooth_cuda
from scene import GaussianModel, Scene
from utils.general_utils import safe_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_params = ModelParams(parser)
    pipeline_params = PipelineParams(parser)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--start_checkpoint", required=True)
    parser.add_argument("--json_folder", required=True)
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--mask_thresh", type=float, default=0.45)
    parser.add_argument("--threshold_grid", default="0.05:0.90:0.05")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    safe_state(args.quiet)
    # The external checkpoint supplies frozen RGB parameters only; language
    # features come from the packed CoSAG artifact.
    args.include_feature = True
    args.num_components_main = 32
    args.num_components_residual = 16

    dataset = model_params.extract(args)
    dataset.model_path = args.output_path
    pipeline = pipeline_params.extract(args)
    os.makedirs(args.output_path, exist_ok=True)
    eval_lerf.logger = get_logger(
        args.dataset_name, log_file=os.path.join(args.output_path, "cosag.log")
    )
    annotations, _, _ = eval_gt_lerfdata(
        Path(args.json_folder) / args.dataset_name, Path(args.output_path)
    )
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
    levels = unpack_artifact(packed, xyz, device="cuda")

    start, stop, step = (float(value) for value in args.threshold_grid.split(":"))
    thresholds = np.arange(start, stop + step / 2, step).tolist()
    clip_model = OpenCLIPNetwork("cuda")
    background = torch.zeros(3, dtype=torch.float32, device="cuda")

    fixed_ious = []
    per_object_ious = []
    localization_hits = 0
    localization_total = 0
    for index in tqdm(indices, desc=f"[CoSAG] {args.dataset_name}"):
        view = views[index]
        annotation = annotations[str(index)]
        prompts = list(annotation)
        clip_model.set_positives(prompts)
        relevancies = []
        for anchor_features, binding in levels:
            rendered = render_features(
                view,
                gaussians,
                anchor_features[binding].contiguous(),
                pipeline,
                background,
            )
            relevancies.append(normalized_relevancy(rendered, clip_model))
        relevancies = torch.stack(relevancies)

        for prompt_index, prompt in enumerate(prompts):
            output, _ = select_relevancy(relevancies[:, prompt_index])
            target = torch.from_numpy(
                annotation[prompt]["mask"].astype(np.uint8)
            ).cuda()

            def iou_at(threshold):
                predicted = smooth_cuda((output > threshold).to(torch.uint8))
                intersection = torch.logical_and(target, predicted).sum()
                union = torch.logical_or(target, predicted).sum().clamp(min=1)
                return float((intersection / union).item())

            fixed_ious.append(iou_at(args.mask_thresh))
            per_object_ious.append(max(iou_at(threshold) for threshold in thresholds))

            peak = int(output.argmax())
            height, width = output.shape
            y, x = divmod(peak, width)
            localization_total += 1
            for box in annotation[prompt]["bboxes"].reshape(-1, 4):
                x1, y1, x2, y2 = box
                if min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(
                    y1, y2
                ):
                    localization_hits += 1
                    break

    message = (
        f"[CoSAG] dataset={args.dataset_name} n={len(fixed_ious)} "
        f"fixed-t({args.mask_thresh:.2f}) mIoU={np.mean(fixed_ious):.4f} "
        f"per-object-t mIoU={np.mean(per_object_ious):.4f} "
        f"localization={localization_hits / max(1, localization_total):.4f}"
    )
    print(message)
    eval_lerf.logger.info(message)


if __name__ == "__main__":
    main()
