"""Render a single text query from a paired RGB/CoSAG checkpoint, without labels."""

import argparse
from pathlib import Path

import torch
from PIL import Image

from arguments import ModelParams, PipelineParams
from cosag.codec import unpack_artifact
from cosag.query import normalized_relevancy, select_relevancy
from cosag.rendering import render_features
from eval.openclip_encoder import OpenCLIPNetwork
from scene import GaussianModel
from scene.dataset_readers import readColmapSceneInfo
from utils.camera_utils import loadCam


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_params = ModelParams(parser)
    pipeline_params = PipelineParams(parser)
    parser.add_argument("--start_checkpoint", required=True, type=Path)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--frame", required=True, help="COLMAP image basename without extension")
    parser.add_argument("--query", required=True, help="Open-vocabulary text query")
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--output", required=True, type=Path, help="Overlay PNG path")
    args = parser.parse_args()
    if not args.query.strip():
        parser.error("--query must not be empty")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be in [0, 1]")
    if args.output.suffix.lower() != ".png":
        parser.error("--output must have a .png extension")
    for path in (args.start_checkpoint, args.artifact):
        if not path.is_file():
            parser.error(f"missing input file: {path}")

    dataset = model_params.extract(args)
    pipeline = pipeline_params.extract(args)
    if not (Path(dataset.source_path) / "sparse" / "0").is_dir():
        parser.error("-s must point to a COLMAP scene with sparse/0")
    # Level 3 is used by the scene reader to form unused feature paths.
    # The demo only reads the packed semantics, never the view feature caches.
    info = readColmapSceneInfo(dataset.source_path, dataset.images, False, 3)
    camera = next((c for c in info.train_cameras if c.image_name == args.frame), None)
    if camera is None:
        parser.error(f"unknown frame {args.frame!r}; for example: {info.train_cameras[0].image_name}")
    view = loadCam(dataset, 0, camera, resolution_scale=1.0)

    checkpoint, _ = torch.load(args.start_checkpoint, map_location="cuda", weights_only=True)
    if len(checkpoint) != 12:
        parser.error("--start_checkpoint must be a frozen RGB-only checkpoint")
    gaussians = GaussianModel(dataset.sh_degree)
    args.include_feature = True  # Do not restore RGB optimizer state.
    gaussians.restore(checkpoint, args, mode="test")
    packed = torch.load(args.artifact, map_location="cpu", weights_only=True)
    levels = unpack_artifact(packed, checkpoint[1].detach().cpu().numpy(), device="cuda")
    clip = OpenCLIPNetwork("cuda")
    clip.set_positives([args.query.strip()])

    background = torch.zeros(3, dtype=torch.float32, device="cuda")
    relevancies = []
    for anchors, binding in levels:
        rendered = render_features(
            view, gaussians, anchors[binding].contiguous(), pipeline, background
        )
        relevancies.append(normalized_relevancy(rendered, clip)[0])
        del rendered
    scores, level = select_relevancy(relevancies)
    mask = scores > args.threshold
    image = view.original_image[:3].permute(1, 2, 0).to(scores.device)
    color = image.new_tensor([0.14, 0.78, 0.45])
    overlay = torch.where(mask[..., None], 0.45 * image + 0.55 * color, image)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((overlay.clamp(0, 1) * 255).round().byte().cpu().numpy()).save(args.output)
    print(f"[CoSAG demo] {args.query!r}, {args.frame}, level {level + 1}, "
          f"{int(mask.sum())} selected pixels. Saved {args.output}")


if __name__ == "__main__":
    main()
