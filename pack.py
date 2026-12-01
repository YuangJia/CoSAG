"""Pack three CoSAG level artifacts into the final deployable representation."""

from __future__ import annotations

import argparse
import os

import torch

from cosag.codec import pack_artifacts


def parse_ranks(value: str):
    ranks = tuple(int(item) for item in value.split(","))
    if len(ranks) != 3:
        raise argparse.ArgumentTypeError("expected three comma-separated ranks")
    return ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", nargs=3, required=True, metavar=("L1", "L2", "L3"))
    parser.add_argument("--checkpoint", required=True, help="frozen RGB 3DGS checkpoint")
    parser.add_argument("--ranks", type=parse_ranks, default=(16, 32, 128))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    artifacts = [
        torch.load(path, map_location="cpu", weights_only=False) for path in args.levels
    ]
    model_params, _ = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False
    )
    xyz = model_params[1].detach().cpu().numpy()
    payload, stats = pack_artifacts(artifacts, xyz, args.ranks)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(payload, args.out)
    size_mb = os.path.getsize(args.out) / 1e6
    print(
        f"[CoSAG PACK] saved {args.out}\n"
        f"  Gaussians: {stats['gaussian_count']:,}\n"
        f"  anchors: {stats['anchor_count_l1']:,} / "
        f"{stats['anchor_count_l2']:,} / {stats['anchor_count_l3']:,}\n"
        f"  shared-binding match: L2={stats['shared_match_l2']:.1%}, "
        f"L3={stats['shared_match_l3']:.1%}\n"
        f"  coefficients: {stats['coefficient_raw_bytes'] / 1e6:.3f} MB raw int8 "
        f"-> {stats['coefficient_coded_bytes'] / 1e6:.3f} MB LZMA\n"
        f"  binding: {stats['binding_bytes'] / 1e6:.3f} MB; "
        f"basis/mean/scale: "
        f"{(stats['basis_bytes'] + stats['mean_bytes'] + stats['scale_bytes']) / 1e6:.3f} MB\n"
        f"  serialized size: {size_mb:.3f} MB"
    )


if __name__ == "__main__":
    main()
