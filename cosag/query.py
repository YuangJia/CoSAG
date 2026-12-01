"""Shared rendered-query scoring for the demo and LERF-OVS evaluator."""

import torch
import torch.nn.functional as F


def normalized_relevancy(feature_map, clip_model):
    feature_map = feature_map / (feature_map.norm(dim=0, keepdim=True) + 1e-10)
    return clip_model.get_max_across_quick(feature_map.permute(1, 2, 0)[None])[0]


def select_relevancy(relevancies):
    """Return the selected, rescaled score map and its zero-based level index."""
    maps, contrasts = [], []
    for relevance in relevancies:
        averaged = F.avg_pool2d(
            relevance[None, None], 29, stride=1, padding=14, count_include_pad=False
        )[0, 0]
        regularized = 0.5 * (averaged + relevance)
        maps.append(regularized)
        contrasts.append(regularized.max() - regularized.median())
    chosen = int(torch.stack(contrasts).argmax())
    output = maps[chosen] - maps[chosen].min()
    return torch.clip(output / (output.max() + 1e-9) * 2 - 1, 0, 1), chosen
