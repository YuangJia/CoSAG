"""Shared feature rendering utilities."""

from __future__ import annotations

import math

import torch

from diff_gaussian_rasterization_feature import (
    GaussianRasterizationSettings as FeatureRasterSettings,
    GaussianRasterizer as FeatureRasterizer,
)
from utils.sh_utils import eval_sh


@torch.no_grad()
def render_features(view, gaussians, per_gaussian_features, pipeline, background):
    """Render explicit per-Gaussian features to a ``(C, H, W)`` tensor."""
    screen = torch.zeros_like(gaussians.get_xyz, requires_grad=False)
    settings = FeatureRasterSettings(
        image_height=int(view.image_height),
        image_width=int(view.image_width),
        tanfovx=math.tan(view.FoVx * 0.5),
        tanfovy=math.tan(view.FoVy * 0.5),
        bg=background,
        scale_modifier=1.0,
        viewmatrix=view.world_view_transform,
        projmatrix=view.full_proj_transform,
        sh_degree=gaussians.active_sh_degree,
        campos=view.camera_center,
        prefiltered=False,
        debug=pipeline.debug,
        antialiasing=pipeline.antialiasing,
        set_feature=False,
    )
    rasterizer = FeatureRasterizer(raster_settings=settings)
    spherical_harmonics = gaussians.get_features.transpose(1, 2).view(
        -1, 3, (gaussians.max_sh_degree + 1) ** 2
    )
    directions = gaussians.get_xyz - view.camera_center.repeat(
        gaussians.get_features.shape[0], 1
    )
    directions = directions / directions.norm(dim=1, keepdim=True)
    colors = torch.clamp_min(
        eval_sh(gaussians.active_sh_degree, spherical_harmonics, directions) + 0.5,
        0.0,
    )
    _, feature_map, _, _ = rasterizer(
        means3D=gaussians.get_xyz,
        means2D=screen,
        shs=None,
        colors_precomp=colors,
        semantic_feature=per_gaussian_features,
        opacities=gaussians.get_opacity,
        scales=gaussians.get_scaling,
        rotations=gaussians.get_rotation,
        cov3D_precomp=None,
    )
    return feature_map

