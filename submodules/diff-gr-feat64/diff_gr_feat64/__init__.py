"""feat64 rasterizer: 64-channel semantic feature render with a WORKING backward
w.r.t. per-Gaussian semantic features (geometry frozen). Built for distillation."""
from typing import NamedTuple
import torch
import torch.nn as nn
from . import _C


class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int
    tanfovx: float
    tanfovy: float
    bg: torch.Tensor
    scale_modifier: float
    viewmatrix: torch.Tensor
    projmatrix: torch.Tensor
    sh_degree: int
    campos: torch.Tensor
    prefiltered: bool
    debug: bool
    antialiasing: bool


class _RasterizeFeat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means3D, colors_precomp, semantic_feature, opacities,
                scales, rotations, cov3Ds_precomp, sh, raster_settings):
        args = (
            raster_settings.bg, means3D, colors_precomp, semantic_feature, opacities,
            scales, rotations, raster_settings.scale_modifier, cov3Ds_precomp,
            raster_settings.viewmatrix, raster_settings.projmatrix,
            raster_settings.tanfovx, raster_settings.tanfovy,
            raster_settings.image_height, raster_settings.image_width,
            sh, raster_settings.sh_degree, raster_settings.campos,
            raster_settings.prefiltered, raster_settings.antialiasing, raster_settings.debug)
        (num_rendered, color, feature_map, radii,
         geomBuffer, binningBuffer, imgBuffer, invdepths) = _C.rasterize_feature_gaussians(*args)
        ctx.num_rendered = num_rendered
        ctx.H = raster_settings.image_height
        ctx.W = raster_settings.image_width
        ctx.save_for_backward(means3D, geomBuffer, binningBuffer, imgBuffer)
        return color, feature_map, radii

    @staticmethod
    def backward(ctx, grad_color, grad_feature, grad_radii):
        means3D, geomBuffer, binningBuffer, imgBuffer = ctx.saved_tensors
        dL_dsem = _C.feature_backward(
            means3D, grad_feature.contiguous(), geomBuffer, binningBuffer, imgBuffer,
            ctx.num_rendered, ctx.H, ctx.W)
        return (None, None, dL_dsem, None, None, None, None, None, None)


class GaussianRasterizer(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def forward(self, means3D, opacities, semantic_feature, colors_precomp,
                scales=None, rotations=None, cov3D_precomp=None, shs=None):
        rs = self.raster_settings
        if shs is None:
            shs = torch.Tensor([])
        if colors_precomp is None:
            colors_precomp = torch.Tensor([])
        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3D_precomp is None:
            cov3D_precomp = torch.Tensor([])
        return _RasterizeFeat.apply(means3D, colors_precomp, semantic_feature, opacities,
                                    scales, rotations, cov3D_precomp, shs, rs)
