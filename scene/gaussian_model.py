import torch
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation
from utils.vq_utils import softmax_to_topk_soft_code
from decoders.semantic_decoder import HierarchicalWeightDecoder

class GaussianModel:
    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm

        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log
        self.covariance_activation = build_covariance_from_scaling_rotation
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.rotation_activation = torch.nn.functional.normalize

    def __init__(self, sh_degree: int):
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self._language_feature_codebooks = None
        self._language_feature_weights = None
        self._language_feature_indices = None
        self.mlp_semantic = None

        self._anchor_xyz = torch.empty(0)            # Anchor point coordinates (optional)
        self._anchor_main_feat = torch.empty(0)      # main feature
        self._anchor_residual_feat = torch.empty(0)  # residual feature
        self._gaussian_to_anchor_index = torch.empty(0, dtype=torch.long) # gaussian's anchor point index

        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.semantic_optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.semantic_decoder = None
        self.setup_functions()

    def capture(self, include_feature=False):
        if include_feature:
            assert self._language_feature_codebooks is not None, "language feature codebooks is None"
            decoder_dict = {'decoder': self.semantic_decoder.state_dict()}
            return (
                self.active_sh_degree,
                self._xyz,
                self._features_dc,
                self._features_rest,
                self._scaling,
                self._rotation,
                self._opacity,
                decoder_dict,
                self._language_feature_codebooks,
                self.max_radii2D,
                self.xyz_gradient_accum,
                self.denom,
                self.optimizer.state_dict(),
                self.semantic_optimizer.state_dict(),
                self.spatial_lr_scale,
                self._anchor_xyz,
                self._anchor_main_feat,
                self._anchor_residual_feat,
                self._gaussian_to_anchor_index,
            )
        else:
            return (
                self.active_sh_degree,
                self._xyz,
                self._features_dc,
                self._features_rest,
                self._scaling,
                self._rotation,
                self._opacity,
                self.max_radii2D,
                self.xyz_gradient_accum,
                self.denom,
                self.optimizer.state_dict(),
                self.spatial_lr_scale,
            )

    def restore(self, model_args, training_args, mode='train'):
        if len(model_args) == 15:
            (
                self.active_sh_degree,
                self._xyz,
                self._features_dc,
                self._features_rest,
                self._scaling,
                self._rotation,
                self._opacity,
                decoder_dict,
                self._language_feature_codebooks,
                self.max_radii2D,
                xyz_gradient_accum,
                denom,
                opt_dict,
                semantic_opt_dict,
                self.spatial_lr_scale,
            ) = model_args
            if decoder_dict is not None and self.semantic_decoder is None:
                self.semantic_decoder = HierarchicalWeightDecoder(
                    num_components_main=training_args.num_components_main,
                    num_components_residual=training_args.num_components_residual,
                    codebook_size=self._language_feature_codebooks.shape[1]
                ).cuda()
                self.semantic_decoder.load_state_dict(decoder_dict['decoder'])
                self.semantic_decoder = self.semantic_decoder.train()
                if mode != 'train':
                    self.semantic_decoder.eval()
                else:
                    self.optimizer.load_state_dict(opt_dict)
                    self.semantic_optimizer.load_state_dict(semantic_opt_dict)
        elif len(model_args) == 19:
            (
                self.active_sh_degree,
                self._xyz,
                self._features_dc,
                self._features_rest,
                self._scaling,
                self._rotation,
                self._opacity,
                decoder_dict,
                self._language_feature_codebooks,
                self.max_radii2D,
                xyz_gradient_accum,
                denom,
                opt_dict,
                semantic_opt_dict,
                self.spatial_lr_scale,
                self._anchor_xyz,
                self._anchor_main_feat,
                self._anchor_residual_feat,
                self._gaussian_to_anchor_index,
            ) = model_args

            if decoder_dict is not None and self.semantic_decoder is None:
                self.semantic_decoder = HierarchicalWeightDecoder(
                    num_components_main=training_args.num_components_main,
                    num_components_residual=training_args.num_components_residual,
                    codebook_size=self._language_feature_codebooks.shape[1]
                ).cuda()
                state_dict = decoder_dict['decoder']
                self.semantic_decoder.load_state_dict(state_dict, strict=False)
                if mode == 'train':
                    self.semantic_decoder.train()
                    self.optimizer.load_state_dict(opt_dict)
                    self.semantic_optimizer.load_state_dict(semantic_opt_dict)
                else:
                    self.semantic_decoder.eval()
        elif len(model_args) == 12:
            (
                self.active_sh_degree,
                self._xyz,
                self._features_dc,
                self._features_rest,
                self._scaling,
                self._rotation,
                self._opacity,
                self.max_radii2D,
                xyz_gradient_accum,
                denom,
                opt_dict,
                self.spatial_lr_scale,
            ) = model_args
            if not training_args.include_feature:
                self.optimizer.load_state_dict(opt_dict)
        if mode == 'train':
            self.training_setup(training_args)
            self.xyz_gradient_accum = xyz_gradient_accum
            self.denom = denom
        print(f"Actual Gaussian number:{len(self._xyz)}")

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_features(self):
        return torch.cat((self._features_dc, self._features_rest), dim=1)

    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    @property
    def get_num_gaussians(self):
        return self._xyz.shape[0]

    @property
    def get_language_feature_codebooks(self):
        if self._language_feature_codebooks is not None:
            return self._language_feature_codebooks
        raise ValueError("language feature codebooks is None")

    def get_covariance(self, scaling_modifier=1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd: BasicPointCloud, spatial_lr_scale: float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0] = fused_color
        features[:, 3:, 1:] = 0.0

        dist2 = torch.clamp_min(
            distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 1e-7
        )
        scales = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1
        opacities = inverse_sigmoid(0.1 * torch.ones((fused_point_cloud.shape[0], 1), device="cuda"))
        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
    
    def get_normalized_xyz(self):
        min_coords = torch.min(self._xyz, dim=0)[0].detach()
        max_coords = torch.max(self._xyz, dim=0)[0].detach()

        self.center = (min_coords + max_coords) / 2.0
        extent = (max_coords - min_coords)
        self.scale = extent.max() / 2.0

        normalized_xyz = (self._xyz.detach() - self.center) / self.scale
        return torch.clamp(normalized_xyz, min=-1.0, max=1.0)

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        if training_args.include_feature:
            self.semantic_densification_mask = torch.zeros(
                self.get_xyz.shape[0], dtype=torch.bool, device="cuda"
            )

            if self._language_feature_codebooks is None:
                language_feature_codebooks = torch.randn(
                    (training_args.vq_layer_num, training_args.codebook_size, 512),
                    device="cuda"
                )
                self._language_feature_codebooks = nn.Parameter(
                    language_feature_codebooks.requires_grad_(True)
                )
                if self._anchor_xyz is not None:
                    num_anchors = self._anchor_xyz.shape[0]
                    self._anchor_main_feat = nn.Parameter(
                        torch.zeros((num_anchors, training_args.num_components_main), device="cuda").requires_grad_(True)
                    )
                    self._anchor_residual_feat = nn.Parameter(
                        torch.zeros((num_anchors, training_args.num_components_residual), device="cuda").requires_grad_(True)
                    )

            if self.semantic_optimizer is None:
                self.semantic_decoder = HierarchicalWeightDecoder(
                    num_components_main=training_args.num_components_main,
                    num_components_residual=training_args.num_components_residual,
                    codebook_size=training_args.codebook_size
                ).cuda()

                trainable_parameters = [
                    {
                        'params': self.semantic_decoder.parameters(),
                        'weight_decay': 1e-6,
                        'lr': 0.0025
                    },
                ]
                self.semantic_optimizer = torch.optim.Adam(
                    trainable_parameters, betas=(0.9, 0.99)
                )

            l = [
                {'params': self._language_feature_codebooks,'lr': training_args.language_feature_lr,'name': "language_feature"},
                {'params': [self._anchor_main_feat], 'lr': training_args.main_feat_lr, "name": "anchor_main"},
                {'params': [self._anchor_residual_feat], 'lr': training_args.residual_feat_lr, "name": "anchor_residual"}
            ]

            self._xyz.requires_grad_(False)
            self._features_dc.requires_grad_(False)
            self._features_rest.requires_grad_(False)
            self._scaling.requires_grad_(False)
            self._rotation.requires_grad_(False)
            self._opacity.requires_grad_(False)

        else:
            l = [
                {
                    'params': [self._xyz],
                    'lr': training_args.position_lr_init * self.spatial_lr_scale,
                    'name': "xyz"
                },
                {
                    'params': [self._features_dc],
                    'lr': training_args.feature_lr,
                    'name': "f_dc"
                },
                {
                    'params': [self._features_rest],
                    'lr': training_args.feature_lr / 20.0,
                    'name': "f_rest"
                },
                {
                    'params': [self._opacity],
                    'lr': training_args.opacity_lr,
                    'name': "opacity"
                },
                {
                    'params': [self._scaling],
                    'lr': training_args.scaling_lr,
                    'name': "scaling"
                },
                {
                    'params': [self._rotation],
                    'lr': training_args.rotation_lr,
                    'name': "rotation"
                },
            ]

        if self.optimizer is None:
            self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

        self.xyz_scheduler_args = get_expon_lr_func(
            lr_init=training_args.position_lr_init * self.spatial_lr_scale,
            lr_final=training_args.position_lr_final * self.spatial_lr_scale,
            lr_delay_mult=training_args.position_lr_delay_mult,
            max_steps=training_args.position_lr_max_steps
        )
    
    def training_setup_for_anchor(self, training_args):
        l = [
            {'params': self._language_feature_codebooks,'lr': training_args.language_feature_lr,'name': "language_feature"},
            {'params': [self._anchor_main_feat], 'lr': training_args.main_feat_lr, "name": "anchor_main"},
            {'params': [self._anchor_residual_feat], 'lr': training_args.residual_feat_lr, "name": "anchor_residual"}
        ]
        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)


    def compute_bound_from_xyz(self):
        if isinstance(self._xyz, torch.Tensor):
            xyz = self._xyz.detach().cpu()
        else:
            xyz = torch.from_numpy(np.array(self._xyz))

        min_vals = torch.min(xyz, dim=0).values
        max_vals = torch.max(xyz, dim=0).values

        margin = 0.1
        min_vals -= margin
        max_vals += margin

        bound = [
            [min_vals[0].item(), max_vals[0].item()],
            [min_vals[1].item(), max_vals[1].item()],
            [min_vals[2].item(), max_vals[2].item()]
        ]
        return bound

    def update_learning_rate(self, iteration):
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        for i in range(self._features_dc.shape[1] * self._features_dc.shape[2]):
            l.append(f'f_dc_{i}')
        for i in range(self._features_rest.shape[1] * self._features_rest.shape[2]):
            l.append(f'f_rest_{i}')
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append(f'scale_{i}')
        for i in range(self._rotation.shape[1]):
            l.append(f'rot_{i}')
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]
        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate(
            (xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1
        )
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def reset_opacity(self):
        opacities_new = inverse_sigmoid(
            torch.min(self.get_opacity, torch.ones_like(self.get_opacity) * 0.01)
        )
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(
                    group["params"][0][mask].requires_grad_(True)
                )
                self.optimizer.state[group['params'][0]] = stored_state
                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(
                    group["params"][0][mask].requires_grad_(True)
                )
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat(
                    (stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0
                )
                stored_state["exp_avg_sq"] = torch.cat(
                    (stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0
                )

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(
                    torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True)
                )
                self.optimizer.state[group['params'][0]] = stored_state
                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(
                    torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True)
                )
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def densification_postfix(
        self,
        new_xyz,
        new_features_dc,
        new_features_rest,
        new_opacities,
        new_scaling,
        new_rotation,
    ):
        d = {
            "xyz": new_xyz,
            "f_dc": new_features_dc,
            "f_rest": new_features_rest,
            "opacity": new_opacities,
            "scaling": new_scaling,
            "rotation": new_rotation,
        }

        optimizable_tensors = self.cat_tensors_to_optimizer(d)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def densify_semantic_anchors(self):
        if self.semantic_decoder is None:
            return

        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0
        grads_norm = torch.norm(grads, dim=-1)

        threshold = torch.quantile(grads_norm, 0.90)
        top_grad_mask = grads_norm >= threshold
        mask_to_densify = torch.logical_and(
            top_grad_mask, ~self.semantic_densification_mask
        )
        n_selected = mask_to_densify.sum().item()

        if n_selected > 0:
            print(
                f"[Semantic Densification] Threshold: {threshold:.6f}. Trigger points: {n_selected}."
            )
            self.semantic_densification_mask[mask_to_densify] = True

            old_param_ref, new_param = self.semantic_decoder.evolve_semantics(
                all_points=self._xyz.detach(),
                mask_to_densify=mask_to_densify,
            )

            if new_param is not None:
                self._update_semantic_optimizer_param(old_param_ref, new_param)

        self.xyz_gradient_accum.zero_()
        self.denom.zero_()
        torch.cuda.empty_cache()

    def _update_semantic_optimizer_param(self, old_param_ref, new_param):
        replace_count = 0
        for group in self.semantic_optimizer.param_groups:
            for i, p in enumerate(group["params"]):
                if p is old_param_ref:
                    if p in self.semantic_optimizer.state:
                        del self.semantic_optimizer.state[p]
                    group["params"][i] = new_param
                    replace_count += 1

        if replace_count == 0:
            print("Error: Old parameter reference NOT found in Semantic Optimizer!")
        elif replace_count > 1:
            print(
                f"Warning: Parameter found {replace_count} times in optimizer. All occurrences replaced."
            )
        else:
            print(
                f"Optimizer: Successfully replaced param. Shape: {old_param_ref.shape} -> {new_param.shape}"
            )

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        n_init_points = self.get_xyz.shape[0]
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[: grads.shape[0]] = grads.squeeze()

        selected_pts_mask = torch.where(
            padded_grad >= grad_threshold, True, False
        )
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values
            > self.percent_dense * scene_extent,
        )

        stds = self.get_scaling[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N, 1, 1)
        new_xyz = (
            torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1)
            + self.get_xyz[selected_pts_mask].repeat(N, 1)
        )
        new_scaling = self.scaling_inverse_activation(
            self.get_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N)
        )
        new_rotation = self._rotation[selected_pts_mask].repeat(N, 1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N, 1, 1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N, 1)

        self.densification_postfix(
            new_xyz,
            new_features_dc,
            new_features_rest,
            new_opacity,
            new_scaling,
            new_rotation,
        )

        prune_filter = torch.cat(
            (
                selected_pts_mask,
                torch.zeros(
                    N * selected_pts_mask.sum(), device="cuda", dtype=torch.bool
                ),
            )
        )
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        selected_pts_mask = torch.where(
            torch.norm(grads, dim=-1) >= grad_threshold, True, False
        )
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values
            <= self.percent_dense * scene_extent,
        )

        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]

        self.densification_postfix(
            new_xyz,
            new_features_dc,
            new_features_rest,
            new_opacities,
            new_scaling,
            new_rotation,
        )

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(
                torch.logical_or(prune_mask, big_points_vs), big_points_ws
            )

        self.prune_points(prune_mask)
        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(
            viewspace_point_tensor.grad[update_filter, :2], dim=-1, keepdim=True
        )
        self.denom[update_filter] += 1

    def get_render_weights(self, k):
        logits = self._language_feature_logits
        layer_num, codebook_size, _ = self._language_feature_codebooks.shape
        weights = []
        for i in range(layer_num):
            soft_code = softmax_to_topk_soft_code(
                logits[:, i * codebook_size : (i + 1) * codebook_size], k
            )
            weights.append(soft_code)
        return torch.cat(weights, dim=-1).float()

    def compute_feature_maps(self, language_feature_weight_map):
        D, H, W = language_feature_weight_map.shape
        language_feature_weight_map = language_feature_weight_map.view(D, -1)
        language_features = []
        layer_num, codebook_size, _ = self._language_feature_codebooks.shape

        for i in range(layer_num):
            language_feature = (
                self.get_language_feature_codebooks[i].T
                @ language_feature_weight_map[
                    i * codebook_size : (i + 1) * codebook_size
                ]
            )
            language_feature = language_feature.view(512, H, W)
            if i > 0:
                language_feature += language_features[-1].detach()
            language_features.append(language_feature)

        return torch.stack(language_features, dim=1)

    def compute_layer_feature_map(self, language_feature_weight_map, layer_idx):
        D, H, W = language_feature_weight_map.shape
        language_feature_weight_map = language_feature_weight_map.view(D, -1)
        layer_num, codebook_size, _ = self._language_feature_codebooks.shape

        for i in range(layer_idx + 1):
            language_feature = (
                self.get_language_feature_codebooks[i].T
                @ language_feature_weight_map[
                    i * codebook_size : (i + 1) * codebook_size
                ]
            )
            language_feature = language_feature.view(512, H, W)
            if i > 0:
                language_feature += language_feature_before
            language_feature_before = language_feature

        return language_feature

    def compute_final_feature_map(self, language_feature_weight_map):
        D, H, W = language_feature_weight_map.shape
        language_feature_weight_map = language_feature_weight_map.view(D, -1)
        language_feature = (
            self.get_language_feature_codebooks.view(-1, 512).T
            @ language_feature_weight_map
        )
        language_feature = language_feature.view(512, H, W)
        return language_feature