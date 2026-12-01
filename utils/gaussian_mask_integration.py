"""
优化版本：解决显存和速度问题

优化点：
1. 使用稀疏矩阵/字典存储权重（避免显存爆炸）
2. 向量化像素处理（避免双重循环）
3. Top-K策略（只保留每个高斯的前K个mask）
"""

import torch
import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass
from tqdm import tqdm
import os
from collections import defaultdict


@dataclass
class CameraParams:
    """简化的相机参数"""
    R: np.ndarray  # [3, 3] 旋转矩阵
    T: np.ndarray  # [3] 平移向量
    K: np.ndarray  # [3, 3] 内参矩阵
    image_width: int
    image_height: int
    image_name: str = ""

@torch.no_grad()
def build_gaussian_to_mask_mapping(
    gaussians,
    scene,
    dataset,
    device='cuda',
    feature_level=2,
    sample_stride=4,
    weight_threshold=0.01,
    min_confidence=0.3,
    use_ewa=True,
    top_k_masks=10,  # 新增：每个高斯只保留前K个mask
):
    """
    核心接口：从gaussians和scene构建映射（优化版）
    
    Args:
        gaussians: GaussianModel，已加载权重
        scene: Scene对象
        dataset: 数据集配置
        device: 'cuda' or 'cpu'
        feature_level: SAM的level (0, 1, 2, 3)
        sample_stride: 像素采样步长（越大越快，建议2-8）
        weight_threshold: 权重阈值（建议0.005-0.02）
        min_confidence: 最小置信度（建议0.2-0.5）
        use_ewa: 是否使用EWA理论（True更精确但更慢）
        top_k_masks: 每个高斯最多保留前K个mask（节省显存）
        
    Returns:
        dict: {
            'gaussian_to_mask': Tensor[N, 2],  # [view_idx, local_mask_id]
            'gaussian_to_global_mask': Tensor[N],  # 全局mask ID
            'confidence': Tensor[N],  # 置信度
            'global_to_view': Dict,
            'view_to_global': Dict,
            'num_gaussians': int,
            'num_unique_masks': int,
        }
    """
    print("=" * 60)
    print("Gaussian-to-Mask Mapping Pipeline (Optimized)")
    print("=" * 60)
    
    # Step 1: 加载所有相机和SAM masks
    print("\n[Step 1/4] Loading cameras and SAM masks...")
    cameras_list = []
    sam_masks = []
    
    train_cameras = scene.getTrainCameras()
    
    for cam in tqdm(train_cameras, desc="  Loading"):
        camera_params = _extract_camera_params(cam)
        cameras_list.append(camera_params)
        
        mask = cam.get_language_instance_mask(dataset.lf_path, feature_level)[0].to(device).long()
        sam_masks.append(mask)
    
    print(f"  Loaded {len(cameras_list)} views")
    
    # Step 2: 构建全局mask ID映射
    print("\n[Step 2/4] Building global mask ID mapping...")
    global_to_view, view_to_global = _build_global_mapping(sam_masks)
    print(f"  Total unique masks (global): {len(global_to_view)}")
    
    # Step 3: 计算映射（优化版本）
    print("\n[Step 3/4] Computing Gaussian-to-Mask association (optimized)...")
    gaussian_to_global_mask, confidence = _compute_mapping_optimized(
        gaussians=gaussians,
        cameras=cameras_list,
        sam_masks=sam_masks,
        view_to_global=view_to_global,
        device=device,
        sample_stride=sample_stride,
        weight_threshold=weight_threshold,
        min_confidence=min_confidence,
        use_ewa=use_ewa,
        top_k_masks=top_k_masks,
    )
    
    # Step 4: 转换格式
    print("\n[Step 4/4] Converting to view-local format...")
    gaussian_to_mask = _convert_to_view_local_format(
        gaussian_to_global_mask, global_to_view
    )
    
    # 统计
    _print_statistics(gaussian_to_global_mask, confidence, global_to_view)
    
    results = {
        'gaussian_to_mask': gaussian_to_mask,
        'gaussian_to_global_mask': gaussian_to_global_mask,
        'confidence': confidence,
        'global_to_view': global_to_view,
        'view_to_global': view_to_global,
        'num_gaussians': len(gaussians.get_xyz),
        'num_unique_masks': len(global_to_view),
    }
    
    return results


def _extract_camera_params(cam):
    """从标准3DGS Camera提取参数"""
    R = cam.R
    T = cam.T
    
    width = cam.image_width
    height = cam.image_height
    
    focal_x = width / (2 * np.tan(cam.FoVx / 2))
    focal_y = height / (2 * np.tan(cam.FoVy / 2))
    
    K = np.array([
        [focal_x, 0, width / 2],
        [0, focal_y, height / 2],
        [0, 0, 1]
    ], dtype=np.float32)
    
    return CameraParams(
        R=R, T=T, K=K,
        image_width=int(width),
        image_height=int(height),
        image_name=cam.image_name
    )


def _build_global_mapping(sam_masks):
    """构建全局mask ID映射"""
    global_to_view = {}
    view_to_global = {}
    global_id = 0
    
    for view_idx, mask in enumerate(sam_masks):
        unique_ids = torch.unique(mask)
        
        for local_id in unique_ids:
            local_id = local_id.item()
            
            key = (view_idx, local_id)
            view_to_global[key] = global_id
            global_to_view[global_id] = key
            
            global_id += 1
    
    return global_to_view, view_to_global


def _compute_mapping_optimized(
    gaussians,
    cameras,
    sam_masks,
    view_to_global,
    device,
    sample_stride,
    weight_threshold,
    min_confidence,
    use_ewa,
    top_k_masks,
):
    """
    优化版映射计算
    
    关键优化：
    1. 使用字典存储稀疏权重（而非密集矩阵）
    2. 只保留每个高斯的top-K mask
    """
    num_gaussians = len(gaussians.get_xyz)
    
    # 使用字典存储稀疏权重
    # gaussian_weights[gauss_id] = {mask_id: weight, ...}
    gaussian_weights = defaultdict(lambda: defaultdict(float))
    
    for view_idx, (camera, sam_mask) in tqdm(enumerate(zip(cameras, sam_masks))):
        print(f"  Processing view {view_idx + 1}/{len(cameras)}...")
        
        # 处理单个视图（优化版本）
        _process_single_view_optimized(
            gaussians=gaussians,
            camera=camera,
            sam_mask=sam_mask,
            view_idx=view_idx,
            view_to_global=view_to_global,
            gaussian_weights=gaussian_weights,
            device=device,
            sample_stride=sample_stride,
            weight_threshold=weight_threshold,
            use_ewa=use_ewa,
            top_k_masks=top_k_masks,
        )
    
    # 从稀疏字典转换为最终结果
    gaussian_to_mask = torch.full((num_gaussians,), -1, dtype=torch.long, device=device)
    confidence = torch.zeros(num_gaussians, device=device)
    
    for gauss_id in range(num_gaussians):
        if gauss_id in gaussian_weights and len(gaussian_weights[gauss_id]) > 0:
            mask_weights = gaussian_weights[gauss_id]
            
            # 找到权重最大的mask
            best_mask = max(mask_weights.items(), key=lambda x: x[1])
            best_mask_id, best_weight = best_mask
            
            # 计算置信度
            total_weight = sum(mask_weights.values())
            conf = best_weight / total_weight if total_weight > 0 else 0
            
            if conf >= min_confidence:
                gaussian_to_mask[gauss_id] = best_mask_id
                confidence[gauss_id] = conf
    
    return gaussian_to_mask, confidence


def _process_single_view_optimized(
    gaussians,
    camera,
    sam_mask,
    view_idx,
    view_to_global,
    gaussian_weights,
    device,
    sample_stride,
    weight_threshold,
    use_ewa,
    top_k_masks,
):
    """
    优化版单视图处理
    
    关键优化：
    1. 向量化像素处理（避免双重循环）
    2. 批量计算权重
    """
    H, W = sam_mask.shape
    
    # 获取可见高斯
    visible_mask = _get_visible_gaussians(gaussians, camera, device)
    visible_indices = visible_mask.nonzero().squeeze(-1)
    
    if len(visible_indices) == 0:
        return
    
    # 批量投影
    projections = _batch_project_gaussians(
        gaussians, visible_indices, camera, device, use_ewa
    )
    
    # ========== 优化：向量化像素处理 ==========
    # 生成采样像素网格
    v_coords = torch.arange(0, H, sample_stride, device=device)
    u_coords = torch.arange(0, W, sample_stride, device=device)
    
    # 创建网格
    v_grid, u_grid = torch.meshgrid(v_coords, u_coords, indexing='ij')
    pixels = torch.stack([u_grid.flatten(), v_grid.flatten()], dim=1).float()  # [num_pixels, 2]
    
    # 获取对应的mask ID
    mask_ids = sam_mask[v_grid.long(), u_grid.long()].flatten()  # [num_pixels]
    
    num_pixels = len(pixels)
    print(f"      Processing {num_pixels} pixels, {len(visible_indices)} visible gaussians")
    
    # 分批处理像素（避免一次性计算太多）
    batch_size = 2048  # 每次处理1000个像素
    
    for batch_start in range(0, num_pixels, batch_size):
        batch_end = min(batch_start + batch_size, num_pixels)
        
        batch_pixels = pixels[batch_start:batch_end]  # [B, 2]
        batch_mask_ids = mask_ids[batch_start:batch_end]  # [B]
        
        # 批量计算权重 [B, M]
        batch_weights = _compute_pixel_weights_batch(
            batch_pixels, projections, use_ewa, device
        )
        
        # 处理每个像素
        for i in range(len(batch_pixels)):
            local_mask_id = batch_mask_ids[i].item()
            
            # 转换为全局ID
            key = (view_idx, local_mask_id)
            if key not in view_to_global:
                continue
            global_mask_id = view_to_global[key]
            
            # 获取该像素对所有高斯的权重
            pixel_weights = batch_weights[i]  # [M]
            
            # 过滤低权重
            valid_mask = pixel_weights > weight_threshold
            valid_indices = visible_indices[valid_mask]
            valid_weights = pixel_weights[valid_mask]
            
            # 累加权重
            for gauss_idx, weight in zip(valid_indices.cpu().numpy(), valid_weights.cpu().numpy()):
                gaussian_weights[int(gauss_idx)][global_mask_id] += float(weight)
    
    # ========== Top-K剪枝 ==========
    # 只保留每个高斯的前K个mask（节省内存）
    for gauss_id in gaussian_weights.keys():
        if len(gaussian_weights[gauss_id]) > top_k_masks:
            # 保留权重最大的K个
            top_items = sorted(
                gaussian_weights[gauss_id].items(),
                key=lambda x: x[1],
                reverse=True
            )[:top_k_masks]
            # gaussian_weights[gauss_id] = dict(top_items)
            gaussian_weights[gauss_id] = defaultdict(float, top_items)

def _get_visible_gaussians(gaussians, camera, device):
    """获取在相机视锥内的高斯"""
    xyz = gaussians.get_xyz
    
    R = torch.from_numpy(camera.R).float().to(device)
    T = torch.from_numpy(camera.T).float().to(device)
    xyz_cam = torch.matmul(xyz, R.T) + T
    
    visible = xyz_cam[:, 2] > 0.01
    
    K = torch.from_numpy(camera.K).float().to(device)
    depths = xyz_cam[:, 2]
    uv = torch.zeros(len(xyz), 2, device=device)
    uv[:, 0] = (K[0, 0] * xyz_cam[:, 0] / depths) + K[0, 2]
    uv[:, 1] = (K[1, 1] * xyz_cam[:, 1] / depths) + K[1, 2]
    
    visible &= (uv[:, 0] >= 0) & (uv[:, 0] < camera.image_width)
    visible &= (uv[:, 1] >= 0) & (uv[:, 1] < camera.image_height)
    
    return visible


def _batch_project_gaussians(gaussians, indices, camera, device, use_ewa):
    """批量投影高斯"""
    xyz = gaussians.get_xyz[indices]
    
    R = torch.from_numpy(camera.R).float().to(device)
    T = torch.from_numpy(camera.T).float().to(device)
    K = torch.from_numpy(camera.K).float().to(device)
    
    xyz_cam = torch.matmul(xyz, R.T) + T
    depths = xyz_cam[:, 2]
    
    M = len(indices)
    mean_2d = torch.zeros(M, 2, device=device)
    mean_2d[:, 0] = (K[0, 0] * xyz_cam[:, 0] / depths) + K[0, 2]
    mean_2d[:, 1] = (K[1, 1] * xyz_cam[:, 1] / depths) + K[1, 2]
    
    if use_ewa:
        scales = gaussians.get_scaling[indices]
        rotations = gaussians.get_rotation[indices]
        
        cov_3d = _build_covariance_batch(scales, rotations, device)
        
        cov_cam = torch.bmm(
            torch.bmm(R.unsqueeze(0).expand(M, -1, -1), cov_3d),
            R.T.unsqueeze(0).expand(M, -1, -1)
        )
        
        fx, fy = K[0, 0], K[1, 1]
        x, y, z = xyz_cam[:, 0], xyz_cam[:, 1], xyz_cam[:, 2]
        
        J = torch.zeros(M, 2, 3, device=device)
        J[:, 0, 0] = fx / z
        J[:, 0, 2] = -fx * x / (z * z)
        J[:, 1, 1] = fy / z
        J[:, 1, 2] = -fy * y / (z * z)
        
        cov_2d = torch.bmm(torch.bmm(J, cov_cam), J.transpose(1, 2))
        cov_2d += torch.eye(2, device=device).unsqueeze(0) * 1e-4
    else:
        cov_2d = torch.eye(2, device=device).unsqueeze(0).repeat(M, 1, 1) * 25.0
    
    return {'mean_2d': mean_2d, 'cov_2d': cov_2d}


def _build_covariance_batch(scales, rotations, device):
    """从scale和rotation构建3D协方差矩阵"""
    M = len(scales)
    
    R = _quat_to_rotation_matrix_batch(rotations, device)
    
    S_sq = torch.zeros(M, 3, 3, device=device)
    S_sq[:, 0, 0] = scales[:, 0] ** 2
    S_sq[:, 1, 1] = scales[:, 1] ** 2
    S_sq[:, 2, 2] = scales[:, 2] ** 2
    
    cov = torch.bmm(torch.bmm(R, S_sq), R.transpose(1, 2))
    
    return cov


def _quat_to_rotation_matrix_batch(quats, device):
    """批量四元数转旋转矩阵"""
    quats = quats / torch.norm(quats, dim=-1, keepdim=True)
    
    w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    
    M = len(quats)
    R = torch.zeros(M, 3, 3, device=device)
    
    R[:, 0, 0] = 1 - 2*y*y - 2*z*z
    R[:, 0, 1] = 2*x*y - 2*w*z
    R[:, 0, 2] = 2*x*z + 2*w*y
    
    R[:, 1, 0] = 2*x*y + 2*w*z
    R[:, 1, 1] = 1 - 2*x*x - 2*z*z
    R[:, 1, 2] = 2*y*z - 2*w*x
    
    R[:, 2, 0] = 2*x*z - 2*w*y
    R[:, 2, 1] = 2*y*z + 2*w*x
    R[:, 2, 2] = 1 - 2*x*x - 2*y*y
    
    return R


def _compute_pixel_weights_batch(pixels, projections, use_ewa, device):
    """
    批量计算像素权重（向量化版本）
    
    Args:
        pixels: [B, 2] 像素坐标
        projections: dict with 'mean_2d' [M, 2] and 'cov_2d' [M, 2, 2]
        use_ewa: bool
        device: torch.device
        
    Returns:
        weights: [B, M] 每个像素对每个高斯的权重
    """
    mean_2d = projections['mean_2d']  # [M, 2]
    cov_2d = projections['cov_2d']    # [M, 2, 2]
    
    B = len(pixels)
    M = len(mean_2d)
    
    # 计算差值 [B, M, 2]
    diff = pixels.unsqueeze(1) - mean_2d.unsqueeze(0)  # [B, 1, 2] - [1, M, 2] -> [B, M, 2]
    
    if use_ewa:
        # EWA理论
        cov_inv = torch.inverse(cov_2d)  # [M, 2, 2]
        
        # 计算 Mahalanobis距离
        # d^2 = diff^T @ Σ^-1 @ diff for each (pixel, gaussian) pair
        
        # [B, M, 2] @ [M, 2, 2] -> [B, M, 2]
        temp = torch.einsum('bmi,mij->bmj', diff, cov_inv)
        
        # [B, M, 2] * [B, M, 2] -> [B, M]
        mahalanobis_sq = torch.sum(temp * diff, dim=-1)
        
        weights = torch.exp(-0.5 * mahalanobis_sq)
    else:
        # 简化版本：欧氏距离
        distances = torch.norm(diff, dim=-1)  # [B, M]
        weights = torch.exp(-distances ** 2 / (2 * 5.0 ** 2))
    
    return weights


def _convert_to_view_local_format(gaussian_to_global_mask, global_to_view):
    """转换为 (view_idx, local_mask_id) 格式"""
    N = len(gaussian_to_global_mask)
    gaussian_to_mask = torch.full((N, 2), -1, dtype=torch.long)
    
    for i in range(N):
        global_id = gaussian_to_global_mask[i].item()
        
        if global_id != -1 and global_id in global_to_view:
            view_idx, local_id = global_to_view[global_id]
            gaussian_to_mask[i, 0] = view_idx
            gaussian_to_mask[i, 1] = local_id
    
    return gaussian_to_mask


def _print_statistics(gaussian_to_global_mask, confidence, global_to_view):
    """打印统计信息"""
    num_gaussians = len(gaussian_to_global_mask)
    matched = (gaussian_to_global_mask != -1).sum().item()
    
    print(f"\n{'='*60}")
    print("Statistics:")
    print(f"{'='*60}")
    print(f"Total Gaussians: {num_gaussians}")
    print(f"Matched Gaussians: {matched} ({matched/num_gaussians*100:.1f}%)")
    print(f"Unmatched Gaussians: {num_gaussians - matched}")
    
    if matched > 0:
        print(f"Average Confidence: {confidence[confidence > 0].mean():.3f}")
        
        unique_masks = torch.unique(gaussian_to_global_mask[gaussian_to_global_mask != -1])
        counts = []
        for mask_id in unique_masks:
            count = (gaussian_to_global_mask == mask_id).sum().item()
            counts.append(count)
        
        counts = np.array(counts)
        print(f"\nGaussians per mask:")
        print(f"  Mean: {counts.mean():.1f}")
        print(f"  Median: {np.median(counts):.1f}")
        print(f"  Std: {counts.std():.1f}")
        print(f"  Min: {counts.min()}")
        print(f"  Max: {counts.max()}")
    
    print(f"\nTotal Unique Masks (global): {len(global_to_view)}")


# ============================================
#           辅助工具函数
# ============================================

def save_mapping_results(results, save_path):
    """保存映射结果"""
    save_dict = {
        'gaussian_to_mask': results['gaussian_to_mask'].cpu(),
        'gaussian_to_global_mask': results['gaussian_to_global_mask'].cpu(),
        'confidence': results['confidence'].cpu(),
        'global_to_view': results['global_to_view'],
        'view_to_global': results['view_to_global'],
        'num_gaussians': results['num_gaussians'],
        'num_unique_masks': results['num_unique_masks'],
    }
    
    torch.save(save_dict, save_path)
    print(f"\nResults saved to: {save_path}")


def load_mapping_results(load_path):
    """加载映射结果"""
    results = torch.load(load_path)
    print(f"Loaded mapping results from: {load_path}")
    print(f"  Gaussians: {results['num_gaussians']}")
    print(f"  Unique Masks: {results['num_unique_masks']}")
    
    return results


def query_gaussian_mask(gauss_id, results):
    """查询单个高斯的mask信息"""
    view_idx = results['gaussian_to_mask'][gauss_id, 0].item()
    local_mask_id = results['gaussian_to_mask'][gauss_id, 1].item()
    global_mask_id = results['gaussian_to_global_mask'][gauss_id].item()
    conf = results['confidence'][gauss_id].item()
    
    return {
        'view_idx': view_idx,
        'local_mask_id': local_mask_id,
        'global_mask_id': global_mask_id,
        'confidence': conf,
    }


# ============================================
#           使用示例
# ============================================

if __name__ == "__main__":
    """
    使用示例
    """
    # 在training函数中调用
    def example_usage(gaussians, scene, dataset, args):
        # 构建映射
        results = build_gaussian_to_mask_mapping(
            gaussians=gaussians,
            scene=scene,
            dataset=dataset,
            device='cuda',
            feature_level=args.feature_level,
            sample_stride=4,
            weight_threshold=0.01,
            min_confidence=0.3,
            use_ewa=True,
        )
        
        # 保存
        save_mapping_results(results, "gaussian_mask_mapping.pth")
        
        # 查询示例
        info = query_gaussian_mask(100, results)
        print(f"\nGaussian 100:")
        print(f"  View: {info['view_idx']}")
        print(f"  Local Mask ID: {info['local_mask_id']}")
        print(f"  Confidence: {info['confidence']:.3f}")
        
        return results
