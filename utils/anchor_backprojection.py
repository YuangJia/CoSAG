import numpy as np
import cv2
import torch
from scipy import ndimage

def extract_anchors_from_view(invdepth, view, dataset, feature_level=3, min_mask_pixels=10):
    """
    Args:
        invdepth: (H, W) tensor - Inverse depth map
        view: Camera object
        dataset: ModelParams
        feature_level: int -  (0:default, 1:s, 2:m, 3:l)
        min_mask_pixels: int - Minimum mask pixel count threshold
    
    Returns:
        anchors_xyz: (N, 3) numpy array - 3D coordinates of anchor 
        anchors_features: (N, 512) numpy array - language features of anchor
    """
    H, W = invdepth.shape
    device = invdepth.device
    fx = W / (2 * np.tan(view.FoVx / 2))
    fy = H / (2 * np.tan(view.FoVy / 2))
    cx, cy = W / 2, H / 2
    language_feature_path, mask_path = view.get_langfeature_and_masks(language_feature_dir=dataset.lf_path)

    trans_w2c = view.world_view_transform.transpose(0, 1).to(device)
    trans_c2w = torch.inverse(trans_w2c)
    invdepth = torch.clamp(invdepth, min=1e-5)
    depth_map = 1.0 / invdepth
    seg_map_full = np.load(mask_path)  # (4, H, W)
    features = np.load(language_feature_path)  # (N_total, 512)
    seg_map = seg_map_full[feature_level]  # (H, W)
    
    if seg_map.shape != (H, W):
        print("shapes between sam and image are not same!")
        seg_map = cv2.resize(seg_map.astype(np.int32), (W, H), interpolation=cv2.INTER_NEAREST)
    
    anchors_xyz = []
    anchors_features = []
    unique_ids = np.unique(seg_map)
    valid_ids = unique_ids[unique_ids >= 0]
    
    for mask_id in valid_ids:
        mask = (seg_map == mask_id)
        ys, xs = np.where(mask)
        
        if len(xs) < min_mask_pixels:
            continue
        
        cx_2d = xs.mean()
        cy_2d = ys.mean()
        mask_depths = depth_map.cpu().numpy()[mask]
        valid_depths = mask_depths[mask_depths > 0]
        if len(valid_depths) == 0:
            continue
        depth = np.median(valid_depths)
    
        x_cam = (cx_2d - cx) * depth / fx
        y_cam = (cy_2d - cy) * depth / fy
        z_cam = depth
        
        xyz_cam = torch.tensor([x_cam, y_cam, z_cam, 1.0], device=device, dtype=torch.float32)
        xyz_world = (trans_c2w @ xyz_cam)[:3]
        
        feat_idx = int(mask_id)
        if feat_idx >= features.shape[0]:
            continue
        feat = features[feat_idx]
        anchors_xyz.append(xyz_world.cpu().numpy())
        anchors_features.append(feat)
    
    bg_mask = (seg_map == -1)
    if bg_mask.any():
        labeled, num_components = ndimage.label(bg_mask)
        for cc_id in range(1, num_components + 1):
            cc_mask = (labeled == cc_id)
            ys, xs = np.where(cc_mask)
            if len(xs) < min_mask_pixels:
                continue

            cx_2d = xs.mean()
            cy_2d = ys.mean()
            
            cc_depths = depth_map.cpu().numpy()[cc_mask]
            valid_depths = cc_depths[cc_depths > 0]
            
            if len(valid_depths) == 0:
                continue
            
            depth = np.median(valid_depths)
            
            x_cam = (cx_2d - cx) * depth / fx
            y_cam = (cy_2d - cy) * depth / fy
            z_cam = depth
            
            xyz_cam = torch.tensor([x_cam, y_cam, z_cam, 1.0], device=device, dtype=torch.float32)
            xyz_world = (trans_c2w @ xyz_cam)[:3]
            
            feat = np.zeros(512, dtype=np.float32)
            anchors_xyz.append(xyz_world.cpu().numpy())
            anchors_features.append(feat)
            
    if len(anchors_xyz) == 0:
        return np.zeros((0, 3)), np.zeros((0, 512))
    return np.stack(anchors_xyz), np.stack(anchors_features)


def extract_anchors_dense(invdepth, view, dataset, feature_level=3, 
                               min_mask_pixels=10, sampling_stride=2):
    """
    Extract anchors from view with dense sampling for precise spatial-semantic matching.
    
    Args:
        invdepth: (H, W) tensor - Inverse depth map
        view: Camera object
        dataset: ModelParams
        feature_level: int - SAM feature level (0:default, 1:s, 2:m, 3:l)
        min_mask_pixels: int - Minimum mask pixel count threshold
        sampling_stride: int - Sampling stride for dense point extraction (default=2)
    
    Returns:
        anchors_xyz: (N_anchors, 3) numpy array - 3D coordinates of anchors (centroids of sampling points)
        anchors_features: (N_anchors, 512) numpy array - CLIP features of anchors
        sampling_points_xyz: (N_samples, 3) numpy array - 3D coordinates of all sampling points
        sampling_to_anchor: (N_samples,) numpy array - Mapping from sampling point to anchor index
    """
    H, W = invdepth.shape
    device = invdepth.device
    fx = W / (2 * np.tan(view.FoVx / 2))
    fy = H / (2 * np.tan(view.FoVy / 2))
    cx, cy = W / 2, H / 2
    
    language_feature_path, mask_path = view.get_langfeature_and_masks(language_feature_dir=dataset.lf_path)
    trans_w2c = view.world_view_transform.transpose(0, 1).to(device)
    trans_c2w = torch.inverse(trans_w2c)
    
    invdepth = torch.clamp(invdepth, min=1e-5)
    depth_map = 1.0 / invdepth
    depth_np = depth_map.cpu().numpy()
    
    seg_map_full = np.load(mask_path)  # (4, H, W)
    features = np.load(language_feature_path)  # (N_total, 512)
    seg_map = seg_map_full[feature_level]  # (H, W)
    
    if seg_map.shape != (H, W):
        print(f"Warning: Resizing seg_map from {seg_map.shape} to {(H, W)}")
        seg_map = cv2.resize(seg_map.astype(np.int32), (W, H), interpolation=cv2.INTER_NEAREST)
    
    # Storage for anchors and sampling points
    anchors_xyz = []
    anchors_features = []
    anchor_types = []  # 0=foreground, 1=background, 2=high-variance
    sampling_points_xyz_list = []
    sampling_to_anchor_list = []
    
    current_anchor_idx = 0
    unique_ids = np.unique(seg_map)
    valid_ids = unique_ids[unique_ids >= 0]
    
    # =========================================================================
    # Process foreground masks
    # =========================================================================
    for mask_id in valid_ids:
        mask = (seg_map == mask_id)
        ys, xs = np.where(mask)
        
        if len(xs) < min_mask_pixels:
            continue
        
        # Get feature for this mask
        feat_idx = int(mask_id)
        if feat_idx >= features.shape[0]:
            print(f"Warning: feat_idx {feat_idx} >= features.shape[0] {features.shape[0]}, skipping")
            continue
        feat = features[feat_idx]
        
        # Create sampling grid
        y_min, y_max = ys.min(), ys.max()
        x_min, x_max = xs.min(), xs.max()
        
        # Sample points with stride
        sample_ys = np.arange(y_min, y_max + 1, sampling_stride)
        sample_xs = np.arange(x_min, x_max + 1, sampling_stride)
        
        # Create meshgrid and filter by mask
        sample_yy, sample_xx = np.meshgrid(sample_ys, sample_xs, indexing='ij')
        sample_yy = sample_yy.flatten()
        sample_xx = sample_xx.flatten()
        
        # Only keep points inside the mask
        valid_samples = mask[sample_yy, sample_xx]
        sample_yy = sample_yy[valid_samples]
        sample_xx = sample_xx[valid_samples]
        
        # Ensure we have at least some samples
        if len(sample_xx) == 0:
            # Fallback: sample all pixels in mask if stride is too large
            sample_xx = xs
            sample_yy = ys
        
        # Get depths for sampling points
        sample_depths = depth_np[sample_yy, sample_xx]
        valid_depth_mask = sample_depths > 0
        
        sample_xx = sample_xx[valid_depth_mask]
        sample_yy = sample_yy[valid_depth_mask]
        sample_depths = sample_depths[valid_depth_mask]
        
        if len(sample_xx) == 0:
            continue
        
        # Unproject sampling points to 3D
        x_cam = (sample_xx - cx) * sample_depths / fx
        y_cam = (sample_yy - cy) * sample_depths / fy
        z_cam = sample_depths
        
        # Convert to homogeneous coordinates
        xyz_cam_homo = np.stack([x_cam, y_cam, z_cam, np.ones_like(z_cam)], axis=1)  # (N_samples, 4)
        
        # Transform to world coordinates
        trans_c2w_np = trans_c2w.cpu().numpy()
        xyz_world = (trans_c2w_np @ xyz_cam_homo.T).T[:, :3]  # (N_samples, 3)
        
        # Compute anchor as centroid of sampling points
        anchor_xyz = xyz_world.mean(axis=0)  # (3,)
        
        # Store anchor and sampling points
        anchors_xyz.append(anchor_xyz)
        anchors_features.append(feat)
        
        sampling_points_xyz_list.append(xyz_world)
        sampling_to_anchor_list.append(np.full(len(xyz_world), current_anchor_idx, dtype=np.int32))
        
        current_anchor_idx += 1
    
    # =========================================================================
    # Process background masks
    # =========================================================================
    bg_mask = (seg_map == -1)
    if bg_mask.any():
        labeled, num_components = ndimage.label(bg_mask)
        
        for cc_id in range(1, num_components + 1):
            cc_mask = (labeled == cc_id)
            ys, xs = np.where(cc_mask)
            
            if len(xs) < min_mask_pixels:
                continue
            y_min, y_max = ys.min(), ys.max()
            x_min, x_max = xs.min(), xs.max()
            
            sample_ys = np.arange(y_min, y_max + 1, sampling_stride)
            sample_xs = np.arange(x_min, x_max + 1, sampling_stride)
            
            sample_yy, sample_xx = np.meshgrid(sample_ys, sample_xs, indexing='ij')
            sample_yy = sample_yy.flatten()
            sample_xx = sample_xx.flatten()
            
            valid_samples = cc_mask[sample_yy, sample_xx]
            sample_yy = sample_yy[valid_samples]
            sample_xx = sample_xx[valid_samples]
            
            if len(sample_xx) == 0:
                sample_xx = xs
                sample_yy = ys
            
            sample_depths = depth_np[sample_yy, sample_xx]
            valid_depth_mask = sample_depths > 0
            
            sample_xx = sample_xx[valid_depth_mask]
            sample_yy = sample_yy[valid_depth_mask]
            sample_depths = sample_depths[valid_depth_mask]
            
            if len(sample_xx) == 0:
                continue
            
            x_cam = (sample_xx - cx) * sample_depths / fx
            y_cam = (sample_yy - cy) * sample_depths / fy
            z_cam = sample_depths
            
            xyz_cam_homo = np.stack([x_cam, y_cam, z_cam, np.ones_like(z_cam)], axis=1)
            trans_c2w_np = trans_c2w.cpu().numpy()
            xyz_world = (trans_c2w_np @ xyz_cam_homo.T).T[:, :3]
            
            anchor_xyz = xyz_world.mean(axis=0)
            
            feat = np.zeros(512, dtype=np.float32)
            
            anchors_xyz.append(anchor_xyz)
            anchors_features.append(feat)
            
            sampling_points_xyz_list.append(xyz_world)
            sampling_to_anchor_list.append(np.full(len(xyz_world), current_anchor_idx, dtype=np.int32))
            
            current_anchor_idx += 1
    
    if len(anchors_xyz) == 0:
        return (np.zeros((0, 3)), np.zeros((0, 512)), 
                np.zeros((0, 3)), np.zeros((0,), dtype=np.int32))
    
    anchors_xyz = np.stack(anchors_xyz, axis=0)  # (N_anchors, 3)
    anchors_features = np.stack(anchors_features, axis=0)  # (N_anchors, 512)
    sampling_points_xyz = np.concatenate(sampling_points_xyz_list, axis=0)  # (N_samples, 3)
    sampling_to_anchor = np.concatenate(sampling_to_anchor_list, axis=0)  # (N_samples,)
    
    # print(f"View {view.image_name}: {len(anchors_xyz)} anchors, {len(sampling_points_xyz)} sampling points "
    #       f"(avg {len(sampling_points_xyz)/len(anchors_xyz):.1f} points/anchor)")
    
    return anchors_xyz, anchors_features, sampling_points_xyz, sampling_to_anchor