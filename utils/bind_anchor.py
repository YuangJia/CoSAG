import numpy as np
from scipy.spatial import cKDTree
import torch
from tqdm import tqdm
import os
import matplotlib.pyplot as plt


def bind_gaussians_to_anchors(gaussians_xyz, gaussians_features, 
                               anchors_xyz, anchors_features,
                               k_nearest=200, similarity_threshold=0.7):
    """
    Bind each Gaussian to its best matching semantic anchor based on spatial proximity and feature similarity.
    
    Binding Strategy:
        1. Find k nearest foreground (non-background) anchors in 3D space
        2. Compute feature similarity (cosine similarity) with these candidates
        3. Select the anchor with highest similarity if above threshold
        4. If no anchor meets threshold, bind to nearest background anchor
    
    Args:
        gaussians_xyz: (N_gauss, 3) numpy array
            3D positions of Gaussians
        gaussians_features: (N_gauss, 512) numpy array
            Semantic features of Gaussians
        anchors_xyz: (N_anchor, 3) numpy array
            3D positions of anchors
        anchors_features: (N_anchor, 512) numpy array
            Semantic features of anchors (zero vectors indicate background)
        k_nearest: int, default=200
            Number of nearest anchors to consider for matching
        similarity_threshold: float, default=0.5
            Minimum cosine similarity required for valid binding
    
    Returns:
        binding_indices: (N_gauss,) numpy array of int32
            Index of bound anchor for each Gaussian
        binding_similarities: (N_gauss,) numpy array of float32
            Similarity score of the binding (0.0 for background anchors)
    """
    n_gaussians = len(gaussians_xyz)
    n_anchors = len(anchors_xyz)
    
    print(f"\n{'='*70}")
    print(f"Binding {n_gaussians} Gaussians to {n_anchors} Anchors")
    print(f"{'='*70}")
    
    # -------------------------------------------------------------------------
    # Step 1: Separate foreground and background anchors
    # -------------------------------------------------------------------------
    # Background anchors have zero feature vectors (all elements ~0)
    anchor_feature_norms = np.linalg.norm(anchors_features, axis=1)
    is_background = (anchor_feature_norms < 1e-7)
    
    fg_indices = np.where(~is_background)[0]  # Foreground anchor indices
    bg_indices = np.where(is_background)[0]   # Background anchor indices
    
    print(f"Anchor Statistics:")
    print(f"  - Foreground anchors: {len(fg_indices)}")
    print(f"  - Background anchors: {len(bg_indices)}")
    
    # -------------------------------------------------------------------------
    # Step 2: Build KD-Trees for efficient spatial nearest neighbor search
    # -------------------------------------------------------------------------
    # Separate KD-trees for foreground and background anchors
    if len(fg_indices) > 0:
        fg_kdtree = cKDTree(anchors_xyz[fg_indices])
    else:
        fg_kdtree = None
        print("Warning: No foreground anchors available!")
    
    if len(bg_indices) > 0:
        bg_kdtree = cKDTree(anchors_xyz[bg_indices])
    else:
        bg_kdtree = None
        print("Warning: No background anchors available!")
    
    # -------------------------------------------------------------------------
    # Step 3: Bind each Gaussian to its best anchor
    # -------------------------------------------------------------------------
    binding_indices = np.zeros(n_gaussians, dtype=np.int32)
    binding_similarities = np.zeros(n_gaussians, dtype=np.float32)
    
    # Statistics counters
    fg_bound_count = 0  # Number of Gaussians bound to foreground anchors
    bg_bound_count = 0  # Number of Gaussians bound to background anchors
    
    for i in tqdm(range(n_gaussians), desc="Binding Progress", ncols=80):
        gauss_xyz = gaussians_xyz[i]        # (3,)
        gauss_feat = gaussians_features[i]  # (512,)
        
        best_anchor_idx = -1
        best_similarity = -1.0
        
        # ---------------------------------------------------------------------
        # Step 3.1: Try to bind to foreground anchors
        # ---------------------------------------------------------------------
        if fg_kdtree is not None and len(fg_indices) > 0:
            # Query k nearest foreground anchors
            k_actual = min(k_nearest, len(fg_indices))
            distances, nearest_fg_local_indices = fg_kdtree.query(gauss_xyz, k=k_actual)
            
            # Handle single result (convert scalar to array)
            if k_actual == 1:
                distances = np.array([distances])
                nearest_fg_local_indices = np.array([nearest_fg_local_indices])
            
            # Convert local indices (in fg_kdtree) to global indices (in anchors_xyz)
            nearest_fg_global_indices = fg_indices[nearest_fg_local_indices]
            
            # Compute cosine similarity with nearest anchors
            nearest_anchors_feat = anchors_features[nearest_fg_global_indices]  # (k, 512)
            similarities = np.dot(nearest_anchors_feat, gauss_feat)  # (k,)
            
            # Filter: only consider anchors with similarity above threshold
            valid_mask = similarities >= similarity_threshold
            
            if valid_mask.any():
                # Select anchor with highest similarity among valid candidates
                valid_similarities = similarities[valid_mask]
                valid_indices = nearest_fg_global_indices[valid_mask]
                
                best_idx_in_valid = np.argmax(valid_similarities)
                best_anchor_idx = valid_indices[best_idx_in_valid]
                best_similarity = valid_similarities[best_idx_in_valid]
                fg_bound_count += 1
        
        # ---------------------------------------------------------------------
        # Step 3.2: If no suitable foreground anchor, bind to nearest background
        # ---------------------------------------------------------------------
        if best_anchor_idx == -1:
            if bg_kdtree is not None and len(bg_indices) > 0:
                # Find nearest background anchor
                distance, bg_local_idx = bg_kdtree.query(gauss_xyz, k=1)
                best_anchor_idx = bg_indices[bg_local_idx]
                best_similarity = 0.0  # Background anchors have zero similarity
                bg_bound_count += 1
            else:
                # Edge case: no background anchors, force bind to nearest foreground
                if fg_kdtree is not None:
                    _, fg_local_idx = fg_kdtree.query(gauss_xyz, k=1)
                    best_anchor_idx = fg_indices[fg_local_idx]
                    best_similarity = 0.0
                else:
                    # Extreme edge case: no anchors at all (should not happen)
                    best_anchor_idx = 0
                    best_similarity = 0.0
                    print(f"Warning: Gaussian {i} has no valid anchor to bind!")
        
        # Store binding result
        binding_indices[i] = best_anchor_idx
        binding_similarities[i] = best_similarity
    
    # -------------------------------------------------------------------------
    # Step 4: Print binding statistics
    # -------------------------------------------------------------------------
    print(f"\n{'='*70}")
    print(f"Binding Statistics")
    print(f"{'='*70}")
    print(f"Gaussians bound to foreground anchors: {fg_bound_count} ({100*fg_bound_count/n_gaussians:.2f}%)")
    print(f"Gaussians bound to background anchors: {bg_bound_count} ({100*bg_bound_count/n_gaussians:.2f}%)")
    if fg_bound_count > 0:
        fg_similarities = binding_similarities[binding_similarities > 0]
        print(f"\nForeground Binding Similarity:")
        print(f"  - Mean: {fg_similarities.mean():.4f}")
        print(f"  - Min:  {fg_similarities.min():.4f}")
        print(f"  - Max:  {fg_similarities.max():.4f}")
    print(f"{'='*70}\n")
    return binding_indices, binding_similarities


# def bind_gaussians_to_anchors_via_sampling(gaussians_xyz, gaussians_features,
#                                            anchors_xyz, anchors_features,
#                                            sampling_points_xyz, sampling_to_anchor,
#                                            k_nearest=300, similarity_threshold=0.7):
#     """
#     Bind each Gaussian to its best matching anchor via dense sampling points.
    
#     Two-stage matching strategy:
#         1. Spatial Stage: Find k nearest sampling points in 3D space
#         2. Semantic Stage: Select sampling point with highest feature similarity
#         3. Binding: Bind Gaussian to the anchor that the selected sampling point belongs to
    
#     This approach provides more precise spatial-semantic matching compared to direct
#     Gaussian-to-anchor binding, especially for large or irregular masks.
    
#     Args:
#         gaussians_xyz: (N_gauss, 3) numpy array
#             3D positions of Gaussians
#         gaussians_features: (N_gauss, 512) numpy array
#             Semantic features of Gaussians (already normalized)
#         anchors_xyz: (N_anchor, 3) numpy array
#             3D positions of anchors (centroids of sampling points)
#         anchors_features: (N_anchor, 512) numpy array
#             Semantic features of anchors (CLIP features from masks)
#         sampling_points_xyz: (N_sample, 3) numpy array
#             3D positions of all sampling points from all masks
#         sampling_to_anchor: (N_sample,) numpy array of int32
#             Mapping from each sampling point to its anchor index
#         k_nearest: int, default=200
#             Number of nearest sampling points to consider
#         similarity_threshold: float, default=0.5
#             Minimum cosine similarity required for valid binding to foreground
    
#     Returns:
#         binding_indices: (N_gauss,) numpy array of int32
#             Index of bound anchor for each Gaussian
#         binding_similarities: (N_gauss,) numpy array of float32
#             Similarity score of the binding (0.0 for background anchors)
#     """
#     n_gaussians = len(gaussians_xyz)
#     n_anchors = len(anchors_xyz)
#     n_samples = len(sampling_points_xyz)
    
#     print(f"\n{'='*70}")
#     print(f"Binding via Sampling Points")
#     print(f"{'='*70}")
#     print(f"Gaussians: {n_gaussians}")
#     print(f"Anchors: {n_anchors}")
#     print(f"Sampling points: {n_samples}")
#     print(f"Avg sampling points per anchor: {n_samples/n_anchors:.1f}")
#     print(f"{'='*70}\n")
    
#     # -------------------------------------------------------------------------
#     # Step 1: Separate foreground and background anchors
#     # -------------------------------------------------------------------------
#     anchor_feature_norms = np.linalg.norm(anchors_features, axis=1)
#     is_background = (anchor_feature_norms < 1e-7)
    
#     fg_anchor_indices = np.where(~is_background)[0]
#     bg_anchor_indices = np.where(is_background)[0]
    
#     print(f"Anchor Statistics:")
#     print(f"  - Foreground: {len(fg_anchor_indices)}")
#     print(f"  - Background: {len(bg_anchor_indices)}")
    
#     # Find sampling points belonging to foreground/background anchors
#     fg_sample_mask = np.isin(sampling_to_anchor, fg_anchor_indices)
#     bg_sample_mask = np.isin(sampling_to_anchor, bg_anchor_indices)
    
#     fg_sample_indices = np.where(fg_sample_mask)[0]
#     bg_sample_indices = np.where(bg_sample_mask)[0]
    
#     print(f"\nSampling Point Statistics:")
#     print(f"  - Foreground: {len(fg_sample_indices)}")
#     print(f"  - Background: {len(bg_sample_indices)}")
    
#     # -------------------------------------------------------------------------
#     # Step 2: Build KD-Trees on sampling points
#     # -------------------------------------------------------------------------
#     if len(fg_sample_indices) > 0:
#         fg_sample_kdtree = cKDTree(sampling_points_xyz[fg_sample_indices])
#     else:
#         fg_sample_kdtree = None
#         print("Warning: No foreground sampling points!")
    
#     if len(bg_sample_indices) > 0:
#         bg_sample_kdtree = cKDTree(sampling_points_xyz[bg_sample_indices])
#     else:
#         bg_sample_kdtree = None
#         print("Warning: No background sampling points!")
    
#     # -------------------------------------------------------------------------
#     # Step 3: Vectorized binding for all Gaussians
#     # -------------------------------------------------------------------------
#     binding_indices = np.zeros(n_gaussians, dtype=np.int32)
#     binding_similarities = np.zeros(n_gaussians, dtype=np.float32)
    
#     print("\nBinding Gaussians to sampling points...")
    
#     # =========================================================================
#     # Stage 1: Spatial nearest neighbor search (vectorized)
#     # =========================================================================
#     if fg_sample_kdtree is not None and len(fg_sample_indices) > 0:
#         k_actual = min(k_nearest, len(fg_sample_indices))
        
#         # Query k nearest foreground sampling points for all Gaussians at once
#         distances, nearest_fg_sample_local = fg_sample_kdtree.query(
#             gaussians_xyz, k=k_actual, workers=-1
#         )  # (N_gauss, k)
        
#         if k_actual == 1:
#             distances = distances[:, None]
#             nearest_fg_sample_local = nearest_fg_sample_local[:, None]
        
#         # Convert local indices to global sampling point indices
#         nearest_fg_sample_global = fg_sample_indices[nearest_fg_sample_local]  # (N_gauss, k)
        
#         # Get the anchor indices for these sampling points
#         nearest_anchors = sampling_to_anchor[nearest_fg_sample_global]  # (N_gauss, k)
        
#         # =====================================================================
#         # Stage 2: Semantic matching (vectorized)
#         # =====================================================================
#         # Get features of the anchors that these sampling points belong to
#         nearest_anchors_feat = anchors_features[nearest_anchors]  # (N_gauss, k, 512)
        
#         # Compute cosine similarity
#         # gaussians_features: (N_gauss, 512)
#         # nearest_anchors_feat: (N_gauss, k, 512)
#         similarities = np.einsum('ij,ikj->ik', gaussians_features, nearest_anchors_feat)  # (N_gauss, k)
        
#         # Filter by threshold
#         valid_mask = similarities >= similarity_threshold  # (N_gauss, k)
        
#         # =====================================================================
#         # Stage 3: Select best matching anchor
#         # =====================================================================
#         # For each Gaussian, find the best valid match
#         for i in tqdm(range(n_gaussians)):
#             if valid_mask[i].any():
#                 # Select anchor with highest similarity among valid candidates
#                 valid_sims = similarities[i][valid_mask[i]]
#                 valid_anchor_idxs = nearest_anchors[i][valid_mask[i]]
                
#                 best_idx_in_valid = np.argmax(valid_sims)
#                 binding_indices[i] = valid_anchor_idxs[best_idx_in_valid]
#                 binding_similarities[i] = valid_sims[best_idx_in_valid]
#             else:
#                 # No valid foreground match, will bind to background
#                 binding_indices[i] = -1
#     else:
#         # No foreground sampling points, all bind to background
#         binding_indices[:] = -1
    
#     # =========================================================================
#     # Fallback: Bind to background for Gaussians without valid foreground match
#     # =========================================================================
#     unbounded_mask = (binding_indices == -1)
#     n_unbounded = unbounded_mask.sum()
    
#     if n_unbounded > 0:
#         print(f"Binding {n_unbounded} Gaussians to background anchors...")
        
#         if bg_sample_kdtree is not None and len(bg_sample_indices) > 0:
#             unbounded_xyz = gaussians_xyz[unbounded_mask]
            
#             # Find nearest background sampling points
#             distances, bg_sample_local = bg_sample_kdtree.query(unbounded_xyz, k=1, workers=-1)
            
#             # Convert to global sampling point indices
#             bg_sample_global = bg_sample_indices[bg_sample_local]
            
#             # Get anchor indices
#             bg_anchor_idxs = sampling_to_anchor[bg_sample_global]
            
#             binding_indices[unbounded_mask] = bg_anchor_idxs
#             binding_similarities[unbounded_mask] = 0.0
#         elif fg_sample_kdtree is not None:
#             # Fallback: bind to nearest foreground anchor with zero similarity
#             print("Warning: No background anchors, binding to nearest foreground with zero similarity")
#             unbounded_xyz = gaussians_xyz[unbounded_mask]
            
#             _, fg_sample_local = fg_sample_kdtree.query(unbounded_xyz, k=1, workers=-1)
#             fg_sample_global = fg_sample_indices[fg_sample_local]
#             fg_anchor_idxs = sampling_to_anchor[fg_sample_global]
            
#             binding_indices[unbounded_mask] = fg_anchor_idxs
#             binding_similarities[unbounded_mask] = 0.0
#         else:
#             # Extreme edge case: no sampling points at all
#             print("ERROR: No sampling points available!")
#             binding_indices[unbounded_mask] = 0
    
#     # -------------------------------------------------------------------------
#     # Step 4: Statistics
#     # -------------------------------------------------------------------------
#     fg_bound_mask = binding_similarities > 0
#     fg_bound_count = fg_bound_mask.sum()
#     bg_bound_count = n_gaussians - fg_bound_count
    
#     print(f"\n{'='*70}")
#     print(f"Binding Statistics")
#     print(f"{'='*70}")
#     print(f"Total Gaussians: {n_gaussians}")
#     print(f"  - Bound to foreground: {fg_bound_count} ({100*fg_bound_count/n_gaussians:.2f}%)")
#     print(f"  - Bound to background: {bg_bound_count} ({100*bg_bound_count/n_gaussians:.2f}%)")
    
#     if fg_bound_count > 0:
#         fg_similarities = binding_similarities[fg_bound_mask]
#         print(f"\nForeground Binding Quality:")
#         print(f"  - Similarity Mean: {fg_similarities.mean():.4f}")
#         print(f"  - Similarity Min:  {fg_similarities.min():.4f}")
#         print(f"  - Similarity Max:  {fg_similarities.max():.4f}")
    
#     # Anchor usage statistics
#     unique_anchors, counts = np.unique(binding_indices, return_counts=True)
#     print(f"\nAnchor Usage:")
#     print(f"  - Used anchors: {len(unique_anchors)}/{n_anchors}")
#     print(f"  - Unused anchors: {n_anchors - len(unique_anchors)}")
#     print(f"  - Max Gaussians per anchor: {counts.max()}")
#     print(f"  - Avg Gaussians per anchor: {counts.mean():.1f}")
#     overloaded = (counts > 1000).sum()
#     if overloaded > 0:
#         print(f"  - Anchors with >1000 Gaussians: {overloaded}")
#     print(f"{'='*70}\n")
#     return binding_indices, binding_similarities


# def bind_gaussians_to_anchors_via_sampling(gaussians_xyz, gaussians_features,
#                                            anchors_xyz, anchors_features,
#                                            sampling_points_xyz, sampling_to_anchor,
#                                            k_nearest=300, similarity_threshold=0.7, batch_size=10000):
#     """
#     [docstring保持不变]
#     """
#     n_gaussians = len(gaussians_xyz)
#     n_anchors = len(anchors_xyz)
#     n_samples = len(sampling_points_xyz)
    
#     print(f"\n{'='*70}")
#     print(f"Binding via Sampling Points")
#     print(f"{'='*70}")
#     print(f"Gaussians: {n_gaussians}")
#     print(f"Anchors: {n_anchors}")
#     print(f"Sampling points: {n_samples}")
#     print(f"Avg sampling points per anchor: {n_samples/n_anchors:.1f}")
#     print(f"{'='*70}\n")
    
#     # -------------------------------------------------------------------------
#     # Step 1: Separate foreground and background anchors
#     # -------------------------------------------------------------------------
#     anchor_feature_norms = np.linalg.norm(anchors_features, axis=1)
#     is_background = (anchor_feature_norms < 1e-7)
    
#     fg_anchor_indices = np.where(~is_background)[0]
#     bg_anchor_indices = np.where(is_background)[0]
    
#     print(f"Anchor Statistics:")
#     print(f"  - Foreground: {len(fg_anchor_indices)}")
#     print(f"  - Background: {len(bg_anchor_indices)}")
    
#     # Find sampling points belonging to foreground/background anchors
#     fg_sample_mask = np.isin(sampling_to_anchor, fg_anchor_indices)
#     bg_sample_mask = np.isin(sampling_to_anchor, bg_anchor_indices)
    
#     fg_sample_indices = np.where(fg_sample_mask)[0]
#     bg_sample_indices = np.where(bg_sample_mask)[0]
    
#     print(f"\nSampling Point Statistics:")
#     print(f"  - Foreground: {len(fg_sample_indices)}")
#     print(f"  - Background: {len(bg_sample_indices)}")
    
#     # -------------------------------------------------------------------------
#     # Step 2: Build KD-Trees on sampling points
#     # -------------------------------------------------------------------------
#     if len(fg_sample_indices) > 0:
#         print("Building foreground KD-Tree...")
#         fg_sample_kdtree = cKDTree(sampling_points_xyz[fg_sample_indices])
#     else:
#         fg_sample_kdtree = None
#         print("Warning: No foreground sampling points!")
    
#     if len(bg_sample_indices) > 0:
#         print("Building background KD-Tree...")
#         bg_sample_kdtree = cKDTree(sampling_points_xyz[bg_sample_indices])
#     else:
#         bg_sample_kdtree = None
#         print("Warning: No background sampling points!")
    
#     # -------------------------------------------------------------------------
#     # Step 3: Vectorized binding for all Gaussians
#     # -------------------------------------------------------------------------
#     binding_indices = np.full(n_gaussians, -1, dtype=np.int32)
#     binding_similarities = np.zeros(n_gaussians, dtype=np.float32)
#     print(f"\nBinding Gaussians in batches of {batch_size}...")
    
    
#     # =========================================================================
#     # Stage 1: Spatial nearest neighbor search (vectorized)
#     # =========================================================================
#     if fg_sample_kdtree is not None and len(fg_sample_indices) > 0:
#         k_actual = min(k_nearest, len(fg_sample_indices))
        
#         # 使用 tqdm 显示进度
#         for start_idx in tqdm(range(0, n_gaussians, batch_size), desc="Binding Batches"):
#             end_idx = min(start_idx + batch_size, n_gaussians)
            
#             # Slice current batch
#             batch_xyz = gaussians_xyz[start_idx:end_idx]
#             batch_feat = gaussians_features[start_idx:end_idx]
#             current_batch_len = end_idx - start_idx
            
#             # 1. Query KD-Tree (Only for this batch)
#             dists, nearest_local = fg_sample_kdtree.query(batch_xyz, k=k_actual, workers=-1)
            
#             if k_actual == 1:
#                 nearest_local = nearest_local[:, None]
            
#             # 2. Get Anchor Features (Memory usage is now small: batch_size * k * 512)
#             nearest_global = fg_sample_indices[nearest_local]
#             batch_anchor_idxs = sampling_to_anchor[nearest_global] # (B, k)
#             batch_anchor_feats = anchors_features[batch_anchor_idxs] # (B, k, 512)
            
#             # 3. Compute Similarity
#             # (B, 1, 512) @ (B, 512, k) -> (B, k)
#             # 使用 matmul 通常比 einsum 在这种维度下更快一点，两者皆可
#             sims = np.matmul(batch_feat[:, None, :], batch_anchor_feats.transpose(0, 2, 1)).squeeze(1)
            
#             # 4. Filter & Select
#             valid_mask = sims >= similarity_threshold
            
#             # Mask invalid scores with -inf
#             sims_masked = np.where(valid_mask, sims, -np.inf)
            
#             # Find best match in the batch
#             best_k_indices = np.argmax(sims_masked, axis=1) # (B,)
            
#             # Extract best values
#             row_indices = np.arange(current_batch_len)
#             best_sims = sims_masked[row_indices, best_k_indices]
#             best_anchors = batch_anchor_idxs[row_indices, best_k_indices]
#             # Check validity (because argmax on all -inf is still an index)
#             is_valid = best_sims > -1.0 # -inf check
#             # 5. Write back to global arrays
#             # 注意：这里的 global_indices 是针对整个数组的索引
#             global_indices = np.arange(start_idx, end_idx)
#             # 只更新匹配成功的点
#             valid_global_indices = global_indices[is_valid]
#             binding_indices[valid_global_indices] = best_anchors[is_valid]
#             binding_similarities[valid_global_indices] = best_sims[is_valid]
    
#     # =========================================================================
#     # Fallback: Bind to background for Gaussians without valid foreground match
#     # =========================================================================
#     unbounded_mask = (binding_indices == -1)
#     n_unbounded = unbounded_mask.sum()
    
#     if n_unbounded > 0:
#         print(f"Binding {n_unbounded} Gaussians to background anchors...")
        
#         if bg_sample_kdtree is not None and len(bg_sample_indices) > 0:
#             unbounded_xyz = gaussians_xyz[unbounded_mask]
            
#             # Find nearest background sampling points
#             distances, bg_sample_local = bg_sample_kdtree.query(unbounded_xyz, k=1, workers=-1)
            
#             # Convert to global sampling point indices
#             if bg_sample_local.ndim == 0 or len(bg_sample_local.shape) == 0:
#                 bg_sample_local = np.array([bg_sample_local])
#             bg_sample_global = bg_sample_indices[bg_sample_local]
            
#             # Get anchor indices
#             bg_anchor_idxs = sampling_to_anchor[bg_sample_global]
            
#             binding_indices[unbounded_mask] = bg_anchor_idxs
#             binding_similarities[unbounded_mask] = 0.0
#         elif fg_sample_kdtree is not None:
#             # Fallback: bind to nearest foreground anchor with zero similarity
#             print("Warning: No background anchors, binding to nearest foreground with zero similarity")
#             unbounded_xyz = gaussians_xyz[unbounded_mask]
            
#             _, fg_sample_local = fg_sample_kdtree.query(unbounded_xyz, k=1, workers=-1)
#             if fg_sample_local.ndim == 0 or len(fg_sample_local.shape) == 0:
#                 fg_sample_local = np.array([fg_sample_local])
#             fg_sample_global = fg_sample_indices[fg_sample_local]
#             fg_anchor_idxs = sampling_to_anchor[fg_sample_global]
            
#             binding_indices[unbounded_mask] = fg_anchor_idxs
#             binding_similarities[unbounded_mask] = 0.0
#         else:
#             # Extreme edge case: no sampling points at all
#             print("ERROR: No sampling points available!")
#             binding_indices[unbounded_mask] = 0
    
#     # -------------------------------------------------------------------------
#     # Step 4: Statistics
#     # -------------------------------------------------------------------------
#     fg_bound_mask = binding_similarities > 0
#     fg_bound_count = fg_bound_mask.sum()
#     bg_bound_count = n_gaussians - fg_bound_count
    
#     print(f"\n{'='*70}")
#     print(f"Binding Statistics")
#     print(f"{'='*70}")
#     print(f"Total Gaussians: {n_gaussians}")
#     print(f"  - Bound to foreground: {fg_bound_count} ({100*fg_bound_count/n_gaussians:.2f}%)")
#     print(f"  - Bound to background: {bg_bound_count} ({100*bg_bound_count/n_gaussians:.2f}%)")
    
#     if fg_bound_count > 0:
#         fg_similarities = binding_similarities[fg_bound_mask]
#         print(f"\nForeground Binding Quality:")
#         print(f"  - Similarity Mean: {fg_similarities.mean():.4f}")
#         print(f"  - Similarity Min:  {fg_similarities.min():.4f}")
#         print(f"  - Similarity Max:  {fg_similarities.max():.4f}")
    
#     # Anchor usage statistics
#     unique_anchors, counts = np.unique(binding_indices, return_counts=True)
#     print(f"\nAnchor Usage:")
#     print(f"  - Used anchors: {len(unique_anchors)}/{n_anchors}")
#     print(f"  - Unused anchors: {n_anchors - len(unique_anchors)}")
#     print(f"  - Max Gaussians per anchor: {counts.max()}")
#     print(f"  - Avg Gaussians per anchor: {counts.mean():.1f}")
    
#     overloaded = (counts > 1000).sum()
#     if overloaded > 0:
#         print(f"  - Anchors with >1000 Gaussians: {overloaded}")
    
#     print(f"{'='*70}\n")
    
#     return binding_indices, binding_similarities

def save_binding_results(binding_indices, binding_similarities, 
                         anchors_xyz, anchors_features, save_path):
    """
    Save binding results to disk for later use.
    
    Args:
        binding_indices: (N_gauss,) numpy array
            Index of bound anchor for each Gaussian
        binding_similarities: (N_gauss,) numpy array
            Similarity score of each binding
        anchors_xyz: (N_anchor, 3) numpy array
            3D positions of all anchors
        anchors_features: (N_anchor, 512) numpy array
            Semantic features of all anchors
        save_path: str
            Path to save the .npz file
    """
    np.savez(
        save_path,
        binding_indices=binding_indices,
        binding_similarities=binding_similarities,
        anchors_xyz=anchors_xyz,
        anchors_features=anchors_features
    )
    print(f"Binding results saved to: {save_path}")


def visualize_binding_distribution(binding_indices, binding_similarities, 
                                   anchors_xyz, save_dir):
    """
    Generate visualizations of binding results.
    
    Creates two plots:
        1. Histogram of binding similarities (for foreground anchors)
        2. Bar chart of number of Gaussians bound to each anchor
    
    Args:
        binding_indices: (N_gauss,) numpy array
            Index of bound anchor for each Gaussian
        binding_similarities: (N_gauss,) numpy array
            Similarity score of each binding
        anchors_xyz: (N_anchor, 3) numpy array
            3D positions of all anchors
        save_dir: str
            Directory to save visualization images
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # -------------------------------------------------------------------------
    # Plot 1: Distribution of binding similarities (foreground only)
    # -------------------------------------------------------------------------
    fg_similarities = binding_similarities[binding_similarities > 0]
    
    if len(fg_similarities) > 0:
        plt.figure(figsize=(10, 6))
        plt.hist(fg_similarities, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
        plt.xlabel('Binding Similarity (Cosine)', fontsize=12)
        plt.ylabel('Number of Gaussians', fontsize=12)
        plt.title('Distribution of Binding Similarities (Foreground Anchors)', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'similarity_distribution.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {os.path.join(save_dir, 'similarity_distribution.png')}")
    
    # -------------------------------------------------------------------------
    # Plot 2: Number of Gaussians bound to each anchor
    # -------------------------------------------------------------------------
    unique_anchors, counts = np.unique(binding_indices, return_counts=True)
    
    plt.figure(figsize=(12, 6))
    plt.bar(range(len(counts)), counts, color='coral', edgecolor='black', alpha=0.7)
    plt.xlabel('Anchor Index', fontsize=12)
    plt.ylabel('Number of Bound Gaussians', fontsize=12)
    plt.title('Gaussian Distribution Across Anchors', fontsize=14, fontweight='bold')
    plt.grid(True, axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'anchor_usage.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {os.path.join(save_dir, 'anchor_usage.png')}")
    
    # -------------------------------------------------------------------------
    # Print anchor usage statistics
    # -------------------------------------------------------------------------
    print(f"\nAnchor Usage Statistics:")
    print(f"  - Total anchors: {len(anchors_xyz)}")
    print(f"  - Used anchors: {len(unique_anchors)}")
    print(f"  - Unused anchors: {len(anchors_xyz) - len(unique_anchors)}")
    print(f"  - Max Gaussians per anchor: {counts.max()}")
    print(f"  - Min Gaussians per anchor: {counts.min()}")
    print(f"  - Mean Gaussians per anchor: {counts.mean():.2f}")

import gc
def bind_gaussians_to_anchors_via_sampling(gaussians_xyz, gaussians_features,
                                           anchors_xyz, anchors_features,
                                           sampling_points_xyz, sampling_to_anchor,
                                           k_nearest=300, similarity_threshold=0.7, batch_size=500):
    """
    [GPU Accelerated] Bind each Gaussian to its best matching anchor via dense sampling points.
    
    Optimizations:
        1. Feature matching (Cosine Similarity) is moved to GPU (PyTorch).
        2. Spatial search uses CPU cKDTree (Scipy).
        3. Processing is batched to prevent OOM.
    """
    # -------------------------------------------------------------------------
    # Step 0: Environment Setup & Data Transfer
    # -------------------------------------------------------------------------
    torch.cuda.empty_cache()
    gc.collect()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    n_gaussians = len(gaussians_xyz)
    n_anchors = len(anchors_xyz)
    n_samples = len(sampling_points_xyz)
    
    print(f"\n{'='*70}")
    print(f"Binding via Sampling Points (GPU Accelerated)")
    print(f"{'='*70}")
    print(f"Gaussians: {n_gaussians}")
    print(f"Anchors: {n_anchors}")
    print(f"Sampling points: {n_samples}")
    print(f"Avg sampling points per anchor: {n_samples/max(1, n_anchors):.1f}")
    print(f"Device: {device}")
    print(f"{'='*70}\n")
    with torch.no_grad():
        # 1. Move Features to GPU for fast calculation
        # We use 'from_numpy' which shares memory if possible, but .to(device) creates a copy on GPU
        if isinstance(gaussians_features, np.ndarray):
            gaussians_features_gpu = torch.from_numpy(gaussians_features).float().to(device)
        else:
            gaussians_features_gpu = gaussians_features.float().to(device)
            
        if isinstance(anchors_features, np.ndarray):
            anchors_features_gpu = torch.from_numpy(anchors_features).float().to(device)
        else:
            anchors_features_gpu = anchors_features.float().to(device)

        # 2. Normalize Features on GPU (Crucial for Cosine Similarity)
        gaussians_features_gpu = torch.nn.functional.normalize(gaussians_features_gpu, dim=1)
        anchors_features_gpu = torch.nn.functional.normalize(anchors_features_gpu, dim=1)

        # 3. Move Index Mapping to GPU
        if isinstance(sampling_to_anchor, np.ndarray):
            sampling_to_anchor_gpu = torch.from_numpy(sampling_to_anchor).long().to(device)
        else:
            sampling_to_anchor_gpu = sampling_to_anchor.long().to(device)

        # 4. Keep Coordinates on CPU for cKDTree
        # (Scipy cKDTree only supports CPU numpy arrays)
        if isinstance(gaussians_xyz, torch.Tensor):
            gaussians_xyz_cpu = gaussians_xyz.detach().cpu().numpy()
        else:
            gaussians_xyz_cpu = gaussians_xyz
            
        if isinstance(sampling_points_xyz, torch.Tensor):
            sampling_points_xyz_cpu = sampling_points_xyz.detach().cpu().numpy()
        else:
            sampling_points_xyz_cpu = sampling_points_xyz

        # -------------------------------------------------------------------------
        # Step 1: Separate foreground and background anchors
        # -------------------------------------------------------------------------
        # Check norms on GPU to find background (zero vectors)
        # Note: We check the norm of the *original* features before normalization logic if needed, 
        # but here we assume anchors_features was unnormalized. 
        # If 0-vector was normalized, it becomes 0. We check the GPU tensor.
        anchor_norms = torch.norm(anchors_features_gpu, dim=1)
        is_background_gpu = (anchor_norms < 1e-5)
        
        # Get indices on CPU for KDTree splitting
        is_background_cpu = is_background_gpu.cpu().numpy()
        fg_anchor_indices = np.where(~is_background_cpu)[0]
        bg_anchor_indices = np.where(is_background_cpu)[0]
        
        print(f"Anchor Statistics:")
        print(f"  - Foreground: {len(fg_anchor_indices)}")
        print(f"  - Background: {len(bg_anchor_indices)}")

        # Filter sampling points based on anchor type
        # (Since sampling_to_anchor is on GPU, we move mask back to CPU for slicing points)
        sampling_to_anchor_cpu = sampling_to_anchor # Assume original input was numpy
        if isinstance(sampling_to_anchor_cpu, torch.Tensor):
            sampling_to_anchor_cpu = sampling_to_anchor_cpu.cpu().numpy()
            
        fg_sample_mask = np.isin(sampling_to_anchor_cpu, fg_anchor_indices)
        bg_sample_mask = np.isin(sampling_to_anchor_cpu, bg_anchor_indices)
        
        fg_sample_indices = np.where(fg_sample_mask)[0]
        bg_sample_indices = np.where(bg_sample_mask)[0]
        
        print(f"\nSampling Point Statistics:")
        print(f"  - Foreground: {len(fg_sample_indices)}")
        print(f"  - Background: {len(bg_sample_indices)}")

        # -------------------------------------------------------------------------
        # Step 2: Build KD-Trees (CPU)
        # -------------------------------------------------------------------------
        # Building trees is fast enough on CPU for <10M points
        fg_sample_kdtree = None
        bg_sample_kdtree = None

        if len(fg_sample_indices) > 0:
            print("Building foreground KD-Tree...")
            fg_sample_kdtree = cKDTree(sampling_points_xyz_cpu[fg_sample_indices])
        else:
            print("Warning: No foreground sampling points!")

        if len(bg_sample_indices) > 0:
            print("Building background KD-Tree...")
            bg_sample_kdtree = cKDTree(sampling_points_xyz_cpu[bg_sample_indices])
        
        # -------------------------------------------------------------------------
        # Step 3: Batched Binding Loop
        # -------------------------------------------------------------------------
        # Initialize results on GPU to avoid repetitive transfer
        binding_indices_gpu = torch.full((n_gaussians,), -1, dtype=torch.int32, device=device)
        binding_similarities_gpu = torch.zeros((n_gaussians,), dtype=torch.float32, device=device)
        
        print(f"\nBinding Gaussians in batches of {batch_size}...")
        
        # =========================================================================
        # Stage 1: Foreground Binding
        # =========================================================================
        if fg_sample_kdtree is not None:
            k_actual = min(k_nearest, len(fg_sample_indices))
            
            # tqdm for progress
            for start_idx in tqdm(range(0, n_gaussians, batch_size), desc="FG Binding"):
                end_idx = min(start_idx + batch_size, n_gaussians)
                current_batch_len = end_idx - start_idx
                
                # A. Prepare Batch Data
                batch_xyz_cpu = gaussians_xyz_cpu[start_idx:end_idx]
                batch_feat_gpu = gaussians_features_gpu[start_idx:end_idx] # (B, 512)
                
                # B. Spatial Query (CPU)
                # This is the only CPU-heavy part. 'workers=-1' uses all cores.
                dists, nearest_local = fg_sample_kdtree.query(batch_xyz_cpu, k=k_actual, workers=-1)
                
                # Handle k=1 case
                if k_actual == 1:
                    nearest_local = nearest_local[:, None]
                    
                # C. Move Indices to GPU
                # (B, k)
                nearest_local_gpu = torch.from_numpy(nearest_local).long().to(device)
                
                # D. Retrieve Anchor Features (GPU Indexing)
                # Map local tree index -> Global sample index -> Anchor index
                # We need fg_sample_indices on GPU for this mapping
                # Optimization: Move fg_sample_indices to GPU once if reused, but batch transfer is fine too
                fg_sample_indices_gpu = torch.from_numpy(fg_sample_indices).long().to(device) # Can be optimized out of loop
                
                nearest_global_gpu = fg_sample_indices_gpu[nearest_local_gpu] # (B, k)
                batch_anchor_idxs_gpu = sampling_to_anchor_gpu[nearest_global_gpu] # (B, k)
                
                # Fetch features: (B, k, 512)
                batch_anchor_feats_gpu = anchors_features_gpu[batch_anchor_idxs_gpu]
                
                # E. Compute Similarity (GPU Matmul)
                # (B, 1, 512) @ (B, 512, k) -> (B, 1, k) -> (B, k)
                # Using torch.bmm or matmul
                # Transpose anchor feats to (B, 512, k)
                sims_gpu = torch.matmul(batch_feat_gpu.unsqueeze(1), batch_anchor_feats_gpu.transpose(1, 2)).squeeze(1)
                
                # F. Filter & Select Best (GPU)
                valid_mask_gpu = sims_gpu >= similarity_threshold
                
                # Mask invalid with -inf
                sims_masked_gpu = torch.where(valid_mask_gpu, sims_gpu, torch.tensor(-float('inf'), device=device))
                
                # Argmax
                best_sims_gpu, best_k_indices_gpu = torch.max(sims_masked_gpu, dim=1) # (B,)
                
                # Check if any valid match found
                is_valid_gpu = best_sims_gpu > -1.0
                
                # Get best anchor indices
                # gather(dim=1, index=...)
                best_anchors_gpu = torch.gather(batch_anchor_idxs_gpu, 1, best_k_indices_gpu.unsqueeze(1)).squeeze(1)
                
                # G. Write to Result Tensor
                batch_indices = torch.arange(start_idx, end_idx, device=device)
                valid_batch_indices = batch_indices[is_valid_gpu]
                
                if len(valid_batch_indices) > 0:
                    binding_indices_gpu[valid_batch_indices] = best_anchors_gpu[is_valid_gpu].int()
                    binding_similarities_gpu[valid_batch_indices] = best_sims_gpu[is_valid_gpu]

                del batch_anchor_feats_gpu, sims_gpu, nearest_local_gpu, batch_anchor_idxs_gpu

        # =========================================================================
        # Stage 2: Background Fallback (Batched)
        # =========================================================================
        # Identify unbounded Gaussians on GPU
        unbounded_mask_gpu = (binding_indices_gpu == -1)
        n_unbounded = unbounded_mask_gpu.sum().item()
        
        if n_unbounded > 0:
            print(f"Binding {n_unbounded} Gaussians to background anchors...")
            
            # Get indices of unbounded Gaussians
            unbounded_indices_gpu = torch.nonzero(unbounded_mask_gpu, as_tuple=True)[0]
            unbounded_indices_cpu = unbounded_indices_gpu.cpu().numpy()
            
            target_tree = bg_sample_kdtree if bg_sample_kdtree is not None else fg_sample_kdtree
            target_indices = bg_sample_indices if bg_sample_kdtree is not None else fg_sample_indices
            is_bg_tree = (bg_sample_kdtree is not None)
            
            if target_tree is not None:
                # Process fallback in batches
                for i in tqdm(range(0, n_unbounded, batch_size), desc="BG Fallback"):
                    chunk_idxs_cpu = unbounded_indices_cpu[i : i + batch_size]
                    chunk_xyz_cpu = gaussians_xyz_cpu[chunk_idxs_cpu]
                    
                    # Query nearest 1 point
                    _, nearest_local = target_tree.query(chunk_xyz_cpu, k=1, workers=-1)
                    
                    # Map to Anchor ID
                    nearest_global = target_indices[nearest_local]
                    # We need to look up the anchor ID. We can do this on CPU since it's just integer mapping
                    chunk_anchor_idxs = sampling_to_anchor_cpu[nearest_global]
                    
                    # Write back to GPU results
                    chunk_idxs_gpu = torch.from_numpy(chunk_idxs_cpu).to(device)
                    chunk_anchor_idxs_gpu = torch.from_numpy(chunk_anchor_idxs).int().to(device)
                    
                    binding_indices_gpu[chunk_idxs_gpu] = chunk_anchor_idxs_gpu
                    binding_similarities_gpu[chunk_idxs_gpu] = 0.0 # BG Sim is 0
            else:
                print("Error: No sampling points found at all!")
                binding_indices_gpu[unbounded_mask_gpu] = 0

    # -------------------------------------------------------------------------
    # Step 4: Finalize & Statistics
    # -------------------------------------------------------------------------
    # Transfer results back to CPU Numpy
    binding_indices = binding_indices_gpu.cpu().numpy()
    binding_similarities = binding_similarities_gpu.cpu().numpy()
    
    # Stats
    fg_bound_mask = binding_similarities > 0
    fg_bound_count = fg_bound_mask.sum()
    bg_bound_count = n_gaussians - fg_bound_count

    print(f"\n{'='*70}")
    print(f"Binding Statistics")
    print(f"{'='*70}")
    print(f"Total Gaussians: {n_gaussians}")
    print(f"  - Bound to foreground: {fg_bound_count} ({100*fg_bound_count/n_gaussians:.2f}%)")
    print(f"  - Bound to background: {bg_bound_count} ({100*bg_bound_count/n_gaussians:.2f}%)")

    if fg_bound_count > 0:
        fg_similarities = binding_similarities[fg_bound_mask]
        print(f"\nForeground Binding Quality:")
        print(f"  - Similarity Mean: {fg_similarities.mean():.4f}")
        print(f"  - Similarity Min:  {fg_similarities.min():.4f}")
        print(f"  - Similarity Max:  {fg_similarities.max():.4f}")
        
    unique_anchors, counts = np.unique(binding_indices, return_counts=True)
    print(f"\nAnchor Usage:")
    print(f"  - Used anchors: {len(unique_anchors)}/{n_anchors}")
    print(f"  - Unused anchors: {n_anchors - len(unique_anchors)}")
    print(f"  - Max Gaussians per anchor: {counts.max()}")
    print(f"  - Avg Gaussians per anchor: {counts.mean():.1f}")
    
    overloaded = (counts > 1000).sum()
    if overloaded > 0:
        print(f"  - Anchors with >1000 Gaussians: {overloaded}")
    print(f"{'='*70}\n")
    
    return binding_indices, binding_similarities

def bind_gaussians_to_anchors_gpu(gaussians_xyz, gaussians_features,
                                           anchors_xyz, anchors_features,
                                           sampling_points_xyz, sampling_to_anchor,
                                           k_nearest=300, similarity_threshold=0.7, 
                                           background_similarity_threshold=0.5,
                                           batch_size=500):
    """
    [GPU Accelerated] Bind each Gaussian to its best matching anchor via dense sampling points.
    
    New Features:
        1. Unbounded Gaussians check background similarity before binding
        2. If background similarity < threshold, Gaussian needs individual anchor
    
    Returns:
        binding_indices: (N_gauss,) - Anchor index (-1 for unbounded needing individual anchors)
        binding_similarities: (N_gauss,) - Similarity scores
        unbounded_gaussian_indices: (N_unbounded,) - Indices of Gaussians needing individual anchors
    """
    # -------------------------------------------------------------------------
    # Step 0: Environment Setup & Data Transfer
    # -------------------------------------------------------------------------
    torch.cuda.empty_cache()
    gc.collect()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    n_gaussians = len(gaussians_xyz)
    n_anchors = len(anchors_xyz)
    n_samples = len(sampling_points_xyz)
    
    print(f"\n{'='*70}")
    print(f"Binding via Sampling Points (GPU Accelerated + Enhanced)")
    print(f"{'='*70}")
    print(f"Gaussians: {n_gaussians}")
    print(f"Anchors: {n_anchors}")
    print(f"Sampling points: {n_samples}")
    print(f"Avg sampling points per anchor: {n_samples/max(1, n_anchors):.1f}")
    print(f"Background similarity threshold: {background_similarity_threshold}")
    print(f"Device: {device}")
    print(f"{'='*70}\n")
    
    with torch.no_grad():
        # Move Features to GPU
        if isinstance(gaussians_features, np.ndarray):
            gaussians_features_gpu = torch.from_numpy(gaussians_features).float().to(device)
        else:
            gaussians_features_gpu = gaussians_features.float().to(device)
            
        if isinstance(anchors_features, np.ndarray):
            anchors_features_gpu = torch.from_numpy(anchors_features).float().to(device)
        else:
            anchors_features_gpu = anchors_features.float().to(device)

        # Normalize Features on GPU
        gaussians_features_gpu = torch.nn.functional.normalize(gaussians_features_gpu, dim=1)
        anchors_features_gpu = torch.nn.functional.normalize(anchors_features_gpu, dim=1)

        # Move Index Mapping to GPU
        if isinstance(sampling_to_anchor, np.ndarray):
            sampling_to_anchor_gpu = torch.from_numpy(sampling_to_anchor).long().to(device)
        else:
            sampling_to_anchor_gpu = sampling_to_anchor.long().to(device)

        # Keep Coordinates on CPU for cKDTree
        if isinstance(gaussians_xyz, torch.Tensor):
            gaussians_xyz_cpu = gaussians_xyz.detach().cpu().numpy()
        else:
            gaussians_xyz_cpu = gaussians_xyz
            
        if isinstance(sampling_points_xyz, torch.Tensor):
            sampling_points_xyz_cpu = sampling_points_xyz.detach().cpu().numpy()
        else:
            sampling_points_xyz_cpu = sampling_points_xyz

        # -------------------------------------------------------------------------
        # Step 1: Separate foreground and background anchors
        # -------------------------------------------------------------------------
        anchor_norms = torch.norm(anchors_features_gpu, dim=1)
        is_background_gpu = (anchor_norms < 1e-7)
        
        is_background_cpu = is_background_gpu.cpu().numpy()
        fg_anchor_indices = np.where(~is_background_cpu)[0]
        bg_anchor_indices = np.where(is_background_cpu)[0]
        
        print(f"Anchor Statistics:")
        print(f"  - Foreground: {len(fg_anchor_indices)}")
        print(f"  - Background: {len(bg_anchor_indices)}")

        # Filter sampling points
        sampling_to_anchor_cpu = sampling_to_anchor
        if isinstance(sampling_to_anchor_cpu, torch.Tensor):
            sampling_to_anchor_cpu = sampling_to_anchor_cpu.cpu().numpy()
            
        fg_sample_mask = np.isin(sampling_to_anchor_cpu, fg_anchor_indices)
        bg_sample_mask = np.isin(sampling_to_anchor_cpu, bg_anchor_indices)
        
        fg_sample_indices = np.where(fg_sample_mask)[0]
        bg_sample_indices = np.where(bg_sample_mask)[0]
        
        print(f"\nSampling Point Statistics:")
        print(f"  - Foreground: {len(fg_sample_indices)}")
        print(f"  - Background: {len(bg_sample_indices)}")

        # -------------------------------------------------------------------------
        # Step 2: Build KD-Trees (CPU)
        # -------------------------------------------------------------------------
        fg_sample_kdtree = None
        bg_sample_kdtree = None

        if len(fg_sample_indices) > 0:
            print("Building foreground KD-Tree...")
            fg_sample_kdtree = cKDTree(sampling_points_xyz_cpu[fg_sample_indices])
        else:
            print("Warning: No foreground sampling points!")

        if len(bg_sample_indices) > 0:
            print("Building background KD-Tree...")
            bg_sample_kdtree = cKDTree(sampling_points_xyz_cpu[bg_sample_indices])
        
        # -------------------------------------------------------------------------
        # Step 3: Batched Foreground Binding
        # -------------------------------------------------------------------------
        binding_indices_gpu = torch.full((n_gaussians,), -1, dtype=torch.int32, device=device)
        binding_similarities_gpu = torch.zeros((n_gaussians,), dtype=torch.float32, device=device)
        
        print(f"\nBinding Gaussians in batches of {batch_size}...")
        
        if fg_sample_kdtree is not None:
            k_actual = min(k_nearest, len(fg_sample_indices))
            fg_sample_indices_gpu = torch.from_numpy(fg_sample_indices).long().to(device)
            
            for start_idx in tqdm(range(0, n_gaussians, batch_size), desc="FG Binding"):
                end_idx = min(start_idx + batch_size, n_gaussians)
                
                batch_xyz_cpu = gaussians_xyz_cpu[start_idx:end_idx]
                batch_feat_gpu = gaussians_features_gpu[start_idx:end_idx]
                
                # Spatial Query (CPU)
                dists, nearest_local = fg_sample_kdtree.query(batch_xyz_cpu, k=k_actual, workers=-1)
                
                if k_actual == 1:
                    nearest_local = nearest_local[:, None]
                    
                nearest_local_gpu = torch.from_numpy(nearest_local).long().to(device)
                nearest_global_gpu = fg_sample_indices_gpu[nearest_local_gpu]
                batch_anchor_idxs_gpu = sampling_to_anchor_gpu[nearest_global_gpu]
                batch_anchor_feats_gpu = anchors_features_gpu[batch_anchor_idxs_gpu]
                
                # Compute Similarity (GPU)
                sims_gpu = torch.matmul(batch_feat_gpu.unsqueeze(1), batch_anchor_feats_gpu.transpose(1, 2)).squeeze(1)
                
                # Filter & Select
                valid_mask_gpu = sims_gpu >= similarity_threshold
                sims_masked_gpu = torch.where(valid_mask_gpu, sims_gpu, torch.tensor(-float('inf'), device=device))
                best_sims_gpu, best_k_indices_gpu = torch.max(sims_masked_gpu, dim=1)
                is_valid_gpu = best_sims_gpu > -1.0
                
                best_anchors_gpu = torch.gather(batch_anchor_idxs_gpu, 1, best_k_indices_gpu.unsqueeze(1)).squeeze(1)
                
                # Write Results
                batch_indices = torch.arange(start_idx, end_idx, device=device)
                valid_batch_indices = batch_indices[is_valid_gpu]
                
                if len(valid_batch_indices) > 0:
                    binding_indices_gpu[valid_batch_indices] = best_anchors_gpu[is_valid_gpu].int()
                    binding_similarities_gpu[valid_batch_indices] = best_sims_gpu[is_valid_gpu]

                del batch_anchor_feats_gpu, sims_gpu, nearest_local_gpu, batch_anchor_idxs_gpu

        # =========================================================================
        # Step 4: Enhanced Background Check for Unbounded Gaussians
        # =========================================================================
        unbounded_mask_gpu = (binding_indices_gpu == -1)
        n_unbounded = unbounded_mask_gpu.sum().item()
        unbounded_gaussian_indices_list = []
        
        if n_unbounded > 0:
            print(f"\nProcessing {n_unbounded} unbounded Gaussians...")
            print(f"Feature norm threshold for individual anchor: 0.1")

            unbounded_indices_gpu = torch.nonzero(unbounded_mask_gpu, as_tuple=True)[0]
            unbounded_indices_cpu = unbounded_indices_gpu.cpu().numpy()

            # Get feature norms for unbounded Gaussians (before normalization would be ideal,
            # but we use the normalized features here - norm will be 1 for non-zero features)
            unbounded_feat_gpu = gaussians_features_gpu[unbounded_indices_gpu]  # (N_unbounded, 512)
            unbounded_feat_norms = torch.norm(unbounded_feat_gpu, dim=1)  # (N_unbounded,)

            # Gaussians with strong features (norm > 0.1) become individual anchors
            # Gaussians with weak features (norm <= 0.1) bind to nearest background anchor
            is_strong_feature = unbounded_feat_norms > 0.1
            n_strong = is_strong_feature.sum().item()
            n_weak = n_unbounded - n_strong
            print(f"  - Strong feature (will be individual anchors): {n_strong}")
            print(f"  - Weak feature (will bind to background): {n_weak}")
            # Strong feature Gaussians -> individual anchors
            if is_strong_feature.any():
                strong_indices_local = torch.where(is_strong_feature)[0].cpu().numpy()
                strong_indices_global = unbounded_indices_cpu[strong_indices_local]
                unbounded_gaussian_indices_list.extend(strong_indices_global.tolist())
            # Weak feature Gaussians -> bind to nearest background anchor
            weak_feature_mask = ~is_strong_feature
            if weak_feature_mask.any() and bg_sample_kdtree is not None and len(bg_anchor_indices) > 0:
                bg_sample_indices_gpu = torch.from_numpy(bg_sample_indices).long().to(device)
                weak_indices_local = torch.where(weak_feature_mask)[0].cpu().numpy()
                weak_indices_global = unbounded_indices_cpu[weak_indices_local]
                weak_xyz_cpu = gaussians_xyz_cpu[weak_indices_global]
                # Find nearest background sampling point for each weak Gaussian
                _, nearest_bg_local = bg_sample_kdtree.query(weak_xyz_cpu, k=1, workers=-1)
                # Get corresponding background anchor
                nearest_bg_local_gpu = torch.from_numpy(nearest_bg_local).long().to(device)
                nearest_bg_global_gpu = bg_sample_indices_gpu[nearest_bg_local_gpu]
                nearest_bg_anchors = sampling_to_anchor_gpu[nearest_bg_global_gpu]
                # Bind to nearest background anchor
                weak_indices_global_gpu = torch.from_numpy(weak_indices_global).to(device)
                binding_indices_gpu[weak_indices_global_gpu] = nearest_bg_anchors.int()
                binding_similarities_gpu[weak_indices_global_gpu] = 0.0  # Background binding
                print(f"  - Bound {len(weak_indices_global)} weak-feature Gaussians to background anchors")
            elif weak_feature_mask.any():
                # No background anchors available, weak features also become individual anchors
                print("No background anchors found, weak-feature Gaussians will also be individual anchors")
                weak_indices_local = torch.where(weak_feature_mask)[0].cpu().numpy()
                weak_indices_global = unbounded_indices_cpu[weak_indices_local]
                unbounded_gaussian_indices_list.extend(weak_indices_global.tolist())
        unbounded_gaussian_indices = np.array(unbounded_gaussian_indices_list, dtype=np.int32)

    # -------------------------------------------------------------------------
    # Step 5: Statistics
    # -------------------------------------------------------------------------
    binding_indices = binding_indices_gpu.cpu().numpy()
    binding_similarities = binding_similarities_gpu.cpu().numpy()
    
    # Mark truly unbounded as -1
    if len(unbounded_gaussian_indices) > 0:
        binding_indices[unbounded_gaussian_indices] = -1
    
    fg_bound_mask = binding_similarities > 0
    bg_bound_mask = (binding_indices >= 0) & (binding_similarities == 0)
    truly_unbounded_mask = (binding_indices == -1)
    
    fg_bound_count = fg_bound_mask.sum()
    bg_bound_count = bg_bound_mask.sum()
    unbounded_count = truly_unbounded_mask.sum()

    print(f"\n{'='*70}")
    print(f"Binding Statistics")
    print(f"{'='*70}")
    print(f"Total Gaussians: {n_gaussians}")
    print(f"  - Bound to foreground: {fg_bound_count} ({100*fg_bound_count/n_gaussians:.2f}%)")
    print(f"  - Bound to background: {bg_bound_count} ({100*bg_bound_count/n_gaussians:.2f}%)")
    print(f"  - Unbounded (need individual anchors): {unbounded_count} ({100*unbounded_count/n_gaussians:.2f}%)")

    if fg_bound_count > 0:
        fg_similarities = binding_similarities[fg_bound_mask]
        print(f"\nForeground Binding Quality:")
        print(f"  - Similarity Mean: {fg_similarities.mean():.4f}")
        print(f"  - Similarity Min:  {fg_similarities.min():.4f}")
        print(f"  - Similarity Max:  {fg_similarities.max():.4f}")
        
    valid_binding_mask = binding_indices >= 0
    if valid_binding_mask.any():
        unique_anchors, counts = np.unique(binding_indices[valid_binding_mask], return_counts=True)
        print(f"\nAnchor Usage (excluding unbounded):")
        print(f"  - Used anchors: {len(unique_anchors)}/{n_anchors}")
        print(f"  - Max Gaussians per anchor: {counts.max()}")
        print(f"  - Avg Gaussians per anchor: {counts.mean():.1f}")
    
    print(f"{'='*70}\n")
    
    return binding_indices, binding_similarities, unbounded_gaussian_indices