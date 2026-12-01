import torch
import torch.nn as nn

import time
from tqdm import tqdm
import kaolin as kal
import numpy as np

from functools import partial
from collections import defaultdict

import multiprocessing



def get_dict_values(dictionary, keys, default=None):
    return [dictionary.get(key, default) for key in keys]

def parallel_get_dict_values(dictionary, key_list, default=None, processes=None):
    if processes is None:
        processes = multiprocessing.cpu_count()
    chunk_size = len(key_list) // processes
    chunks = [key_list[i:i+chunk_size] for i in range(0, len(key_list), chunk_size)]
    with multiprocessing.Pool(processes=processes) as pool:
        value_list = pool.starmap(get_dict_values, [(dictionary, keys, default) for keys in chunks])
    return [v for values in value_list for v in values]

class FeatureOctree(nn.Module):
    def __init__(self):
        
        super().__init__()

        # [0 1 2 3 ... max_level-1 max_level], 0 level is the root, which have 8 corners.
        self.max_level = 12
        # the number of levels with feature (begin from bottom)
        self.leaf_vox_size = 0.02 
        self.featured_level_num = 2
        self.free_level_num = self.max_level - self.featured_level_num + 1
        self.feature_dim = 10
        self.feature_std =  0.05
        self.polynomial_interpolation = False # if false: linear interpolation
        self.device = "cuda"
        self.mortons_tensor_list = nn.ParameterList([])
        self.indices_tensor_list = nn.ParameterList([])
        # Initialize the look up tables 
        self.corners_lookup_tables = [] # from corner morton to corner index (top-down)
        self.nodes_lookup_tables = []   # from nodes morton to corner index (top-down)
        # Initialize the look up table for each level, each is a dictionary
        for l in range(self.max_level+1):
            self.corners_lookup_tables.append({})
            self.nodes_lookup_tables.append({}) # actually the same speed as below
            # default_indices = [-1 for i in range(8)]
            # nodes_dict = defaultdict(lambda:default_indices)
            # self.nodes_lookup_tables.append(nodes_dict)
            
        # Initialize the hierarchical grid feature list 
        if self.featured_level_num < 1:
            raise ValueError('No level with grid features!')
        # hierarchical grid features list
        # top-down: leaf node level is stored in the last row (dim feature_level_num-1)
        # but only for the featured levels
        self.hier_features = nn.ParameterList([]) 

        # the temporal stuffs that can be cleared
        # hierachical feature grid indices for the input batch point
        self.hierarchical_indices = [] 
        # bottom-up: stored from the leaf node level (dim 0)

        # used for incremental learning (mapping)
        self.importance_weight = [] # weight for each feature dimension
        self.features_last_frame = [] # hierarchical features for the last frame

        self.to(self.device)

    # the last element of the each level of the hier_features is the trashbin element
    # after the optimization, we need to set it back to zero vector
    def set_zero(self):
        with torch.no_grad():
            for n in range(len(self.hier_features)):
                self.hier_features[n][-1] = torch.zeros(1,self.feature_dim) 

    def forward(self, x, layer_idx):
        feature = self.query_feature(x, layer_idx=layer_idx)
        return feature

    # 将点云坐标转化为motion编码
    def get_morton(self, sample_points, level):
        points = kal.ops.spc.quantize_points(sample_points, level)  # quantize to interger coords
        points_morton = kal.ops.spc.points_to_morton(points) # to 1d morton code
        sample_points_with_morton = torch.hstack((sample_points, points_morton.view(-1, 1)))
        morton_set = set(points_morton.cpu().numpy())
        return sample_points_with_morton, morton_set

    # 获取level(查询层)的所有有效八叉树脚点坐标
    def get_octree_nodes(self, level): # top-down
        nodes_morton = list(self.nodes_lookup_tables[level].keys())
        nodes_morton = torch.tensor(nodes_morton).to(self.device, torch.int64)
        nodes_spc = kal.ops.spc.morton_to_points(nodes_morton)
        nodes_spc_np = nodes_spc.cpu().numpy()
        node_size = 2**(1-level) # in the -1 to 1 kaolin space
        nodes_coord_scaled = (nodes_spc_np * node_size) - 1. + 0.5 * node_size  # in the -1 to 1 kaolin space
        return nodes_coord_scaled

    def is_empty(self):
        return len(self.hier_features) == 0

    # clear the temp data (used for one batch) that is not needed
    def clear_temp(self):
        self.hierarchical_indices = [] 
        self.importance_weight = []
        self.features_last_frame = []

    # update the octree according to new observations
    # if incremental_on = True, then we additional store the last frames' feature for regularization based incremental mapping
    # 动态更新八叉树(第二个循环时调用)
    def update(self, surface_points, incremental_on = False):
        # [0 1 2 3 ... max_level-1 max_level]
        spc = kal.ops.conversions.unbatched_pointcloud_to_spc(surface_points, self.max_level) 
        pyramid = spc.pyramids[0].cpu()
        for i in range(self.max_level+1): # for each level (top-down)            
            if i < self.free_level_num: # free levels (skip), only need to consider the featured levels
                continue
            # level storing features (i>=free_level_num)
            nodes = spc.point_hierarchies[pyramid[1, i]:pyramid[1, i+1]]
            nodes_morton = kal.ops.spc.points_to_morton(nodes).cpu().numpy().tolist() # nodes at certain level
            new_nodes_index = []
            for idx in range(len(nodes_morton)):
                if nodes_morton[idx] not in self.nodes_lookup_tables[i]:
                    new_nodes_index.append(idx) # nodes to corner dictionary: key is the morton code
            new_nodes = nodes[new_nodes_index] # get the newly added nodes
            if new_nodes.shape[0] == 0:
                continue
            corners = kal.ops.spc.points_to_corners(new_nodes).reshape(-1,3) 
            corners_unique = torch.unique(corners, dim=0)
            # mortons of the coners from the new scan
            corners_morton = kal.ops.spc.points_to_morton(corners_unique).cpu().numpy().tolist()
            if len(self.corners_lookup_tables[i]) == 0: # for the first frame
                corners_dict = dict(zip(corners_morton, range(len(corners_morton))))
                self.corners_lookup_tables[i] = corners_dict
                # initializa corner features
                fts = self.feature_std*torch.randn(len(corners_dict)+1, self.feature_dim, device=self.device) 
                fts[-1] = torch.zeros(1,self.feature_dim)
                # Be careful, the size of the feature list equals to featured_level_num not max_level+1
                self.hier_features.append(nn.Parameter(fts)) 
                if incremental_on:
                    weights = torch.zeros(len(corners_dict)+1, self.feature_dim, device=self.device) 
                    self.importance_weight.append(weights)
                    self.features_last_frame.append(fts.clone())
            else: # update for new frames
                pre_size = len(self.corners_lookup_tables[i])
                for m in corners_morton:
                    if m not in self.corners_lookup_tables[i]: # add new keys
                        self.corners_lookup_tables[i][m] = len(self.corners_lookup_tables[i])
                new_feature_num = len(self.corners_lookup_tables[i]) - pre_size
                new_fts = self.feature_std*torch.randn(new_feature_num+1, self.feature_dim, device=self.device) 
                new_fts[-1] = torch.zeros(1,self.feature_dim)
                cur_featured_level = i-self.free_level_num
                self.hier_features[cur_featured_level] = nn.Parameter(torch.cat((self.hier_features[cur_featured_level][:-1],new_fts),0))
                if incremental_on:
                    new_weights = torch.zeros(new_feature_num+1, self.feature_dim, device=self.device)
                    self.importance_weight[cur_featured_level] = torch.cat((self.importance_weight[cur_featured_level][:-1],new_weights),0)
                    self.features_last_frame[cur_featured_level] = (self.hier_features[cur_featured_level].clone())

            corners_m = kal.ops.spc.points_to_morton(corners).cpu().numpy().tolist()
            indexes = torch.tensor([self.corners_lookup_tables[i][x] for x in corners_m]).reshape(-1,8).numpy().tolist()
            new_nodes_morton = kal.ops.spc.points_to_morton(new_nodes).cpu().numpy().tolist()
            for k in range(len(new_nodes_morton)):
                self.nodes_lookup_tables[i][new_nodes_morton[k]] = indexes[k]

        # nodes_coord = self.get_octree_nodes(self.max_level)
        # print(nodes_coord)

    # def initialize_from_points(self, all_points):
    #     """
    #     一次性注入所有点云，初始化八叉树结构和特征参数
    #     all_points: Tensor [N, 3] 所有帧的点云集合
    #     """
    #     print(f"Initializing Octree with {all_points.shape[0]} points...")
    #     # 1. 使用 Kaolin 将所有点转化为 SPC (Sparse Point Cloud) 结构
    #     # 这会自动处理多层级的体素化
    #     spc = kal.ops.conversions.unbatched_pointcloud_to_spc(all_points, self.max_level)
    #     pyramid = spc.pyramids[0].cpu()
    #     # 清空现有的特征列表（以防重复调用）
    #     self.hier_features = nn.ParameterList([])
    #     # 2. 遍历每一个特征层级进行初始化
    #     for i in range(self.max_level + 1):
    #         if i < self.free_level_num:
    #             continue
    #         # 提取当前层级的所有节点
    #         nodes = spc.point_hierarchies[pyramid[1, i]:pyramid[1, i+1]]
    #         nodes_morton_np = kal.ops.spc.points_to_morton(nodes).cpu().numpy()
    #         # 获取这些节点对应的 8 个角点
    #         corners = kal.ops.spc.points_to_corners(nodes).reshape(-1, 3)
    #         corners_unique = torch.unique(corners, dim=0)
    #         corners_morton_np = kal.ops.spc.points_to_morton(corners_unique).cpu().numpy()
    #         # --- 构建角点查找表 ---
    #         # 直接建立 Morton -> Index 的映射
    #         corners_dict = {m: idx for idx, m in enumerate(corners_morton_np.tolist())}
    #         self.corners_lookup_tables[i] = corners_dict
    #         # --- 初始化特征参数 ---
    #         # 维度为 [唯一角点数 + 1, feature_dim]，+1 是为了给 trashbin（无效索引）留位置
    #         fts = self.feature_std * torch.randn(len(corners_dict) + 1, self.feature_dim, device=self.device)
    #         fts[-1] = 0.0  # 最后一行为 trashbin，设为 0
    #         self.hier_features.append(nn.Parameter(fts))
    #         # --- 构建节点查找表 ---
    #         # 每个节点对应 8 个角点的索引
    #         corners_m_list = kal.ops.spc.points_to_morton(corners).cpu().numpy().tolist()
    #         # 将 8 个 Morton code 转化为查找表中的 index
    #         all_corner_indices = [corners_dict[m] for m in corners_m_list]
    #         nodes_to_corner_idx = np.array(all_corner_indices).reshape(-1, 8)
    #         # 存入节点字典
    #         for k, m_code in enumerate(nodes_morton_np.tolist()):
    #             self.nodes_lookup_tables[i][m_code] = nodes_to_corner_idx[k].tolist()
    #     print("Octree initialization finished.")
    #     self.print_detail()

    def get_indices_gpu(self, coord):
        self.hierarchical_indices = []
        for i in range(self.featured_level_num):
            # 1. 计算当前层级
            current_level = self.max_level - i
            
            # 2. 【核心修复】计算在 ParameterList 中的正确索引位置
            # 初始化时 i 从 free_level_num 到 max_level，所以索引 = 当前层 - 起始层
            level_ptr = current_level - self.free_level_num
            
            # 3. 坐标量化与 Morton 转换 (全程 GPU)
            points = kal.ops.spc.quantize_points(coord, current_level)
            points_morton = kal.ops.spc.points_to_morton(points)
            
            # 4. 获取该层预存的有序 Tensor
            base_m = self.mortons_tensor_list[level_ptr]
            base_idx = self.indices_tensor_list[level_ptr]
            
            # 5. 二分查找
            pos = torch.searchsorted(base_m, points_morton)
            
            # 6. 边界与匹配过滤 (确保 searchsorted 找到的是正确的值)
            # searchsorted 可能返回 len(base_m)，需要 clamp 防止越界检查
            safe_pos = torch.clamp(pos, 0, base_m.shape[0] - 1)
            mask = (base_m[safe_pos] == points_morton)
            
            # 7. 映射到特征表索引
            # 普通版本默认返回 features_last_row (即全部 -1)
            # 这里的特征查询逻辑中，-1 会被 PyTorch 解释为最后一项 (trashbin)
            # 为了跟你的 initialize 逻辑对齐，我们直接指向最后一行的确切索引
            feature_level = self.featured_level_num - i - 1
            trash_idx = self.hier_features[feature_level].shape[0] - 1
            
            final_idx = torch.full((points_morton.shape[0], 8), trash_idx, 
                                 device=self.device, dtype=torch.long)
            
            # 只有匹配成功的才填充实际索引
            if mask.any():
                final_idx[mask] = base_idx[safe_pos[mask]]
            
            self.hierarchical_indices.append(final_idx)
            
        return self.hierarchical_indices

    # 为了确保效果一致，请同时检查并使用这个初始化逻辑（补充了 lookup_table 兼容性）
    def initialize_from_points(self, all_points):
        print(f"Initializing Octree with {all_points.shape[0]} points...")
        spc = kal.ops.conversions.unbatched_pointcloud_to_spc(all_points, self.max_level)
        pyramid = spc.pyramids[0].cpu()
        
        self.hier_features = nn.ParameterList([])
        self.mortons_tensor_list = nn.ParameterList([])
        self.indices_tensor_list = nn.ParameterList([])

        for i in range(self.max_level + 1):
            if i < self.free_level_num:
                continue
            
            nodes = spc.point_hierarchies[pyramid[1, i]:pyramid[1, i+1]]
            if nodes.shape[0] == 0: continue

            # GPU 版索引准备
            nodes_morton = kal.ops.spc.points_to_morton(nodes)
            corners = kal.ops.spc.points_to_corners(nodes).reshape(-1, 3)
            corners_unique, inverse_indices = torch.unique(corners, dim=0, return_inverse=True)
            
            # 特征表初始化
            num_corners = corners_unique.shape[0]
            fts = self.feature_std * torch.randn(num_corners + 1, self.feature_dim, device=self.device)
            fts[-1] = 0.0
            self.hier_features.append(nn.Parameter(fts))

            # 节点到角点映射
            node_corner_indices = inverse_indices.reshape(-1, 8)
            
            # 【重要】排序，保证 GPU 二分查找正确
            sorted_m, sort_indices = torch.sort(nodes_morton)
            sorted_idx = node_corner_indices[sort_indices]

            self.mortons_tensor_list.append(nn.Parameter(sorted_m.contiguous(), requires_grad=False))
            self.indices_tensor_list.append(nn.Parameter(sorted_idx.contiguous(), requires_grad=False))

            # 同时保留对普通版本的兼容 (如果你的代码其他地方还在用字典)
            nodes_morton_np = nodes_morton.cpu().numpy().tolist()
            nodes_idx_np = node_corner_indices.cpu().numpy().tolist()
            self.nodes_lookup_tables[i] = dict(zip(nodes_morton_np, nodes_idx_np))

        print("Octree initialization finished.")
        self.print_detail()

    def clamp_to_voxel_bounds(self, child_xyz, parent_anchor, level):
        """
        将子高斯的坐标限制在父 Anchor 所属体素的边界内
        child_xyz: [M, 3] 子高斯归一化坐标 (-1 to 1)
        parent_anchor: [M, 3] 对应的父 Anchor 归一化坐标
        level: 八叉树的层级 (通常使用 max_level)
        """
        # 计算该层级下体素的尺寸 (在 -1 到 1 的空间中)
        res = 2 ** level
        v_size = 2.0 / res
        # 计算父 Anchor 所在体素的左下角起点 (min_bound)
        # 逻辑：将坐标平移到 [0, 2]，量化，再映射回 [-1, 1]
        grid_coord = torch.floor((parent_anchor + 1.0) / v_size)
        v_min = grid_coord * v_size - 1.0
        v_max = v_min + v_size
        # 执行 Clamp，将子高斯坐标强制拉回到该体素表面
        # 减去一个极小的 epsilon (1e-6) 确保不会因为浮点精度刚好踩在边界外
        clamped_xyz = torch.max(v_min + 1e-6, torch.min(child_xyz, v_max - 1e-6))
        return clamped_xyz

    # tri-linear (or polynomial) interplation of feature at certain octree level at certain spatial point x 
    # 三线性插值
    def interpolat(self, x, level, polynomial_on = True):
        coords = ((2**level)*(x*0.5+0.5)) 
        d_coords = torch.frac(coords)
        if polynomial_on:
            tx = 3*(d_coords[:,0]**2) - 2*(d_coords[:,0]**3)
            ty = 3*(d_coords[:,1]**2) - 2*(d_coords[:,1]**3)
            tz = 3*(d_coords[:,2]**2) - 2*(d_coords[:,2]**3)
        else: # linear 
            tx = d_coords[:,0]
            ty = d_coords[:,1]
            tz = d_coords[:,2]
        _1_tx = 1-tx
        _1_ty = 1-ty
        _1_tz = 1-tz
        p0 = _1_tx*_1_ty*_1_tz
        p1 = _1_tx*_1_ty*tz
        p2 = _1_tx*ty*_1_tz
        p3 = _1_tx*ty*tz
        p4 = tx*_1_ty*_1_tz
        p5 = tx*_1_ty*tz
        p6 = tx*ty*_1_tz
        p7 = tx*ty*tz

        p = torch.stack((p0,p1,p2,p3,p4,p5,p6,p7),0).T.unsqueeze(2)
        return p
    

    
    # get the unique indices of the feature node at spatial points x for each level
    # 获取每个层级 (level) 体素网格 (octree) 中对应的唯一索引 (indices)
    def get_indices(self, coord):
        self.hierarchical_indices = [] # initialize the hierarchical indices list for the batch points x
        for i in range(self.featured_level_num): # bottom-up, for each level
            current_level = self.max_level - i
            points = kal.ops.spc.quantize_points(coord,current_level) # quantize to interger coords
            points_morton = kal.ops.spc.points_to_morton(points).cpu().numpy().tolist() # convert to 1d morton code for the voxel center
            features_last_row = [-1 for t in range(8)] # if not in the look up table, then assign all -1
            # look up the 8 corner nodes' unique indices for each 1d morton code in the look up table [nx8], the most time-consuming part 
            # [actually a kind of hashing realized by python dictionary]
            
            indices_list = [self.nodes_lookup_tables[current_level].get(p,features_last_row) for p in points_morton] 
            # indices_list = [self.nodes_lookup_tables[current_level][p] for p in points_morton]  # actually the same speed as above when using the defaultdict
            # indices_list = parallel_get_dict_values(self.nodes_lookup_tables[current_level], points_morton, features_last_row, 4) # can be sloved by paralle hashing without conflict (no, it's even slower)
            
            # if p is not found in the key lists of cur_lookup_table, use features_last_row, 
            # which is the all-zero trashbin vector of the level's feature
            indices_torch = torch.tensor(indices_list, device=self.device) 
            self.hierarchical_indices.append(indices_torch) # l level {nx8}  # bottom-up
        
        return self.hierarchical_indices

    # get the hierachical-sumed interpolated feature at spatial points x
    # 这里采用的是将3层的特征加起来,下面还实现了concat的版本,只不过需要把mlp的input_dim修改为feature_dim * tree_level_feat
    # def query_feature_with_indices(self, coord, hierarchical_indices, layer_idx): # add method
    #     # TODO: filter the -1 idx for faster back-propgation
    #     if layer_idx == 0:
    #         sum_features = torch.zeros(coord.shape[0], self.feature_dim, device=self.device)
    #         for i in range(1): # for each level
    #             current_level = self.max_level - i
    #             feature_level = self.featured_level_num-i-1
    #             # Interpolating
    #             # get the interpolation coefficients for the 8 neighboring corners, corresponding to the order of the hierarchical_indices
    #             coeffs = self.interpolat(coord,current_level,self.polynomial_interpolation)
    #             sum_features += (self.hier_features[feature_level][hierarchical_indices[i]]*coeffs).sum(1)
    #             # corner index -1 means the queried voxel is not in the leaf node. If so, we will get the trashbin row of the feature grid,
    #             # and get the value 0, the feature for this level will then be 0
    #             return sum_features
    #     elif layer_idx == 1:
    #         for i in range(2): # for each level
    #             current_level = self.max_level - i
    #             feature_level = self.featured_level_num-i-1
    #             # Interpolating
    #             # get the interpolation coefficients for the 8 neighboring corners, corresponding to the order of the hierarchical_indices
    #             coeffs = self.interpolat(coord,current_level,self.polynomial_interpolation)
    #             sum_features += (self.hier_features[feature_level][hierarchical_indices[i]]*coeffs).sum(1)
    #             # corner index -1 means the queried voxel is not in the leaf node. If so, we will get the trashbin row of the feature grid,
    #             # and get the value 0, the feature for this level will then be 0
    #     elif layer_idx == 2:
    #         for i in range(3): # for each level
    #             current_level = self.max_level - i
    #             feature_level = self.featured_level_num-i-1
    #             # Interpolating
    #             # get the interpolation coefficients for the 8 neighboring corners, corresponding to the order of the hierarchical_indices
    #             coeffs = self.interpolat(coord,current_level,self.polynomial_interpolation)
    #             sum_features += (self.hier_features[feature_level][hierarchical_indices[i]]*coeffs).sum(1)
    #             # corner index -1 means the queried voxel is not in the leaf node. If so, we will get the trashbin row of the feature grid,
    #             # and get the value 0, the feature for this level will then be 0
    #     else:
    #         return None
    
    # def query_feature_with_indices(self, coord, hierarchical_indices, layer_idx):
    #     # 预先计算每一层级对应的特征（插值后）
    #     # 这样可以避免重复编写循环逻辑
    #     level_features = []
    #     for i in range(min(layer_idx + 1, self.featured_level_num)):
    #         current_level = self.max_level - i
    #         feature_level = self.featured_level_num - i - 1
    #         # 计算插值系数
    #         coeffs = self.interpolat(coord, current_level, self.polynomial_interpolation)
    #         # 提取特征并应用插值：(N, 8, dim) * (N, 8, 1) -> sum(1) -> (N, dim)
    #         feat = (self.hier_features[feature_level][hierarchical_indices[i]] * coeffs).sum(1)
    #         level_features.append(feat)
    #     pos_encoding = positional_encoding(coord)

    #     return (torch.cat([level_features[0]+level_features[1],pos_encoding],dim=-1), torch.cat([level_features[1],pos_encoding],dim=-1))
    def query_feature_with_indices(self, coord, hierarchical_indices, layer_idx):
        """
        修改后的版本：
        元组[0]: 前4个特征的多层累加 + Positional Encoding
        元组[1]: 后4个特征的多层累加 + Positional Encoding
        """
        # 存储每一层插值后的完整 8 维特征
        level_full_features = []
        # 遍历层级
        for i in range(min(layer_idx + 1, self.featured_level_num)):
            current_level = self.max_level - i
            feature_level = self.featured_level_num - i - 1
            # 1. 计算插值系数
            coeffs = self.interpolat(coord, current_level, self.polynomial_interpolation)
            # 2. 提取并插值得到 N x 8 的特征
            # [N, 8, 8] * [N, 8, 1] -> sum(1) -> [N, 8]
            feat = (self.hier_features[feature_level][hierarchical_indices[i]] * coeffs).sum(1)
            level_full_features.append(feat)
        
        # 获取位置编码
        pos_encoding = positional_encoding(coord)
        # 3. 逻辑处理：计算 level_features[0] + level_features[1]
        # 注意：需要判断当前查询到了几层，防止 layer_idx=0 时 level_features[1] 越界
        # if len(level_full_features) >= 2:
        #     combined_full_feat = level_full_features[0] + level_full_features[1]
        # else:
        #     combined_full_feat = level_full_features[0]

        # 4. 关键步骤：按通道切片 (Slice)
        # 前 4 位特征
        feat_part_A_coase = level_full_features[1][:, :6]
        feat_part_A_fine = level_full_features[0][:, :6]
        feat_part_A = torch.cat([feat_part_A_coase,feat_part_A_fine,pos_encoding],dim=-1)
        # 后 4 位特征
        feat_part_B_coase = level_full_features[1][:, 6:]
        feat_part_B_fine = level_full_features[0][:, 6:]
        feat_part_B = torch.cat([feat_part_B_coase,feat_part_B_fine,pos_encoding],dim=-1)
        
        # 5. 返回结果
        return (
            feat_part_A,
            feat_part_B
        )
    # concat 版本
    # def query_feature_with_indices(self, coord, hierarchical_indices): # concat method
    #     feature_list = []
    #     for i in range(self.featured_level_num): # usually 3 level
    #         current_level = self.max_level - i
    #         feature_level = self.featured_level_num - i - 1
    #         coeffs = self.interpolat(coord, current_level, self.polynomial_interpolation)
    #         feature_list.append((self.hier_features[feature_level][hierarchical_indices[i]]*coeffs).sum(1))
    #     concat_features = torch.cat(feature_list, dim=1)
    #     # pos_encoding = positional_encoding(coord)
    #     # concat_features = torch.cat((concat_features, pos_encoding), dim=1)
    #     return concat_features.float()

    # all-in-one function to get the octree features for a batch of points
    def query_feature(self, coord, layer_idx = 0, faster = True):
        self.set_zero() # set the trashbin feature vector back to 0 after the feature update
        if faster:
            # indices = self.get_indices_fast(coord) # it would only be faster when the input coords have a lot share the same morton code
            indices = self.get_indices_gpu(coord)
        else:
            indices = self.get_indices(coord)
        features = self.query_feature_with_indices(coord, indices, layer_idx)
        return features
    
    def cal_regularization(self):
        regularization = 0.
        for i in range(self.featured_level_num): # for each level
            feature_level = self.featured_level_num-i-1
            unique_indices = self.hierarchical_indices[i].flatten().unique()
            # feature change between current and last frame
            difference = self.hier_features[feature_level][unique_indices] - self.features_last_frame[feature_level][unique_indices] 
            # regularization for continous learning weighted by the feature importance and the change magnitude    
            regularization += (self.importance_weight[feature_level][unique_indices]*(difference**2)).sum()
        return regularization

    def list_duplicates(self, seq):
        dd = defaultdict(list)
        for i,item in enumerate(seq):
            dd[item].append(i)
        return [(key,locs) for key,locs in dd.items() if len(locs)>=1] 
                                
    # speed up for the batch sdf inferencing during meshing
    # points in the same voxel would be grouped and getting indices together
    # more efficient only when there are lots of samples from the same voxel in the batch (the case when conducting meshing)
    # This function contains some problem which would make the mesh worse, check it later (solved)
    # 减少字典查询次数，提高性能地进行查找坐标索引,适用于生成mesh时使用
    def get_indices_fast(self, coord):
        self.hierarchical_indices = []
        for i in range(self.featured_level_num): # bottom-up
            current_level = self.max_level - i
            points = kal.ops.spc.quantize_points(coord,current_level) # quantize to interger coords
            points_morton = kal.ops.spc.points_to_morton(points).cpu().numpy().tolist() # convert to 1d morton code for the voxel center
            features_last_row = [-1 for t in range(8)] # if not in the look up table, then assign -1

            dups_in_mortons = dict(self.list_duplicates(points_morton)) # list the x with the same morton code (samples inside the same voxel)
            dups_indices = np.zeros((len(points_morton), 8))
            # print(len(dups_in_mortons.keys()), len(points_morton))
            for p in dups_in_mortons.keys():
                idx = dups_in_mortons[p] # indices, p is the point morton
                # get indices only once for these samples sharing the same voxel 
                corner_indices = self.nodes_lookup_tables[current_level].get(p,features_last_row)
                dups_indices[idx,:] = corner_indices
            indices = torch.tensor(dups_indices, device=self.device).long()
            self.hierarchical_indices.append(indices) # l level {nx8} 
        
        return self.hierarchical_indices
    
    def print_detail(self):
        print("Current Octomap:")
        total_vox_count = 0
        for level in range(self.featured_level_num):
            level_vox_size = self.leaf_vox_size*(2**(self.featured_level_num-1-level))
            level_vox_count = self.hier_features[level].shape[0]
            print("%.2f m: %d voxel corners" %(level_vox_size, level_vox_count))
            total_vox_count += level_vox_count
        total_map_memory = total_vox_count * self.feature_dim * 4 / 1024 / 1024 # unit: MB
        print("memory: %d x %d x 4 = %.3f MB" %(total_vox_count, self.feature_dim, total_map_memory)) 
        print("--------------------------------")  

def positional_encoding(tensor, num_encoding_functions=2, include_input=True, log_sampling=True) -> torch.Tensor:
    encoding = [tensor] if include_input else []
    frequency_bands = None
    if log_sampling:
        frequency_bands = 2.0 ** torch.linspace(
            0.0,
            num_encoding_functions - 1,
            num_encoding_functions,
            dtype=tensor.dtype,
            device=tensor.device,
        )
    else:
        frequency_bands = torch.linspace(
            2.0 ** 0.0,
            2.0 ** (num_encoding_functions - 1),
            num_encoding_functions,
            dtype=tensor.dtype,
            device=tensor.device,
        )

    for freq in frequency_bands:
        for func in [torch.sin, torch.cos]:
            encoding.append(func(tensor * freq))

    if len(encoding) == 1:
        return encoding[0]
    else:
        return torch.cat(encoding, dim=-1)