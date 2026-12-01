import torch
import torch.nn as nn
from utils.vq_utils import softmax_to_topk_soft_code
import numpy as np

def interleave_bits(x):
    """将16位整数的比特位交错展开（莫顿码核心步骤）"""
    x = (x | (x << 8)) & 0x00FF00FF
    x = (x | (x << 4)) & 0x0F0F0F0F
    x = (x | (x << 2)) & 0x33333333
    x = (x | (x << 1)) & 0x55555555
    return x


def get_morton_code_2d(x, y):
    """计算2D莫顿码"""
    return interleave_bits(x) | (interleave_bits(y) << 1)


class MortonSparseTriplane(nn.Module):
    # def __init__(self, points, resolution=1024, feature_dim=64):
    #     super().__init__()
    #     self.resolution = resolution
    #     self.feature_dim = feature_dim

    #     # 1. 初始化点云投影占据情况
    #     grid_coords = (points * (resolution - 1)).long()
    #     self.plane_configs = [[0, 1], [0, 2], [1, 2]]  # XY, XZ, YZ
    #     self.plane_parameters = nn.ParameterList()

    #     print(f"正在构建稀疏莫顿表 (分辨率: {resolution})...")

    #     for i, (idx1, idx2) in enumerate(self.plane_configs):
    #         p_2d = grid_coords[..., [idx1, idx2]]
    #         # 初始点云只对应中心点，但插值需要覆盖周围像素，
    #         # 实际工程中建议对 codes 做一个小的膨胀，这里演示基础占据
    #         codes = get_morton_code_2d(p_2d[..., 0], p_2d[..., 1])
    #         unique_codes = torch.unique(codes)

    #         # 使用 register_buffer 维护索引映射，弃用 self.lookup_tables
    #         # self.register_buffer(f"map_plane_{i}", unique_codes)
    #         self.register_buffer(f"map_plane_{i}", unique_codes.sort()[0])

    #         # 为占据的单元分配参数
    #         num_occupied = unique_codes.shape[0]
    #         param = nn.Parameter(torch.randn(num_occupied, feature_dim) * 0.1)
    #         self.plane_parameters.append(param)
    #         print(f"平面 {i} 占据像素数: {num_occupied}")
    def __init__(self, points, main_feat_dim, residual_feat_dim, resolution=1024):
        super().__init__()
        self.resolution = resolution
        self.main_feat_dim = main_feat_dim
        self.residual_feat_dim = residual_feat_dim
        self.feature_dim = main_feat_dim + residual_feat_dim

        # 1. 计算缩放后的浮点坐标 [N, 3]
        # 注意：这里保留小数，不要直接 long()
        scaled_points = points * (resolution - 1)
        
        
        self.plane_configs = [[0, 1], [0, 2], [1, 2]]
        self.plane_parameters = nn.ParameterList()

        print(f"正在构建标准稀疏三平面 (分辨率: {resolution})...")

        for i, (idx1, idx2) in enumerate(self.plane_configs):
            # 拿到该平面投影的 2D 浮点坐标 [N, 2]
            p_2d = scaled_points[..., [idx1, idx2]]
            
            # 找到左上角的整数脚点 p0 (floor)
            p0 = torch.floor(p_2d).long()
            # 找到右下角的整数脚点 p1 (p0 + 1)
            p1 = p0 + 1
            
            # --- 关键：分配 4 个脚点 ---
            # 每个点投影后都会贡献 4 个顶点坐标
            v00 = p0                                          # (x, y)
            v10 = torch.stack([p1[..., 0], p0[..., 1]], dim=-1) # (x+1, y)
            v01 = torch.stack([p0[..., 0], p1[..., 1]], dim=-1) # (x, y+1)
            v11 = p1                                          # (x+1, y+1)
            
            # 合并所有点的所有脚点 [4 * N, 2]
            all_vertices = torch.cat([v00, v10, v01, v11], dim=0)
            
            # 边界处理：确保不会超出网格索引范围 [0, resolution-1]
            all_vertices = torch.clamp(all_vertices, 0, self.resolution - 1)
            
            # 2. 莫顿编码与去重
            # 这里是实现“共享脚点”的核心：
            # 不同高斯点产生的相同坐标，在 unique 之后只剩下一个 code
            codes = get_morton_code_2d(all_vertices[..., 0], all_vertices[..., 1])
            unique_codes = torch.unique(codes, sorted=True)

            # 3. 注册映射表与参数
            self.register_buffer(f"map_plane_{i}", unique_codes)
            
            num_occupied = unique_codes.shape[0]
            # 每个 unique 的格点分配一个特征向量
            param = nn.Parameter(torch.randn(num_occupied, self.feature_dim) * 0.1)
            self.plane_parameters.append(param)
            
            print(f"平面 {i} 注册脚点数: {num_occupied}")

    def query_sparse_features(self, coords_2d, plane_idx):
        """核心修复：在稀疏表中查询坐标并进行双线性插值"""
        mapping = getattr(self, f"map_plane_{plane_idx}")
        params = self.plane_parameters[plane_idx]

        # --- 双线性插值准备 ---
        # 1. 找到左上角整数坐标
        p0 = torch.floor(coords_2d).long()
        p1 = p0 + 1
        # 限制在分辨率范围内
        p0 = torch.clamp(p0, 0, self.resolution - 1)
        p1 = torch.clamp(p1, 0, self.resolution - 1)

        # 2. 计算插值权重 (小数部分)
        weights = coords_2d - p0.float()  # [N, 2]

        # 3. 确定栅格的四个顶点坐标
        x0, y0 = p0[..., 0], p0[..., 1]
        x1, y1 = p1[..., 0], p1[..., 1]

        # 4. 计算四个顶点的莫顿码
        c00 = get_morton_code_2d(x0, y0)
        c10 = get_morton_code_2d(x1, y0)
        c01 = get_morton_code_2d(x0, y1)
        c11 = get_morton_code_2d(x1, y1)

        # 5. 统一查询四个点的参数索引
        # 注意：这里如果点没在初始化点云里，searchsorted 会返回边界，
        # 在 S3-SLAM 中这通常由背景/空余格点对应的哈希冲突或默认值处理 [cite: 101, 156]
        all_codes = torch.stack([c00, c10, c01, c11], dim=0)  # [4, N]
        indices = torch.searchsorted(mapping, all_codes)
        # indices = torch.clamp(indices, 0, mapping.shape[0] - 1)
        # assert (mapping[indices] == all_codes).all(), "Mapping mismatch!"
        # 6. 提取特征并插值
        f = params[indices]  # [4, N, C]
        f00, f10, f01, f11 = f[0], f[1], f[2], f[3]

        # 双线性插值公式
        w = weights.unsqueeze(-1)  # [N, 2, 1]
        fx0 = f00 * (1 - w[:, 0]) + f10 * w[:, 0]
        fx1 = f01 * (1 - w[:, 0]) + f11 * w[:, 0]
        return fx0 * (1 - w[:, 1]) + fx1 * w[:, 1]

    def forward(self, p):
        """
        p: [N, 3] 归一化坐标 [0, 1]
        """
        # 缩放到逻辑网格尺度
        scaled_p = p * (self.resolution - 1)

        # 对三个平面进行投影插值查询
        feat_xy = self.query_sparse_features(scaled_p[..., [0, 1]], 0)
        feat_xz = self.query_sparse_features(scaled_p[..., [0, 2]], 1)
        feat_yz = self.query_sparse_features(scaled_p[..., [1, 2]], 2)

        # 特征集成：对应 S3-SLAM Eq. (2) [cite: 8, 104]
        # 论文建议使用 concatenate (拼接)，如果维度太高也可使用 sum
        # return torch.cat([feat_xy , feat_xz , feat_yz], dim=-1)
        # --- 按照你的意思进行重组 ---
        # 1. 提取所有平面的 Main 部分
        main_group = torch.cat([feat_xy[:, :self.main_feat_dim], 
                                feat_xz[:, :self.main_feat_dim], 
                                feat_yz[:, :self.main_feat_dim]], dim=-1) # [N, 3*M]
        
        # 2. 提取所有平面的 Residual 部分
        res_group = torch.cat([feat_xy[:, self.main_feat_dim:], 
                               feat_xz[:, self.main_feat_dim:], 
                               feat_yz[:, self.main_feat_dim:]], dim=-1) # [N, 3*R]

        # 最终返回按类别拼接的特征：[XY_m, XZ_m, YZ_m, XY_r, XZ_r, YZ_r]
        return torch.cat([main_group, res_group], dim=-1)


class HierarchicalWeightDecoder(nn.Module):
    def __init__(self, points, codebook_size=64, bound=None):
        super(HierarchicalWeightDecoder, self).__init__()
        self.codebook_size = codebook_size
        self.latent_dims = [128, 256, 64] # MLP为三层
        
        # 场景边界归一化
        # self.bounding_box = torch.from_numpy(np.array(bound))
        self.register_buffer('bounding_box', torch.tensor(bound))
        bbox = torch.tensor(bound, dtype=points.dtype, device=points.device)
        points = (points - bbox[:, 0]) / (bbox[:, 1] - bbox[:, 0])
        dim_max = (self.bounding_box[:, 1] - self.bounding_box[:, 0]).max()
        self.num_components_main = 10
        self.num_components_residual = 6 
        # 1. 多分辨率 Triplane 初始化 
        # 根据 LangSplatV2 经验，设置不同的分辨率以捕捉多尺度特征
        # self.resolutions = [int(dim_max / res) for res in [0.02, 0.01]]
        self.resolutions = [int(dim_max / res) for res in [0.01]] # single
        # self.resolutions = [int(dim_max / res) for res in [0.002, 0.001]]
        # self.resolutions = [int(dim_max / res) for res in [0.025]]
        self.encodings = nn.ModuleList()
        for res in self.resolutions:
            encoding = MortonSparseTriplane(
                points=points, 
                main_feat_dim=self.num_components_main, 
                residual_feat_dim=self.num_components_residual, 
                resolution=res
            )
            self.encodings.append(encoding)
        
        # 2. Codebook Layer 1 (Backbone)
        self.backbone_net = FeatureNet(input_ch= self.num_components_main*3, dims=self.latent_dims)
        # 3. Codebook Layer 2
        self.residual_net = FeatureNet(input_ch= self.num_components_residual*3, dims=self.latent_dims)
        self.print_details()
        # # 3. 层次化输出头 (Hierarchical Heads)
        # last_latent = self.latent_dims[-2] if len(self.latent_dims) > 1 else self.embed_dim
        # self.head_level1 = nn.Linear(last_latent, codebook_size)
        # self.head_level2 = nn.Linear(last_latent, codebook_size)

    def forward(self, pos, k=4):
        """
        pos: [M, 3] 空间点的绝对 3D 坐标 (M 为高斯点总数)
        k: Top-K 稀疏系数数量，默认为 4 [cite: 241]
        """
        # 1. 坐标归一化
        # 将物理坐标映射到 [0, 1] 空间以进行三平面采样
        # 公式: P_norm = (pos - min) / (max - min)
        pos_norm = (pos - self.bounding_box[:, 0]) / (self.bounding_box[:, 1] - self.bounding_box[:, 0])
        pos_norm = pos_norm.float()

        # 2. Triplane 采样与多分辨率特征聚合
        # 通过叠加不同分辨率的平面特征来增强空间表达力
        embed = 0
        for encoding in self.encodings:
            embed = embed + encoding(pos_norm) # concat: [6--6--6]

        # 3. 提取中间语义潜变量
        main_feat = self.backbone_net(embed[:, 0:self.num_components_main*3])
        residual_feat = self.residual_net(embed[:, self.num_components_main*3:])
        weight_main = softmax_to_topk_soft_code(main_feat,k)
        weight_residual = softmax_to_topk_soft_code(residual_feat,k)
        return torch.cat([weight_main, weight_residual], dim=-1).float()
    
    def print_details(self):
        print("\n========== HierarchicalWeightDecoder Details ==========")

        total_param_num = 0
        total_param_mem = 0
        total_buffer_mem = 0

        def tensor_mem(t):
            return t.numel() * t.element_size() / (1024 ** 2)  # MB

        # 1. 统计 Parameters
        print("\n[Parameters]")
        for name, p in self.named_parameters():
            if p is None:
                continue
            num = p.numel()
            mem = tensor_mem(p)
            total_param_num += num
            total_param_mem += mem
            print(f"{name:60s} | {num/1e6:8.3f} M | {mem:8.2f} MB")

        # 2. 统计 Buffers
        print("\n[Buffers]")
        for name, b in self.named_buffers():
            mem = tensor_mem(b)
            total_buffer_mem += mem
            print(f"{name:60s} | {mem:8.2f} MB")

        # 3. 总结
        print("\n[Summary]")
        print(f"Total parameters : {total_param_num/1e6:.3f} M")
        print(f"Parameter memory : {total_param_mem:.2f} MB")
        print(f"Buffer memory    : {total_buffer_mem:.2f} MB")
        print(f"Total (param+buf): {total_param_mem + total_buffer_mem:.2f} MB")
        print("======================================================\n")

class FeatureNet(nn.Module):
    def __init__(self, input_ch, dims):
        super(FeatureNet, self).__init__()
        self.input_ch = input_ch
        self.latent_dims = dims
        self.model = self.get_model()
    
    def forward(self, input_feat):
        return self.model(input_feat)
    
    def get_model(self):
        net =  []
        for i in range(len(self.latent_dims)):
            if i == 0:
                in_dim = self.input_ch
            else:
                in_dim = self.latent_dims[i-1]
            
            out_dim = self.latent_dims[i]
            
            net.append(nn.Linear(in_dim, out_dim, bias=False))

            if i != (len(self.latent_dims) - 1):
                net.append(nn.ReLU(inplace=True))

        return nn.Sequential(*nn.ModuleList(net))