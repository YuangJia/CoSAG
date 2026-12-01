import torch
import torch.nn as nn

class MultiHeadSemanticDecoder(nn.Module):
    def __init__(self, octree_feat_dim=12+15, hidden_dim=256, out_dim=64, config = None):
        """
        三层独立的 MLP 解码器
        octree_feat_dim: Octree 存储的特征维度
        hidden_dim: MLP 隐藏层维度
        out_dim: 最终输出的维度 (这里是 64)
        """
        super().__init__()
        self.out_dim = out_dim
        # 定义三个互不相干的 MLP
        # # MLP 0: 处理最粗糙层级 (Level 0)
        # self.mlp_0 = self._build_mlp(octree_feat_dim, hidden_dim, 5 * out_dim)
        # # MLP 1: 处理中间层级 (Level 1)
        # self.mlp_1 = self._build_mlp(octree_feat_dim, hidden_dim, 5 * out_dim)
        # # MLP 2: 处理最精细层级 (Level 2)
        # self.mlp_2 = self._build_mlp(octree_feat_dim, hidden_dim, 5 * out_dim)

        # MLP 0: 处理最粗糙层级 (Level 0)
        self.mlp_0 = self._build_mlp(12+15, hidden_dim, out_dim)
        # MLP 1: 处理中间层级 (Level 1)
        self.mlp_1 = self._build_mlp(8+15, hidden_dim, out_dim)
        # MLP 2: 处理最精细层级 (Level 2)
        # self.mlp_2 = self._build_mlp(octree_feat_dim, hidden_dim, out_dim)

    def _build_mlp(self, in_dim, hidden_dim, out_dim):
        """构建标准 3 层 MLP 结构"""
        return nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim) 
            # 注意：最后没有 Sigmoid 或 Softmax，输出为原始 Logits
        )

    # def forward(self, features, layer_idx):
    #     """
    #     根据输入的特征和对应的 layer_idx 选择对应的 MLP 进行推理
    #     features: 可以是单个 Tensor, 也可以是 Tensor 列表（取决于你之前的 query 函数）
    #     """
    #     def reshape_output(logits):
    #         # logits 原始形状: (N, 5 * codebook_size)
    #         # 目标形状: (N * K, codebook_size)
    #         return logits.view(-1, self.out_dim) # self.out_dim 即 codebook_size
    
    #     if layer_idx == 0:
    #         # features 为单个 (N, octree_feat_dim)
    #         return (reshape_output(self.mlp_0(features)))
        
    #     elif layer_idx == 1:
    #         # 假设 layer_idx=1 时返回两个特征 (feat_0, feat_1)
    #         f0, f1 = features
    #         logits_0 = self.mlp_0(f0)
    #         logits_1 = self.mlp_1(f1)
    #         return (reshape_output(logits_0), reshape_output(logits_1))
        
    #     elif layer_idx == 2:
    #         # 假设 layer_idx=2 时返回三个特征 (feat_0, feat_1, feat_2)
    #         f0, f1, f2 = features
    #         logits_0 = self.mlp_0(f0)
    #         logits_1 = self.mlp_1(f1)
    #         logits_2 = self.mlp_2(f2)
    #         return (reshape_output(logits_0), reshape_output(logits_1), reshape_output(logits_2))
        
    #     else:
    #         raise ValueError(f"Invalid layer_idx: {layer_idx}")
    def forward(self, features, layer_idx):
        """
        根据输入的特征和对应的 layer_idx 选择对应的 MLP 进行推理
        features: 可以是单个 Tensor, 也可以是 Tensor 列表（取决于你之前的 query 函数）
        """
        def reshape_output(logits):
            # logits 原始形状: (N, 5 * codebook_size)
            # 目标形状: (N * K, codebook_size)
            return logits.view(-1, self.out_dim) # self.out_dim 即 codebook_size
    
        if layer_idx == 0:
            # features 为单个 (N, octree_feat_dim)
            return (self.mlp_0(features))
        
        elif layer_idx == 1:
            # 假设 layer_idx=1 时返回两个特征 (feat_0, feat_1)
            f0, f1 = features
            logits_0 = self.mlp_0(f0)
            logits_1 = self.mlp_1(f1)
            return (logits_0, logits_1)
        
        elif layer_idx == 2:
            # 假设 layer_idx=2 时返回三个特征 (feat_0, feat_1, feat_2)
            f0, f1, f2 = features
            logits_0 = self.mlp_0(f0)
            logits_1 = self.mlp_1(f1)
            logits_2 = self.mlp_2(f2)
            return (logits_0, logits_1, logits_2)
        
        else:
            raise ValueError(f"Invalid layer_idx: {layer_idx}")