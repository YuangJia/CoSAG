import torch
import torch.nn as nn
from utils.vq_utils import softmax_to_topk_soft_code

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

class HierarchicalWeightDecoder(nn.Module):
    def __init__(self, num_components_main, num_components_residual, codebook_size=64):
        super(HierarchicalWeightDecoder, self).__init__()
        self.codebook_size = codebook_size
        self.latent_dims = [128, 256, codebook_size] # MLP with three layers
        self.num_components_main = num_components_main 
        self.num_components_residual = num_components_residual

        # 2. Codebook Layer 1 (Backbone)
        self.backbone_net = FeatureNet(input_ch= self.num_components_main, dims=self.latent_dims)
        # 3. Codebook Layer 2
        self.residual_net = FeatureNet(input_ch= self.num_components_residual, dims=self.latent_dims)
        # self.print_details()


    def forward(self, main_feat, residual_feat, k=4):
        """
        pos: [M, 3] Absolute 3D coordinates of spatial points
        gaussian_indices: [M] Corresponding indices (for querying Voxel table)
        """
        # 4. MLP decoding
        main_out = self.backbone_net(main_feat)
        residual_out = self.residual_net(residual_feat)
        # 5. Convert to Top-K weights
        weight_main = softmax_to_topk_soft_code(main_out, k)
        weight_residual = softmax_to_topk_soft_code(residual_out, k)
        return torch.cat([weight_main, weight_residual], dim=-1).float()
    
    def print_details(self):
        print("\n========== HierarchicalWeightDecoder Details ==========")
        total_param_num = 0
        total_param_mem = 0
        def tensor_mem(t):
            return t.numel() * t.element_size() / (1024 ** 2)  # MB

        # 1. Count Parameters
        print("\n[Parameters]")
        for name, p in self.named_parameters():
            if p is None:
                continue
            num = p.numel()
            mem = tensor_mem(p)
            total_param_num += num
            total_param_mem += mem
            print(f"{name:60s} | {num/1e6:8.3f} M | {mem:8.2f} MB")

        # 3. Summary
        print(f"Parameter memory : {total_param_mem:.2f} MB")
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
            
            net.append(nn.Linear(in_dim, out_dim, bias=True))

            if i != (len(self.latent_dims) - 1):
                net.append(nn.ReLU(inplace=True))

        return nn.Sequential(*nn.ModuleList(net))