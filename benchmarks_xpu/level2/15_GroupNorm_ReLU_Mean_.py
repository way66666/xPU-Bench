import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, num_groups, num_channels):
        super(Model, self).__init__()
        self.norm = nn.GroupNorm(num_groups, num_channels)
        self.to(NPU_DEVICE)
    
    def forward(self, A):
        out = self.norm(A)
        out = torch.relu(out)
        return torch.mean(out, dim=(2, 3))


def get_model_inputs():
    B = 64
    C = 128
    H = 64
    W = 64
    A = torch.rand(B, C, H, W, device=NPU_DEVICE)
    return [A]

def init_model():
    G = 16
    C = 128
    return [G, C]
