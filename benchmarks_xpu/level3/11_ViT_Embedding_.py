import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, in_channels, dim, patch):
        super(Model, self).__init__()
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=patch, stride=patch)
        self.norm = nn.LayerNorm(dim)
        self.pos = nn.Parameter(torch.randn(1, 196, dim))
        self.to(NPU_DEVICE)
        
    
    def forward(self, x):
        x = self.proj(x)
        x = torch.flatten(x, 2)
        x = torch.transpose(x, 1, 2)
        x = self.norm(x)
        return x + self.pos


def get_model_inputs():
    B = 32
    C = 3
    H = 224
    W = 224
    x = torch.rand(B, C, H, W, device=NPU_DEVICE)
    return [x]

def init_model():
    C = 3
    D = 768
    P = 16
    return [C, D, P]
