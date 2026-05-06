import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, dim):
        super(Model, self).__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)
        self.gamma = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.to(NPU_DEVICE)
    
    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = torch.permute(x, (0, 2, 3, 1))
        x = self.norm(x)
        x = torch.nn.functional.gelu(self.fc1(x))
        x = self.fc2(x)
        x = torch.permute(x, (0, 3, 1, 2))
        return residual + x * self.gamma


def get_model_inputs():
    B = 32
    C = 96
    H = 56
    W = 56
    x = torch.rand(B, C, H, W, device=NPU_DEVICE)
    return [x]

def init_model():
    C = 96
    return [C]
