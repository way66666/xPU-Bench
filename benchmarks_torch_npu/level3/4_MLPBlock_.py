import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, dim, hidden_dim):
        super(Model, self).__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.scale = nn.Parameter(torch.ones(1))
        self.to(NPU_DEVICE)
    
    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = torch.nn.functional.gelu(self.fc1(x))
        x = self.fc2(x)
        return residual + x * self.scale


def get_model_inputs():
    B = 16
    L = 256
    D = 1024
    x = torch.rand(B, L, D, device=NPU_DEVICE)
    return [x]

def init_model():
    D = 1024
    H = 4096
    return [D, H]
