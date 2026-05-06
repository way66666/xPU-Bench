import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, hidden_dim):
        super(Model, self).__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.to(NPU_DEVICE)
    
    def forward(self, A, B):
        out = self.norm(A)
        out = F.gelu(out)
        return torch.mul(out, B)


def get_model_inputs():
    B = 1024
    D = 4096
    A = torch.rand(B, D, device=NPU_DEVICE)
    scale = torch.rand(B, D, device=NPU_DEVICE)
    return [A, scale]

def init_model():
    D = 4096
    return [D]
