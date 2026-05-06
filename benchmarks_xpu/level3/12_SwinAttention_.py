import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, dim, heads):
        super(Model, self).__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.drop = nn.Dropout(0.1)
        self.to(NPU_DEVICE)
    
    def forward(self, x):
        residual = x
        x = self.norm(x)
        x, _ = self.attn(x, x, x)
        x = self.drop(x)
        return x + residual


def get_model_inputs():
    B = 256
    L = 49
    D = 96
    x = torch.rand(B, L, D, device=NPU_DEVICE)
    return [x]

def init_model():
    D = 96
    H = 3
    return [D, H]
