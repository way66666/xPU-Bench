import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, dim, heads):
        super(Model, self).__init__()
        self.query = nn.Parameter(torch.randn(1, 1, dim))
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.to(NPU_DEVICE)
    
    def forward(self, x):
        B = x.shape[0]
        q = self.query.expand(B, -1, -1)
        out, _ = self.attn(q, x, x)
        out = self.proj(out)
        return self.norm(out)


def get_model_inputs():
    B = 32
    L = 196
    D = 768
    x = torch.rand(B, L, D, device=NPU_DEVICE)
    return [x]

def init_model():
    D = 768
    H = 12
    return [D, H]
