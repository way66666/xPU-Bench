import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, dim, heads, ff_dim):
        super(Model, self).__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, ff_dim)
        self.drop = nn.Dropout(0.1)
        self.fc2 = nn.Linear(ff_dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.to(NPU_DEVICE)
    
    def forward(self, x):
        attn_out,weight= self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        hidden = torch.nn.functional.gelu(self.fc1(x))
        hidden = self.drop(hidden)
        hidden = self.fc2(hidden)
        return self.norm2(x + hidden)


def get_model_inputs():
    B = 16
    L = 128
    D = 768
    x = torch.rand(B, L, D, device=NPU_DEVICE)
    return [x]

def init_model():
    D = 768
    H = 12
    F = 3072
    return [D, H, F]
