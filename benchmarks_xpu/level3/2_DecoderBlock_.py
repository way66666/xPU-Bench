import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, dim, heads, ff_dim):
        super(Model, self).__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.gate = nn.Linear(dim, dim)
        self.fc1 = nn.Linear(dim, ff_dim)
        self.fc2 = nn.Linear(ff_dim, dim)
        self.norm3 = nn.LayerNorm(dim)
        self.to(NPU_DEVICE)
    
    def forward(self, x, memory):
        self_out, weight = self.self_attn(x, x, x)
        x = self.norm1(x + self_out)
        cross_out, _ = self.cross_attn(x, memory, memory)
        cross_out = cross_out * torch.sigmoid(self.gate(x))
        x = self.norm2(x + cross_out)
        hidden = torch.relu(self.fc1(x))
        hidden = self.fc2(hidden)
        return self.norm3(x + hidden)


def get_model_inputs():
    B = 12
    L = 128
    S = 160
    D = 768
    x = torch.rand(B, L, D, device=NPU_DEVICE)
    memory = torch.rand(B, S, D, device=NPU_DEVICE)
    return [x, memory]

def init_model():
    D = 768
    H = 12
    F = 3072
    return [D, H, F]
