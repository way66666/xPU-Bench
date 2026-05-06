import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, dim, hidden_dim):
        super(Model, self).__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(0.1)
        self.norm = nn.LayerNorm(dim)
        self.to(NPU_DEVICE)
    
    def forward(self, x):
        out = torch.nn.functional.gelu(self.fc1(x))
        out = self.drop(out)
        out = self.fc2(out)
        return self.norm(x + out)


def get_model_inputs():
    B = 32
    L = 128
    D = 768
    x = torch.rand(B, L, D, device=NPU_DEVICE)
    return [x]

def init_model():
    D = 768
    H = 3072
    return [D, H]
