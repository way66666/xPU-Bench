import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, hidden_dim):
        super(Model, self).__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.to(NPU_DEVICE)
    
    def forward(self, A, B, C):
        out = torch.matmul(A, B)
        out = torch.add(out, C)
        return self.norm(out)


def get_model_inputs():
    B = 512
    M = 1024
    N = 2048
    A = torch.rand(B, M, device=NPU_DEVICE)
    weight = torch.rand(M, N, device=NPU_DEVICE)
    bias = torch.rand(B, N, device=NPU_DEVICE)
    return [A, weight, bias]

def init_model():
    N = 2048
    return [N]
