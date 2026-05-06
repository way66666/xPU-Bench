import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, in_dim, out_dim):
        super(Model, self).__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.to(NPU_DEVICE)
    
    def forward(self, A, B):
        hidden = self.linear(A)
        hidden = torch.tanh(hidden)
        return torch.add(hidden, B)


def get_model_inputs():
    B = 768
    K = 1536
    N = 3072
    A = torch.rand(B, K, device=NPU_DEVICE)
    residual = torch.rand(B, N, device=NPU_DEVICE)
    return [A, residual]

def init_model():
    K = 1536
    N = 3072
    return [K, N]
