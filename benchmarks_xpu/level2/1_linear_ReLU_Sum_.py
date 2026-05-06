import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, in_dim, out_dim):
        super(Model, self).__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.to(NPU_DEVICE)
    
    def forward(self, A):
        hidden = self.linear(A)
        hidden = torch.relu(hidden)
        return torch.sum(hidden, dim=1)


def get_model_inputs():
    B = 1024
    K = 2048
    A = torch.rand(B, K, device=NPU_DEVICE)
    return [A]

def init_model():
    K = 2048
    N = 4096
    return [K, N]
