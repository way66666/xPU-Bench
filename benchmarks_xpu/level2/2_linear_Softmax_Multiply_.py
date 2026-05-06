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
        out = self.linear(A)
        prob = torch.softmax(out, dim=1)
        return prob * B


def get_model_inputs():
    B = 512
    K = 2048
    N = 2048
    A = torch.rand(B, K, device=NPU_DEVICE)
    scale = torch.rand(B, N, device=NPU_DEVICE)
    return [A, scale]

def init_model():
    K = 2048
    N = 2048
    return [K, N]
