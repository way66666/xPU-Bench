import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size):
        super(Model, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=1)
        self.to(NPU_DEVICE)
    
    def forward(self, A, B):
        out = self.conv(A)
        out = F.gelu(out)
        return torch.add(out, B)


def get_model_inputs():
    B = 32
    C = 48
    N = 96
    H = 128
    W = 128
    A = torch.rand(B, C, H, W, device=NPU_DEVICE)
    residual = torch.rand(B, N, H, W, device=NPU_DEVICE)
    return [A, residual]

def init_model():
    C = 48
    N = 96
    K = 3
    return [C, N, K]
