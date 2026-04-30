import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size):
        super(Model, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, padding=1)
        self.to(NPU_DEVICE)
    
    def forward(self, A):
        out = self.conv(A)
        out = F.avg_pool3d(out, kernel_size=2)
        return torch.sigmoid(out)


def get_model_inputs():
    B = 8
    C = 12
    D = 32
    H = 48
    W = 48
    A = torch.rand(B, C, D, H, W, device=NPU_DEVICE)
    return [A]

def init_model():
    C = 12
    N = 24
    K = 3
    return [C, N, K]
