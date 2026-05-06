import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size):
        super(Model, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, padding=1)
        self.to(NPU_DEVICE)
    
    def forward(self, A):
        out = self.conv(A)
        out = torch.relu(out)
        return torch.sum(out, dim=(2, 3, 4))


def get_model_inputs():
    B = 8
    C = 16
    D = 32
    H = 64
    W = 64
    A = torch.rand(B, C, D, H, W, device=NPU_DEVICE)
    return [A]

def init_model():
    C = 16
    N = 32
    K = 3
    return [C, N, K]
