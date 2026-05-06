import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size):
        super(Model, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.to(NPU_DEVICE)
    
    def forward(self, A):
        out = self.conv(A)
        out = self.bn(out)
        return torch.relu(out)


def get_model_inputs():
    B = 32
    C = 64
    H = 128
    W = 128
    A = torch.rand(B, C, H, W, device=NPU_DEVICE)
    return [A]

def init_model():
    C = 64
    N = 128
    K = 3
    return [C, N, K]
