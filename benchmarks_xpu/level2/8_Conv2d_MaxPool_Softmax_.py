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
    
    def forward(self, A):
        out = self.conv(A)
        out = F.max_pool2d(out, kernel_size=2)
        return torch.softmax(out, dim=1)


def get_model_inputs():
    B = 24
    C = 64
    H = 192
    W = 192
    A = torch.rand(B, C, H, W, device=NPU_DEVICE)
    return [A]

def init_model():
    C = 64
    N = 128
    K = 3
    return [C, N, K]
