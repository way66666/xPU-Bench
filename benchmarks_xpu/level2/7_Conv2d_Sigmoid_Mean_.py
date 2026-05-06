import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size):
        super(Model, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=1)
        self.to(NPU_DEVICE)
    
    def forward(self, A):
        out = self.conv(A)
        out = torch.sigmoid(out)
        return torch.mean(out, dim=(2, 3))


def get_model_inputs():
    B = 48
    C = 32
    H = 160
    W = 160
    A = torch.rand(B, C, H, W, device=NPU_DEVICE)
    return [A]

def init_model():
    C = 32
    N = 96
    K = 3
    return [C, N, K]
