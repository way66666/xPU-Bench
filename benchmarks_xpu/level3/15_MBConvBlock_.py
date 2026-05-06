import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, in_channels, out_channels, expand):
        super(Model, self).__init__()
        mid_channels = in_channels * expand
        self.expand = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.dwconv = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, groups=mid_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.drop = nn.Dropout2d(0.05)
        self.project = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.to(NPU_DEVICE)
    
    def forward(self, x):
        out = torch.nn.functional.silu(self.bn1(self.expand(x)))
        out = torch.nn.functional.silu(self.bn2(self.dwconv(out)))
        out = self.drop(out)
        return self.bn3(self.project(out))


def get_model_inputs():
    B = 32
    C = 32
    H = 112
    W = 112
    x = torch.rand(B, C, H, W, device=NPU_DEVICE)
    return [x]

def init_model():
    C = 32
    N = 16
    E = 6
    return [C, N, E]
