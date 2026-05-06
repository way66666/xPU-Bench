import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, in_channels, out_channels, expand):
        super(Model, self).__init__()
        mid_channels = in_channels * expand
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.drop = nn.Dropout2d(0.05)
        self.conv2 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.to(NPU_DEVICE)
    
    def forward(self, x):
        x = torch.nn.functional.silu(self.bn1(self.conv1(x)))
        x = self.drop(x)
        return self.bn2(self.conv2(x))


def get_model_inputs():
    B = 32
    C = 24
    H = 112
    W = 112
    x = torch.rand(B, C, H, W, device=NPU_DEVICE)
    return [x]

def init_model():
    C = 24
    N = 48
    E = 4
    return [C, N, E]
