import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(Model, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=11, stride=4, padding=2)
        self.bn = nn.BatchNorm2d(out_channels)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2)
        self.to(NPU_DEVICE)
    
    def forward(self, x):
        x = torch.relu(self.bn(self.conv(x)))
        return self.pool(x)


def get_model_inputs():
    B = 64
    C = 3
    H = 224
    W = 224
    x = torch.rand(B, C, H, W, device=NPU_DEVICE)
    return [x]

def init_model():
    C = 3
    N = 64
    return [C, N]
