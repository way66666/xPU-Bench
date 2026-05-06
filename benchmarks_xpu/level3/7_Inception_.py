import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(Model, self).__init__()
        branch = out_channels // 4
        self.path1 = nn.Conv2d(in_channels, branch, kernel_size=1)
        self.path3 = nn.Conv2d(in_channels, branch, kernel_size=3, padding=1)
        self.path5 = nn.Conv2d(in_channels, branch, kernel_size=5, padding=2)
        self.pool = nn.Conv2d(in_channels, branch, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.to(NPU_DEVICE)
    
    def forward(self, x):
        y1 = torch.relu(self.path1(x))
        y2 = torch.relu(self.path3(x))
        y3 = torch.relu(self.path5(x))
        y4 = torch.nn.functional.max_pool2d(x, kernel_size=3, stride=1, padding=1)
        y4 = torch.relu(self.pool(y4))
        out = torch.cat([y1, y2, y3, y4], dim=1)
        return self.bn(out)


def get_model_inputs():
    B = 24
    C = 192
    H = 56
    W = 56
    x = torch.rand(B, C, H, W, device=NPU_DEVICE)
    return [x]

def init_model():
    C = 192
    N = 256
    return [C, N]
