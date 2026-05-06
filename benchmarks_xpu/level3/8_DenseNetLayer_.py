import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, in_channels, growth):
        super(Model, self).__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, growth * 4, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(growth * 4)
        self.drop = nn.Dropout2d(0.05)
        self.conv2 = nn.Conv2d(growth * 4, growth, kernel_size=3, padding=1, bias=False)
        self.to(NPU_DEVICE)
    
    def forward(self, x):
        out = torch.relu(self.bn1(x))
        out = self.conv1(out)
        out = torch.relu(self.bn2(out))
        out = self.drop(out)
        out = self.conv2(out)
        return torch.cat([x, out], dim=1)


def get_model_inputs():
    B = 32
    C = 128
    H = 56
    W = 56
    x = torch.rand(B, C, H, W, device=NPU_DEVICE)
    return [x]

def init_model():
    C = 128
    G = 32
    return [C, G]
