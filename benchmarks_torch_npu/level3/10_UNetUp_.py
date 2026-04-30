import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, in_channels, skip_channels, out_channels):
        super(Model, self).__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv1 = nn.Conv2d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1)
        self.drop = nn.Dropout2d(0.05)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.to(NPU_DEVICE)
    
    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = torch.relu(self.conv1(x))
        x = self.drop(x)
        return torch.relu(self.conv2(x))


def get_model_inputs():
    B = 16
    C = 256
    S = 128
    H = 64
    W = 64
    x = torch.rand(B, C, H, W, device=NPU_DEVICE)
    skip = torch.rand(B, S, H * 2, W * 2, device=NPU_DEVICE)
    return [x, skip]

def init_model():
    C = 256
    S = 128
    N = 128
    return [C, S, N]
