import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size):
        super(Model, self).__init__()
        self.deconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=2, padding=1, output_padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.to(NPU_DEVICE)
    
    def forward(self, A):
        out = self.deconv(A)
        out = torch.relu(out)
        return self.bn(out)


def get_model_inputs():
    B = 16
    C = 64
    H = 96
    W = 96
    A = torch.rand(B, C, H, W, device=NPU_DEVICE)
    return [A]

def init_model():
    C = 64
    N = 64
    K = 3
    return [C, N, K]
