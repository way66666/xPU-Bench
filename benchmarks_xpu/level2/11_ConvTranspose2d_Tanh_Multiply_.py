import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size):
        super(Model, self).__init__()
        self.deconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, padding=1)
        self.to(NPU_DEVICE)
    
    def forward(self, A, B):
        out = self.deconv(A)
        out = torch.tanh(out)
        return torch.mul(out, B)


def get_model_inputs():
    B = 20
    C = 32
    N = 64
    H = 128
    W = 128
    A = torch.rand(B, C, H, W, device=NPU_DEVICE)
    scale = torch.rand(B, N, H, W, device=NPU_DEVICE)
    return [A, scale]

def init_model():
    C = 32
    N = 64
    K = 3
    return [C, N, K]
