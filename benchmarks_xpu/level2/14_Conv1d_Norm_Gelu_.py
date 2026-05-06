import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu 
NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size):
        super(Model, self).__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=1)
        self.ln = nn.LayerNorm(out_channels) 
        self.to(NPU_DEVICE)

    def forward(self, x):
        out = self.conv(x).transpose(1, 2)
        out = self.ln(out)
        out = F.gelu(out)
        return out.transpose(1, 2)

def get_model_inputs():
    B = 2048
    C = 128   
    L = 64   
    return [torch.rand(B, C, L, device=NPU_DEVICE)]

def init_model():
    in_channels = 128
    out_channels = 256
    kernel_size = 3
    return [in_channels, out_channels, kernel_size]