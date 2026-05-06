import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self):
        super(Model, self).__init__()
        self.to(NPU_DEVICE)
    
    def forward(self, A, B):
        out = F.avg_pool2d(A, kernel_size=2)
        out = torch.add(out, B)
        return torch.sqrt(out)

def get_model_inputs():
    B = 48
    C = 96
    H = 128
    W = 128
    A = torch.rand(B, C, H, W, device=NPU_DEVICE)
    residual = torch.rand(B, C, H // 2, W // 2, device=NPU_DEVICE)
    return [A, residual]

def init_model():
    return []
