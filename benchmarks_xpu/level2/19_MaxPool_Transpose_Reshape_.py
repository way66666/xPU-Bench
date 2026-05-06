import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self):
        super(Model, self).__init__()
        self.to(NPU_DEVICE)
    
    def forward(self, A):
        out = F.max_pool2d(A, kernel_size=2)
        out = torch.transpose(out, 1, 2)
        return torch.reshape(out, (64, 64, 128, 64))

def get_model_inputs():
    B = 64
    C = 128
    H = 128
    W = 128
    A = torch.rand(B, C, H, W, device=NPU_DEVICE)
    return [A]

def init_model():
    return []
