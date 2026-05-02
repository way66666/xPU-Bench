import torch
import torch.nn as nn
import torch_npu 
from torch.nn import functional
NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self):
        super(Model, self).__init__()
        self.to(NPU_DEVICE)
    
    def forward(self, A: torch.Tensor) -> torch.Tensor:
        return functional.hardtanh(A,min_val=-2., max_val=2.)


def get_model_inputs():
    A = 2048
    B= 16384
    A = torch.rand(A, B, device=NPU_DEVICE)
    return [A]

def init_model():
    return []  
