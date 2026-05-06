import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self):
        super(Model, self).__init__()
        self.to(NPU_DEVICE)
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return torch.matmul(A, B)


def get_model_inputs():
    A = 2048 
    B = 1024 
    C = 2048 
    A = torch.rand(A, B, device=NPU_DEVICE)
    B = torch.rand(B, C, device=NPU_DEVICE)
    return [A, B]

def init_model():
    return []  