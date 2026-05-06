import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self):
        super(Model, self).__init__()
        self.to(NPU_DEVICE)
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return torch.div(A, B)


def get_model_inputs():
    D = 2048
    A = torch.rand(D, D, device=NPU_DEVICE)
    B = torch.rand(D, D, device=NPU_DEVICE) + 0.1
    return [A, B]

def init_model():
    return []  
