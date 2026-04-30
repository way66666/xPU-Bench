import torch_npu  # noqa: F401
import torch
import torch.nn as nn

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):
  
    def __init__(self):
        super(Model, self).__init__()
        self.to(NPU_DEVICE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        div_term= torch.mean(torch.abs(x), dim=1, keepdim=True)
        return x / div_term

def get_model_inputs():
    B = 8192
    D = 16384
    x = torch.rand(B, D, device=NPU_DEVICE)
    return [x]

def init_model():
    return []