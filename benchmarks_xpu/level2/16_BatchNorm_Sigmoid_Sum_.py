import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, num_features):
        super(Model, self).__init__()
        self.bn = nn.BatchNorm1d(num_features)
        self.to(NPU_DEVICE)
    
    def forward(self, A):
        out = self.bn(A)
        out = torch.sigmoid(out)
        return torch.sum(out, dim=1)


def get_model_inputs():
    B = 2048
    D = 4096
    A = torch.rand(B, D, device=NPU_DEVICE)
    return [A]

def init_model():
    D = 4096
    return [D]
