import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self):
        super(Model, self).__init__()
        self.to(NPU_DEVICE)
    
    def forward(self, A, B):
        logits = torch.matmul(A, B)
        logits = torch.div(logits, 8.0)
        return torch.sigmoid(logits)


def get_model_inputs():
    M = 1024
    K = 2048
    N = 1024
    A = torch.rand(M, K, device=NPU_DEVICE)
    B = torch.rand(K, N, device=NPU_DEVICE)
    return [A, B]

def init_model():
    return []
