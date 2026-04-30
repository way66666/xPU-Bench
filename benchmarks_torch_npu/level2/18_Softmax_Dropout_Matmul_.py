import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, p):
        super(Model, self).__init__()
        self.drop = nn.Dropout(p)
        self.to(NPU_DEVICE)
    
    def forward(self, A, B):
        prob = torch.softmax(A, dim=1)
        prob = self.drop(prob)
        return torch.matmul(prob, B)


def get_model_inputs():
    M = 1024
    K = 2048
    N = 1024
    A = torch.rand(M, K, device=NPU_DEVICE)
    B = torch.rand(K, N, device=NPU_DEVICE)
    return [A, B]

def init_model():
    P = 0.1
    return [P]
