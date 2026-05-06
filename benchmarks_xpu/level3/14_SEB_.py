import torch
import torch.nn as nn
import torch_npu 

NPU_DEVICE = torch.device("npu:0")

class Model(nn.Module):

    def __init__(self, channels, squeeze):
        super(Model, self).__init__()
        self.fc1 = nn.Linear(channels, squeeze)
        self.fc2 = nn.Linear(squeeze, channels)
        self.offset = nn.Parameter(torch.zeros(channels))
        self.to(NPU_DEVICE)
    
    def forward(self, x):
        scale = torch.mean(x, dim=(2, 3))
        scale = torch.relu(self.fc1(scale))
        scale = torch.sigmoid(self.fc2(scale) + self.offset)
        scale = torch.reshape(scale, (scale.shape[0], scale.shape[1], 1, 1))
        return x * scale


def get_model_inputs():
    B = 64
    C = 256
    H = 28
    W = 28
    x = torch.rand(B, C, H, W, device=NPU_DEVICE)
    return [x]

def init_model():
    C = 256
    S = 16
    return [C, S]
