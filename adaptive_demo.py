import sys, os
ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT)

import torch
from models.adaptive_dendritic_resnet import get_adaptive_dendritic_model

model = get_adaptive_dendritic_model()
model.eval()

x = torch.randn(1, 3, 32, 32)
with torch.no_grad():
    _ = model(x)

print("Adaptive dendritic forward pass successful")
